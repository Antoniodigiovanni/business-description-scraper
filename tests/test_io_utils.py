from __future__ import annotations

import csv
from pathlib import Path
from datetime import datetime

import pandas as pd
import pytest

from src.io.io_utils import (
    CompanyRow,
    JsFallbackRow,
    JsFallbackQueueWriter,
    LogRow,
    LogWriter,
    MainOutputWriter,
    MainRow,
    already_processed_ids,
    read_input,
    _normalize_urls,
)


# ---------------------------------------------------------------------------
# _normalize_urls
# ---------------------------------------------------------------------------

def test_normalize_urls_none() -> None:
    assert _normalize_urls(None) == []

def test_normalize_urls_empty_string() -> None:
    assert _normalize_urls("") == []

def test_normalize_urls_single() -> None:
    assert _normalize_urls("http://example.com") == ["http://example.com"]

def test_normalize_urls_json_list() -> None:
    assert _normalize_urls('["http://a.com", "http://b.com"]') == [
        "http://a.com",
        "http://b.com",
    ]

def test_normalize_urls_python_list() -> None:
    assert _normalize_urls("['http://a.com']") == ["http://a.com"]

def test_normalize_urls_native_list() -> None:
    assert _normalize_urls(["http://a.com", "http://b.com"]) == [
        "http://a.com",
        "http://b.com",
    ]


# ---------------------------------------------------------------------------
# read_input
# ---------------------------------------------------------------------------

def _make_csv(tmp_path: Path, rows: list[dict]) -> Path:
    p = tmp_path / "input.csv"
    df = pd.DataFrame(rows)
    df.to_csv(p, index=False)
    return p


def _make_parquet(tmp_path: Path, rows: list[dict]) -> Path:
    p = tmp_path / "input.parquet"
    df = pd.DataFrame(rows)
    df.to_parquet(p, index=False)
    return p


def test_read_csv(tmp_path: Path) -> None:
    p = _make_csv(tmp_path, [
        {"company_id": "C1", "urls": '["http://a.com"]'},
        {"company_id": "C2", "urls": None},
    ])
    rows = list(read_input(p, "csv"))
    assert len(rows) == 2
    assert rows[0].company_id == "C1"
    assert rows[0].urls == ["http://a.com"]
    assert rows[1].urls == []


def test_read_parquet(tmp_path: Path) -> None:
    p = _make_parquet(tmp_path, [
        {"company_id": "C1", "urls": '["http://a.com"]'},
    ])
    rows = list(read_input(p, "parquet"))
    assert rows[0].company_id == "C1"
    assert rows[0].urls == ["http://a.com"]


# ---------------------------------------------------------------------------
# MainOutputWriter — CSV round-trip
# ---------------------------------------------------------------------------

def _make_main_row(cid: str = "C1") -> MainRow:
    return MainRow(
        company_id=cid,
        resolved_url="http://example.com",
        homepage_text="hello world",
        discovered_pages_text="about us",
        total_chars=20,
        pages_scraped_count=2,
        extraction_mode_used="static",
        scrape_timestamp="2026-05-16T00:00:00",
        status="success",
    )


def test_main_output_csv_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "results.csv"
    writer = MainOutputWriter(path, "csv")
    writer.write(_make_main_row("C1"))
    writer.write(_make_main_row("C2"))
    writer.close()

    df = pd.read_csv(path)
    assert list(df["company_id"]) == ["C1", "C2"]
    assert df.iloc[0]["status"] == "success"


def test_main_output_parquet_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "results.parquet"
    writer = MainOutputWriter(path, "parquet")
    writer.write(_make_main_row("C1"))
    writer.close()

    df = pd.read_parquet(path)
    assert list(df["company_id"]) == ["C1"]


def test_parquet_staging_csv_written_before_close(tmp_path: Path) -> None:
    path = tmp_path / "results.parquet"
    writer = MainOutputWriter(path, "parquet")
    writer.write(_make_main_row("C1"))
    # staging CSV exists mid-run; final Parquet does not yet
    staging = path.with_name("results.staging.csv")
    assert staging.exists()
    assert not path.exists()


def test_parquet_staging_csv_deleted_after_close(tmp_path: Path) -> None:
    path = tmp_path / "results.parquet"
    writer = MainOutputWriter(path, "parquet")
    writer.write(_make_main_row("C1"))
    writer.close()
    staging = path.with_name("results.staging.csv")
    assert not staging.exists()
    assert path.exists()


def test_parquet_resume_merges_staging_with_existing(tmp_path: Path) -> None:
    path = tmp_path / "results.parquet"
    # Simulate a completed run: Parquet with C1
    writer = MainOutputWriter(path, "parquet")
    writer.write(_make_main_row("C1"))
    writer.close()
    # Simulate a crash mid-run: staging CSV with C2 left behind
    staging = path.with_name("results.staging.csv")
    writer2 = MainOutputWriter(path, "parquet")
    writer2.write(_make_main_row("C2"))
    assert staging.exists()
    # Resume: already_processed_ids should see both C1 and C2
    ids = already_processed_ids(path, "parquet")
    assert ids == {"C1", "C2"}
    # Completing the run should merge both into the final Parquet
    writer2.close()
    df = pd.read_parquet(path)
    assert set(df["company_id"]) == {"C1", "C2"}
    assert not staging.exists()


# ---------------------------------------------------------------------------
# already_processed_ids
# ---------------------------------------------------------------------------

def test_already_processed_missing_file(tmp_path: Path) -> None:
    ids = already_processed_ids(tmp_path / "nonexistent.csv", "csv")
    assert ids == set()


def test_already_processed_csv(tmp_path: Path) -> None:
    path = tmp_path / "results.csv"
    writer = MainOutputWriter(path, "csv")
    writer.write(_make_main_row("C1"))
    writer.write(_make_main_row("C2"))
    writer.close()

    ids = already_processed_ids(path, "csv")
    assert ids == {"C1", "C2"}


def test_already_processed_parquet(tmp_path: Path) -> None:
    path = tmp_path / "results.parquet"
    writer = MainOutputWriter(path, "parquet")
    writer.write(_make_main_row("C99"))
    writer.close()

    ids = already_processed_ids(path, "parquet")
    assert ids == {"C99"}


def test_already_processed_partial_file(tmp_path: Path) -> None:
    path = tmp_path / "results.csv"
    writer = MainOutputWriter(path, "csv")
    writer.write(_make_main_row("A"))
    writer.close()

    ids = already_processed_ids(path, "csv")
    assert "A" in ids
    assert len(ids) == 1
