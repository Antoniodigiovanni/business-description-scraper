from __future__ import annotations

import ast
import csv
import json
import threading
from dataclasses import dataclass, fields
from datetime import datetime
from pathlib import Path
from typing import Iterator, List, Optional, Sequence

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


# ---------------------------------------------------------------------------
# Data transfer objects
# ---------------------------------------------------------------------------

@dataclass
class CompanyRow:
    company_id: str
    urls: List[str]


@dataclass
class MainRow:
    company_id: str
    resolved_url: Optional[str]
    homepage_text: Optional[str]
    discovered_pages_text: Optional[str]
    total_chars: int
    pages_scraped_count: int
    extraction_mode_used: str  # static | js | js_after_static_failed | none
    scrape_timestamp: str
    status: str  # success | thin_content | all_urls_failed | no_urls_provided


@dataclass
class LogRow:
    company_id: str
    url_attempted: str
    attempt_number: int
    timestamp: str
    http_status_code: Optional[int]
    extraction_mode: str
    text_length_extracted: int
    error_type: Optional[str]
    error_message: Optional[str]
    outcome: str  # success | retried | failed_final | skipped


@dataclass
class JsFallbackRow:
    company_id: str
    url: str
    text_length: int
    reason: str


@dataclass
class RawHtmlRow:
    company_id: str
    base_url: str        # resolved homepage URL — same for all pages of this company
    url: str             # this specific page's URL
    page_role: str       # homepage | discovered
    extraction_mode: str  # static | js | js_after_static_failed
    html: str
    scrape_timestamp: str


# ---------------------------------------------------------------------------
# Input reading
# ---------------------------------------------------------------------------

def _normalize_urls(raw: object) -> List[str]:
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return []
    if isinstance(raw, list):
        return [str(u) for u in raw if u]
    s = str(raw).strip()
    if not s:
        return []
    # try JSON array
    if s.startswith("["):
        try:
            parsed = json.loads(s)
            if isinstance(parsed, list):
                return [str(u) for u in parsed if u]
        except json.JSONDecodeError:
            pass
        # try Python literal
        try:
            parsed = ast.literal_eval(s)
            if isinstance(parsed, list):
                return [str(u) for u in parsed if u]
        except (ValueError, SyntaxError):
            pass
    # treat as single URL
    return [s]


def read_input(path: Path, fmt: str) -> Iterator[CompanyRow]:
    if fmt == "csv":
        df = pd.read_csv(path, dtype={"company_id": str})
    else:
        df = pd.read_parquet(path)
        df["company_id"] = df["company_id"].astype(str)

    for _, row in df.iterrows():
        yield CompanyRow(
            company_id=row["company_id"],
            urls=_normalize_urls(row.get("urls")),
        )


# ---------------------------------------------------------------------------
# Output writing helpers
# ---------------------------------------------------------------------------

def _dataclass_headers(cls: type) -> List[str]:
    return [f.name for f in fields(cls)]


def _dataclass_as_dict(obj: object) -> dict:
    return {f.name: getattr(obj, f.name) for f in fields(obj)}  # type: ignore[arg-type]


class _CsvAppendWriter:
    def __init__(self, path: Path, cls: type) -> None:
        self._path = path
        self._headers = _dataclass_headers(cls)
        self._lock = threading.Lock()
        self._ensure_header()

    def _ensure_header(self) -> None:
        if not self._path.exists():
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._path.open("w", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=self._headers)
                writer.writeheader()

    def write(self, obj: object) -> None:
        with self._lock:
            with self._path.open("a", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=self._headers)
                writer.writerow(_dataclass_as_dict(obj))

    def write_many(self, objs: Sequence[object]) -> None:
        with self._lock:
            with self._path.open("a", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=self._headers)
                for obj in objs:
                    writer.writerow(_dataclass_as_dict(obj))


# ---------------------------------------------------------------------------
# Main output writer  (CSV or Parquet append)
#
# Parquet approach: each write flushes a new row-group into a staging CSV,
# then on close() the full file is re-written as Parquet.  For large runs
# this keeps memory low while ensuring crash-recovery via the CSV staging file.
# Alternatively (current impl): accumulate in-memory list and write on close.
# We go with the simple in-memory approach for v1; parquet files are written
# atomically at close() time.  Resumability is handled at the company-id level
# via already_processed_ids(), so partial runs are safe.
# ---------------------------------------------------------------------------

class MainOutputWriter:
    def __init__(self, path: Path, fmt: str) -> None:
        self._path = path
        self._fmt = fmt
        self._path.parent.mkdir(parents=True, exist_ok=True)

        if fmt == "csv":
            self._csv_writer: Optional[_CsvAppendWriter] = _CsvAppendWriter(path, MainRow)
            self._buffer: List[dict] = []
        else:
            self._csv_writer = None
            self._buffer = []
            # Load existing rows so we can re-write on close
            if path.exists():
                existing = pd.read_parquet(path)
                self._buffer = existing.to_dict(orient="records")

    def write(self, row: MainRow) -> None:
        if self._fmt == "csv":
            assert self._csv_writer is not None
            self._csv_writer.write(row)
        else:
            self._buffer.append(_dataclass_as_dict(row))

    def close(self) -> None:
        if self._fmt == "parquet" and self._buffer:
            df = pd.DataFrame(self._buffer)
            df.to_parquet(self._path, index=False)


class LogWriter:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._writer = _CsvAppendWriter(path, LogRow)

    def write(self, row: LogRow) -> None:
        self._writer.write(row)

    def write_many(self, rows: Sequence[LogRow]) -> None:
        self._writer.write_many(rows)


class JsFallbackQueueWriter:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._writer = _CsvAppendWriter(path, JsFallbackRow)

    def write(self, row: JsFallbackRow) -> None:
        self._writer.write(row)


class RawHtmlWriter:
    """Appends one JSON line per scraped page to a JSONL file.

    Schema per line: company_id, base_url, url, page_role, html, scrape_timestamp.
    Thread-safe.
    """

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._path = path
        self._lock = threading.Lock()

    def write(self, row: RawHtmlRow) -> None:
        line = json.dumps({
            "company_id": row.company_id,
            "base_url": row.base_url,
            "url": row.url,
            "page_role": row.page_role,
            "extraction_mode": row.extraction_mode,
            "html": row.html,
            "scrape_timestamp": row.scrape_timestamp,
        })
        with self._lock:
            with self._path.open("a") as fh:
                fh.write(line + "\n")

    def write_many(self, rows: Sequence[RawHtmlRow]) -> None:
        lines = [
            json.dumps({
                "company_id": r.company_id,
                "base_url": r.base_url,
                "url": r.url,
                "page_role": r.page_role,
                "extraction_mode": r.extraction_mode,
                "html": r.html,
                "scrape_timestamp": r.scrape_timestamp,
            })
            for r in rows
        ]
        with self._lock:
            with self._path.open("a") as fh:
                fh.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Resume support
# ---------------------------------------------------------------------------

def already_processed_ids(main_output_path: Path, fmt: str) -> set[str]:
    if not main_output_path.exists():
        return set()
    try:
        if fmt == "csv":
            df = pd.read_csv(main_output_path, usecols=["company_id"], dtype={"company_id": str})
        else:
            df = pd.read_parquet(main_output_path, columns=["company_id"])
            df["company_id"] = df["company_id"].astype(str)
        return set(df["company_id"].dropna().tolist())
    except Exception:
        return set()
