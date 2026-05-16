from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.io.io_utils import RawHtmlRow, RawHtmlWriter


# ---------------------------------------------------------------------------
# RawHtmlWriter
# ---------------------------------------------------------------------------

def _make_row(
    company_id: str = "C1",
    base_url: str = "https://example.com",
    url: str = "https://example.com",
    page_role: str = "homepage",
    extraction_mode: str = "static",
    html: str = "<html><body>hello</body></html>",
    ts: str = "2026-05-16T00:00:00+00:00",
) -> RawHtmlRow:
    return RawHtmlRow(
        company_id=company_id,
        base_url=base_url,
        url=url,
        page_role=page_role,
        extraction_mode=extraction_mode,
        html=html,
        scrape_timestamp=ts,
    )


def test_raw_html_writer_creates_file(tmp_path: Path) -> None:
    path = tmp_path / "raw.jsonl"
    writer = RawHtmlWriter(path)
    writer.write(_make_row())
    assert path.exists()


def test_raw_html_writer_valid_json_lines(tmp_path: Path) -> None:
    path = tmp_path / "raw.jsonl"
    writer = RawHtmlWriter(path)
    writer.write(_make_row("C1", url="https://example.com", page_role="homepage"))
    writer.write(_make_row("C1", url="https://example.com/about", page_role="discovered"))

    lines = path.read_text().strip().splitlines()
    assert len(lines) == 2
    for line in lines:
        obj = json.loads(line)
        assert "company_id" in obj
        assert "base_url" in obj
        assert "url" in obj
        assert "page_role" in obj
        assert "extraction_mode" in obj
        assert "html" in obj
        assert "scrape_timestamp" in obj


def test_raw_html_writer_extraction_mode_recorded(tmp_path: Path) -> None:
    path = tmp_path / "raw.jsonl"
    writer = RawHtmlWriter(path)
    writer.write(_make_row(extraction_mode="js"))
    writer.write(_make_row(extraction_mode="static"))

    lines = path.read_text().strip().splitlines()
    modes = [json.loads(l)["extraction_mode"] for l in lines]
    assert modes == ["js", "static"]


def test_raw_html_writer_base_url_consistent(tmp_path: Path) -> None:
    path = tmp_path / "raw.jsonl"
    writer = RawHtmlWriter(path)
    base = "https://example.com"
    writer.write(_make_row(base_url=base, url=base, page_role="homepage"))
    writer.write(_make_row(base_url=base, url=f"{base}/about", page_role="discovered"))

    lines = path.read_text().strip().splitlines()
    base_urls = [json.loads(l)["base_url"] for l in lines]
    assert all(b == base for b in base_urls)


def test_raw_html_writer_appends_across_calls(tmp_path: Path) -> None:
    path = tmp_path / "raw.jsonl"
    writer = RawHtmlWriter(path)
    writer.write(_make_row("C1"))
    writer.write(_make_row("C2"))
    writer.write(_make_row("C3"))

    lines = path.read_text().strip().splitlines()
    ids = [json.loads(l)["company_id"] for l in lines]
    assert ids == ["C1", "C2", "C3"]


def test_raw_html_writer_write_many(tmp_path: Path) -> None:
    path = tmp_path / "raw.jsonl"
    writer = RawHtmlWriter(path)
    rows = [_make_row(f"C{i}") for i in range(5)]
    writer.write_many(rows)

    lines = path.read_text().strip().splitlines()
    assert len(lines) == 5


def test_raw_html_writer_html_content_preserved(tmp_path: Path) -> None:
    path = tmp_path / "raw.jsonl"
    html = '<html><body><p class="test">Hello "world" & more</p></body></html>'
    writer = RawHtmlWriter(path)
    writer.write(_make_row(html=html))

    obj = json.loads(path.read_text().strip())
    assert obj["html"] == html


def test_raw_html_writer_creates_parent_dirs(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "dir" / "raw.jsonl"
    writer = RawHtmlWriter(path)
    writer.write(_make_row())
    assert path.exists()


# ---------------------------------------------------------------------------
# Integration: process_company emits raw HTML rows when configured
# ---------------------------------------------------------------------------

def test_process_company_emits_raw_html_rows(tmp_path: Path) -> None:
    from src.config import Config
    from src.io.io_utils import CompanyRow
    from src.pipeline import process_company
    from src.scraping.rate_limit import HostRateLimiter
    from src.scraping.robots import RobotsCache

    LONG_HTML = "<html><body><p>" + "word " * 200 + "</p></body></html>"

    cfg = Config.model_validate({
        "input": {"path": "data/in.csv", "format": "csv"},
        "output": {
            "main_path": str(tmp_path / "out.csv"),
            "main_format": "csv",
            "log_path": str(tmp_path / "log.csv"),
            "js_fallback_queue_path": str(tmp_path / "jsq.csv"),
            "raw_html_path": str(tmp_path / "raw.jsonl"),
        },
        "scraping": {
            "use_js": "false",
            "respect_robots_txt": False,
            "user_agent": "Bot/1.0",
            "request_timeout_seconds": 10,
            "per_host_rate_limit_seconds": 0.0,
            "max_retries": 0,
            "retry_backoff_seconds": 0.0,
            "max_pages_per_company": 5,
            "min_text_threshold_chars": 100,
        },
        "page_discovery": {
            "scrape_homepage": True,
            "follow_nav_links": False,
            "nav_link_keywords": [],
            "use_sitemap_search": False,
            "sitemap_only_if_nav_failed": True,
        },
        "js_rendering": {
            "needs_js_heuristic": {
                "body_to_script_ratio_threshold": 0.1,
                "spa_signature_patterns": [],
                "anti_bot_keywords": [],
            },
            "playwright_timeout_seconds": 30,
            "playwright_wait_until": "networkidle",
        },
        "parallelism": {"enabled": False, "max_workers": 1, "batch_size": 10},
    })

    row = CompanyRow(company_id="C1", urls=["https://example.com"])
    limiter = HostRateLimiter(0.0)
    robots = RobotsCache("Bot/1.0")

    with patch("src.pipeline.process.resolve_url") as mock_resolve:
        mock_resolve.return_value = ("https://example.com", LONG_HTML, [
            {"url_attempted": "https://example.com", "http_status_code": 200,
             "text_length_extracted": 1000, "error_type": None, "error_message": None,
             "outcome": "success"}
        ])
        main_row, log_rows, js_fallback, raw_html_rows = process_company(row, cfg, limiter, robots)

    assert len(raw_html_rows) == 1
    assert raw_html_rows[0].company_id == "C1"
    assert raw_html_rows[0].base_url == "https://example.com"
    assert raw_html_rows[0].url == "https://example.com"
    assert raw_html_rows[0].page_role == "homepage"
    assert raw_html_rows[0].extraction_mode == "static"
    assert raw_html_rows[0].html == LONG_HTML
