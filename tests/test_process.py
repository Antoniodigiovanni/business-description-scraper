from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

from src.config import Config
from src.io.io_utils import CompanyRow
from src.pipeline import process_company
from src.scraping.rate_limit import HostRateLimiter
from src.scraping.robots import RobotsCache


def _cfg(tmp_path: Path, use_js: str = "optional") -> Config:
    return Config.model_validate({
        "input": {"path": "data/in.csv", "format": "csv"},
        "output": {
            "main_path": str(tmp_path / "out.csv"),
            "main_format": "csv",
            "log_path": str(tmp_path / "log.csv"),
            "js_fallback_queue_path": str(tmp_path / "jsq.csv"),
        },
        "scraping": {
            "use_js": use_js,
            "respect_robots_txt": False,
            "user_agent": "Bot/1.0",
            "request_timeout_seconds": 10,
            "per_host_rate_limit_seconds": 0.0,
            "max_retries": 0,
            "retry_backoff_seconds": 0.0,
            "max_pages_per_company": 3,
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
            "playwright_wait_until": "load",
        },
        "parallelism": {"enabled": False, "max_workers": 1},
    })


def test_optional_js_retries_static_403_and_succeeds(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, use_js="optional")
    row = CompanyRow(company_id="TSLA", urls=["https://www.tesla.com"])
    renderer = MagicMock()
    html = "<html><body><p>" + "electric vehicles energy storage " * 20 + "</p></body></html>"
    renderer.render_and_extract_with_html.return_value = (
        200,
        "electric vehicles energy storage " * 20,
        None,
        html,
    )

    with patch("src.pipeline.process.resolve_url") as mock_resolve:
        mock_resolve.return_value = (None, None, [{
            "url_attempted": "https://www.tesla.com",
            "http_status_code": 403,
            "text_length_extracted": 0,
            "error_type": "blocked_403",
            "error_message": "HTTPError 403",
            "outcome": "failed_final",
        }])
        main_row, log_rows, _, raw_html_rows = process_company(
            row, cfg, HostRateLimiter(0), RobotsCache("Bot/1.0"), renderer
        )

    assert main_row.status == "success"
    assert main_row.resolved_url == "https://www.tesla.com"
    assert main_row.extraction_mode_used == "js_after_static_failed"
    assert [r.extraction_mode for r in raw_html_rows] == ["js_after_static_failed"]
    assert any(l.outcome == "retried" and l.extraction_mode == "js" for l in log_rows)


def test_static_403_without_js_is_blocked_status(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, use_js="false")
    row = CompanyRow(company_id="TSLA", urls=["https://www.tesla.com"])

    with patch("src.pipeline.process.resolve_url") as mock_resolve:
        mock_resolve.return_value = (None, None, [{
            "url_attempted": "https://www.tesla.com",
            "http_status_code": 403,
            "text_length_extracted": 0,
            "error_type": "blocked_403",
            "error_message": "HTTPError 403",
            "outcome": "failed_final",
        }])
        main_row, _, _, _ = process_company(
            row, cfg, HostRateLimiter(0), RobotsCache("Bot/1.0")
        )

    assert main_row.status == "blocked_403"


def test_static_429_without_js_is_rate_limited_status(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, use_js="false")
    row = CompanyRow(company_id="RATE", urls=["https://example.com"])

    with patch("src.pipeline.process.resolve_url") as mock_resolve:
        mock_resolve.return_value = (None, None, [{
            "url_attempted": "https://example.com",
            "http_status_code": 429,
            "text_length_extracted": 0,
            "error_type": "rate_limited_429",
            "error_message": "HTTPError 429",
            "outcome": "failed_final",
        }])
        main_row, _, _, _ = process_company(
            row, cfg, HostRateLimiter(0), RobotsCache("Bot/1.0")
        )

    assert main_row.status == "rate_limited_429"


def test_thin_homepage_plus_discovered_text_succeeds(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, use_js="false")
    row = CompanyRow(company_id="DISC", urls=["https://example.com"])
    homepage_html = "<html><header><a href='/about'>About</a></header><p>Short.</p></html>"
    rich_text = "industrial controls and automation services " * 5

    with patch("src.pipeline.process.resolve_url") as mock_resolve, \
         patch("src.pipeline.process.discover_pages") as mock_discover, \
         patch("src.pipeline.process.scrape_discovered_pages") as mock_discovered:
        mock_resolve.return_value = ("https://example.com", homepage_html, [{
            "url_attempted": "https://example.com",
            "http_status_code": 200,
            "text_length_extracted": 6,
            "error_type": None,
            "error_message": None,
            "outcome": "thin_homepage",
        }])
        mock_discover.return_value = [
            "https://example.com/about",
            "https://example.com/services",
        ]
        mock_discovered.return_value = (
            ["", rich_text],
            [None, "<html><p>rich</p></html>"],
            [],
        )
        main_row, _, js_fallback, _ = process_company(
            row, cfg, HostRateLimiter(0), RobotsCache("Bot/1.0")
        )

    assert main_row.status == "success"
    assert main_row.total_chars >= cfg.scraping.min_text_threshold_chars
    assert main_row.pages_scraped_count == 2
    assert "[/services]" in (main_row.discovered_pages_text or "")
    assert "[/about]" not in (main_row.discovered_pages_text or "")
    assert js_fallback is None


def test_thin_homepage_plus_thin_discovery_stays_thin(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, use_js="false")
    row = CompanyRow(company_id="THIN", urls=["https://example.com"])
    homepage_html = "<html><header><a href='/about'>About</a></header><p>Short.</p></html>"

    with patch("src.pipeline.process.resolve_url") as mock_resolve, \
         patch("src.pipeline.process.discover_pages") as mock_discover, \
         patch("src.pipeline.process.scrape_discovered_pages") as mock_discovered:
        mock_resolve.return_value = ("https://example.com", homepage_html, [{
            "url_attempted": "https://example.com",
            "http_status_code": 200,
            "text_length_extracted": 6,
            "error_type": None,
            "error_message": None,
            "outcome": "thin_homepage",
        }])
        mock_discover.return_value = ["https://example.com/about"]
        mock_discovered.return_value = (["also short"], ["<html></html>"], [])
        main_row, _, js_fallback, _ = process_company(
            row, cfg, HostRateLimiter(0), RobotsCache("Bot/1.0")
        )

    assert main_row.status == "thin_content"
    assert js_fallback is not None
