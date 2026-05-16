from __future__ import annotations

from unittest.mock import MagicMock, call, patch

import pytest
import requests as req_lib

from src.scraping.scraper import NO_STATUS, extract_text, fetch, fetch_with_retry, resolve_url


# ---------------------------------------------------------------------------
# fetch
# ---------------------------------------------------------------------------

def _mock_response(status: int, text: str = "") -> MagicMock:
    resp = MagicMock()
    resp.status_code = status
    resp.text = text
    resp.raise_for_status = MagicMock()
    if status >= 400:
        exc = req_lib.exceptions.HTTPError(response=resp)
        resp.raise_for_status.side_effect = exc
    return resp


def test_fetch_success() -> None:
    with patch("src.scraping.scraper.requests.get", return_value=_mock_response(200, "<html>hello</html>")):
        status, html, error = fetch("http://example.com", 10, "Bot/1.0")
    assert status == 200
    assert html == "<html>hello</html>"
    assert error is None


def test_fetch_timeout() -> None:
    with patch("src.scraping.scraper.requests.get", side_effect=req_lib.exceptions.Timeout()):
        status, html, error = fetch("http://example.com", 10, "Bot/1.0")
    assert status == NO_STATUS
    assert html is None
    assert "Timeout" in error


def test_fetch_connection_error() -> None:
    with patch("src.scraping.scraper.requests.get", side_effect=req_lib.exceptions.ConnectionError()):
        status, html, error = fetch("http://example.com", 10, "Bot/1.0")
    assert status == NO_STATUS
    assert html is None


def test_fetch_404() -> None:
    with patch("src.scraping.scraper.requests.get", return_value=_mock_response(404)):
        status, html, error = fetch("http://example.com", 10, "Bot/1.0")
    assert status == 404
    assert html is None


# ---------------------------------------------------------------------------
# fetch_with_retry
# ---------------------------------------------------------------------------

def test_retry_on_500_then_200() -> None:
    resp_500 = _mock_response(500)
    resp_200 = _mock_response(200, "<html>ok</html>")

    with patch("src.scraping.scraper.requests.get", side_effect=[resp_500, resp_200]), \
         patch("src.scraping.scraper.time.sleep"):
        status, html, error, attempts = fetch_with_retry(
            "http://example.com", 10, "Bot", max_retries=2, backoff_seconds=0.0
        )

    assert status == 200
    assert html == "<html>ok</html>"
    assert attempts == 2


def test_no_retry_on_404() -> None:
    with patch("src.scraping.scraper.requests.get", return_value=_mock_response(404)) as mock_get:
        status, html, error, attempts = fetch_with_retry(
            "http://example.com", 10, "Bot", max_retries=3, backoff_seconds=0.0
        )

    assert mock_get.call_count == 1
    assert status == 404
    assert attempts == 1


def test_exhausts_retries_on_timeout() -> None:
    with patch("src.scraping.scraper.requests.get", side_effect=req_lib.exceptions.Timeout()), \
         patch("src.scraping.scraper.time.sleep"):
        status, html, error, attempts = fetch_with_retry(
            "http://example.com", 10, "Bot", max_retries=2, backoff_seconds=0.0
        )

    assert attempts == 3  # initial + 2 retries
    assert html is None


# ---------------------------------------------------------------------------
# resolve_url
# ---------------------------------------------------------------------------

LONG_TEXT = "word " * 200  # >500 chars


def test_resolve_picks_first_viable() -> None:
    dead_resp = _mock_response(500)
    good_resp = _mock_response(200, f"<html><body><p>{LONG_TEXT}</p></body></html>")

    with patch("src.scraping.scraper.requests.get", side_effect=[dead_resp, good_resp]), \
         patch("src.scraping.scraper.time.sleep"):
        resolved, html, log = resolve_url(
            ["http://dead.com", "http://good.com"],
            timeout=10,
            user_agent="Bot",
            max_retries=0,
            backoff_seconds=0.0,
            min_text_chars=500,
        )

    assert resolved == "http://good.com"
    assert html is not None


def test_resolve_accepts_reachable_thin_homepage() -> None:
    thin_resp = _mock_response(200, "<html><body><p>Short homepage.</p></body></html>")

    with patch("src.scraping.scraper.requests.get", return_value=thin_resp):
        resolved, html, log = resolve_url(
            ["http://thin.com"],
            timeout=10,
            user_agent="Bot",
            max_retries=0,
            backoff_seconds=0.0,
            min_text_chars=500,
        )

    assert resolved == "http://thin.com"
    assert html is not None
    assert log[0]["outcome"] == "thin_homepage"


def test_resolve_returns_none_when_all_fail() -> None:
    with patch("src.scraping.scraper.requests.get", return_value=_mock_response(404)):
        resolved, html, log = resolve_url(
            ["http://a.com", "http://b.com"],
            timeout=10,
            user_agent="Bot",
            max_retries=0,
            backoff_seconds=0.0,
            min_text_chars=500,
        )

    assert resolved is None
    assert html is None
    assert len(log) == 2
