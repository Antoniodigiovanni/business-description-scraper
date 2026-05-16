from __future__ import annotations

import textwrap
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.scraping.rate_limit import HostRateLimiter
from src.scraping.robots import RobotsCache


# ---------------------------------------------------------------------------
# HostRateLimiter
# ---------------------------------------------------------------------------

def test_rate_limiter_enforces_interval() -> None:
    limiter = HostRateLimiter(min_interval_seconds=0.1)
    times: list[float] = []

    def call() -> None:
        limiter.wait("example.com")
        times.append(time.monotonic())

    call()
    call()

    assert times[1] - times[0] >= 0.09  # allow small timing slack


def test_rate_limiter_different_hosts_independent() -> None:
    limiter = HostRateLimiter(min_interval_seconds=0.15)
    start = time.monotonic()

    t1 = threading.Thread(target=lambda: limiter.wait("a.com"))
    t2 = threading.Thread(target=lambda: limiter.wait("b.com"))
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    elapsed = time.monotonic() - start
    # two different hosts should not block each other
    assert elapsed < 0.12


def test_rate_limiter_same_host_serialized() -> None:
    limiter = HostRateLimiter(min_interval_seconds=0.1)
    results: list[float] = []

    def worker() -> None:
        limiter.wait("same.com")
        results.append(time.monotonic())

    threads = [threading.Thread(target=worker) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    results.sort()
    gaps = [results[i + 1] - results[i] for i in range(len(results) - 1)]
    assert all(g >= 0.09 for g in gaps)


# ---------------------------------------------------------------------------
# RobotsCache
# ---------------------------------------------------------------------------

ROBOTS_TXT_ALLOW = textwrap.dedent("""\
    User-agent: *
    Allow: /
""")

ROBOTS_TXT_DISALLOW = textwrap.dedent("""\
    User-agent: *
    Disallow: /private/
""")


def _make_mock_response(text: str, status: int = 200) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status
    resp.text = text
    return resp


def test_robots_allows_permitted_url() -> None:
    cache = RobotsCache(user_agent="TestBot/1.0")
    with patch("src.scraping.robots.requests.get", return_value=_make_mock_response(ROBOTS_TXT_ALLOW)):
        assert cache.can_fetch("https://example.com/public/page") is True


def test_robots_disallows_blocked_path() -> None:
    cache = RobotsCache(user_agent="TestBot/1.0")
    with patch("src.scraping.robots.requests.get", return_value=_make_mock_response(ROBOTS_TXT_DISALLOW)):
        assert cache.can_fetch("https://example.com/private/secret") is False


def test_robots_allows_on_404() -> None:
    cache = RobotsCache(user_agent="TestBot/1.0")
    with patch("src.scraping.robots.requests.get", return_value=_make_mock_response("", status=404)):
        assert cache.can_fetch("https://example.com/anything") is True


def test_robots_allows_on_fetch_error() -> None:
    import requests as req_lib
    cache = RobotsCache(user_agent="TestBot/1.0")
    with patch("src.scraping.robots.requests.get", side_effect=req_lib.ConnectionError("timeout")):
        assert cache.can_fetch("https://example.com/anything") is True


def test_robots_caches_per_domain() -> None:
    cache = RobotsCache(user_agent="TestBot/1.0")
    with patch("src.scraping.robots.requests.get", return_value=_make_mock_response(ROBOTS_TXT_ALLOW)) as mock_get:
        cache.can_fetch("https://example.com/a")
        cache.can_fetch("https://example.com/b")
    # robots.txt should only be fetched once for the same domain
    assert mock_get.call_count == 1
