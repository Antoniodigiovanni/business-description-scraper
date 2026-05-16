from __future__ import annotations

import logging
import threading
import urllib.robotparser
from typing import Optional
from urllib.parse import urlparse

import requests

logger = logging.getLogger(__name__)


class RobotsCache:
    """Fetches and caches robots.txt per domain.

    On fetch error (404, timeout, connection failure) the domain is treated
    as fully allowed — the safe failure mode for a scraper is to proceed
    rather than silently block all URLs for an unreachable robots.txt.
    None in the cache means allow-all.
    """

    def __init__(self, user_agent: str, timeout_seconds: int = 10) -> None:
        self._user_agent = user_agent
        self._timeout = timeout_seconds
        self._cache: dict[str, Optional[urllib.robotparser.RobotFileParser]] = {}
        self._lock = threading.Lock()

    def _fetch_parser(self, domain: str) -> Optional[urllib.robotparser.RobotFileParser]:
        """Fetch and parse robots.txt for domain; return None if unreachable or non-200."""
        robots_url = f"https://{domain}/robots.txt"
        try:
            resp = requests.get(
                robots_url,
                timeout=self._timeout,
                headers={"User-Agent": self._user_agent},
            )
            if resp.status_code == 200:
                parser = urllib.robotparser.RobotFileParser()
                parser.parse(resp.text.splitlines())
                return parser
            logger.debug(
                "robots.txt for %s returned HTTP %s — treating as allow-all",
                domain,
                resp.status_code,
            )
        except requests.RequestException as exc:
            logger.debug(
                "Failed to fetch robots.txt for %s (%s) — treating as allow-all",
                domain,
                exc,
            )
        return None

    def _get_parser(self, domain: str) -> Optional[urllib.robotparser.RobotFileParser]:
        """Return the cached parser for domain, fetching it on first access."""
        with self._lock:
            if domain not in self._cache:
                self._cache[domain] = self._fetch_parser(domain)
            return self._cache[domain]

    def can_fetch(self, url: str) -> bool:
        """Return True if robots.txt permits scraping this URL with the configured user agent."""
        domain = urlparse(url).netloc
        if not domain:
            return True
        parser = self._get_parser(domain)
        if parser is None:
            return True
        return parser.can_fetch(self._user_agent, url)
