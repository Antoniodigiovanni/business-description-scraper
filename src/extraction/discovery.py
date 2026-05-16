from __future__ import annotations

import logging
from typing import TYPE_CHECKING
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup
from trafilatura.sitemaps import sitemap_search

if TYPE_CHECKING:
    from ..config import PageDiscoveryConfig

logger = logging.getLogger(__name__)


def _same_host(base_url: str, link_url: str) -> bool:
    """Return True if both URLs share the same netloc."""
    return urlparse(base_url).netloc == urlparse(link_url).netloc


def _keyword_matches(url: str, anchor_text: str, keywords: list[str]) -> bool:
    """Return True if any keyword appears in the URL path slug or anchor text."""
    slug = urlparse(url).path.lower()
    text = anchor_text.lower()
    return any(kw in slug or kw in text for kw in keywords)


def extract_nav_links(html: str, base_url: str, keywords: list[str]) -> list[str]:
    """Extract internal links from <nav> and header <a> tags matching keywords."""
    soup = BeautifulSoup(html, "lxml")
    candidates: list[tuple[str, str]] = []

    for nav in soup.find_all("nav"):
        for a in nav.find_all("a", href=True):
            candidates.append((a["href"], a.get_text(strip=True)))

    header = soup.find("header")
    if header:
        for a in header.find_all("a", href=True):
            candidates.append((a["href"], a.get_text(strip=True)))

    seen: set[str] = set()
    result: list[str] = []

    for href, text in candidates:
        absolute = urljoin(base_url, href)
        if absolute in seen:
            continue
        if not _same_host(base_url, absolute):
            continue
        if _keyword_matches(absolute, text, keywords):
            seen.add(absolute)
            result.append(absolute)

    return result


def sitemap_fallback(
    base_url: str,
    max_pages: int = 15,
    max_sitemaps: int = 25,
) -> list[str]:
    """Return a small, relevant URL set from the site's sitemap via trafilatura."""
    try:
        bounded_sitemaps = max(1, min(max_sitemaps, max(max_pages * 2, 1)))
        urls = sitemap_search(base_url, sleep_time=0, max_sitemaps=bounded_sitemaps)
        return list(urls) if urls else []
    except Exception as exc:
        logger.debug("Sitemap search failed for %s: %s", base_url, exc)
        return []


def discover_pages(
    homepage_html: str,
    base_url: str,
    config: PageDiscoveryConfig,
    max_pages: int,
) -> list[str]:
    """Return list of additional page URLs to scrape (not including homepage)."""
    if not config.follow_nav_links:
        return []

    nav_links = extract_nav_links(homepage_html, base_url, config.nav_link_keywords)
    logger.debug("Nav links found for %s: %d", base_url, len(nav_links))

    use_sitemap = config.use_sitemap_search and (
        not config.sitemap_only_if_nav_failed or len(nav_links) == 0
    )

    if use_sitemap:
        sitemap_links = sitemap_fallback(
            base_url,
            max_pages=max_pages,
            max_sitemaps=getattr(config, "sitemap_max_sitemaps", 25),
        )
        logger.debug("Sitemap links found for %s: %d", base_url, len(sitemap_links))
        combined: list[str] = nav_links[:]
        seen = set(nav_links)
        for url in sitemap_links:
            if len(combined) >= max_pages - 1:
                break
            if not _same_host(base_url, url):
                continue
            if not _keyword_matches(url, "", config.nav_link_keywords):
                continue
            if url not in seen:
                combined.append(url)
                seen.add(url)
    else:
        combined = nav_links

    return combined[: max_pages - 1]
