from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from src.extraction.discovery import discover_pages, extract_nav_links, sitemap_fallback


KEYWORDS = ["about", "company", "products", "services", "who-we-are"]

FIXTURE_HTML = """
<html>
<header>
  <a href="/home">Home</a>
  <a href="/about">About Us</a>
  <a href="/products/widgets">Widgets</a>
  <a href="https://external.com/page">External</a>
</header>
<nav>
  <a href="/services">Our Services</a>
  <a href="/contact">Contact</a>
  <a href="/who-we-are">Who We Are</a>
</nav>
<body><p>Main content</p></body>
</html>
"""

BASE_URL = "https://example.com"


# ---------------------------------------------------------------------------
# extract_nav_links
# ---------------------------------------------------------------------------

def test_nav_links_extracted() -> None:
    links = extract_nav_links(FIXTURE_HTML, BASE_URL, KEYWORDS)
    assert "https://example.com/about" in links
    assert "https://example.com/services" in links
    assert "https://example.com/who-we-are" in links


def test_nav_links_excludes_external() -> None:
    links = extract_nav_links(FIXTURE_HTML, BASE_URL, KEYWORDS)
    assert not any("external.com" in l for l in links)


def test_nav_links_excludes_non_keyword() -> None:
    links = extract_nav_links(FIXTURE_HTML, BASE_URL, KEYWORDS)
    assert "https://example.com/contact" not in links
    assert "https://example.com/home" not in links


def test_nav_links_keyword_in_slug() -> None:
    html = '<nav><a href="/company/overview">Overview</a></nav>'
    links = extract_nav_links(html, BASE_URL, KEYWORDS)
    assert "https://example.com/company/overview" in links


def test_nav_links_keyword_in_anchor_text() -> None:
    html = '<nav><a href="/our-story">Our Company Story</a></nav>'
    links = extract_nav_links(html, BASE_URL, KEYWORDS)
    assert "https://example.com/our-story" in links


def test_nav_links_deduped() -> None:
    html = """
    <header><a href="/about">About</a></header>
    <nav><a href="/about">About Us</a></nav>
    """
    links = extract_nav_links(html, BASE_URL, KEYWORDS)
    about_links = [l for l in links if "/about" in l]
    assert len(about_links) == 1


def test_nav_links_relative_normalized() -> None:
    html = '<nav><a href="../about">About</a></nav>'
    links = extract_nav_links(html, "https://example.com/sub/page", KEYWORDS)
    assert "https://example.com/about" in links


# ---------------------------------------------------------------------------
# discover_pages
# ---------------------------------------------------------------------------

def _make_config(
    follow_nav: bool = True,
    use_sitemap: bool = True,
    sitemap_only_if_nav_failed: bool = True,
    sitemap_max_sitemaps: int = 25,
) -> MagicMock:
    cfg = MagicMock()
    cfg.follow_nav_links = follow_nav
    cfg.use_sitemap_search = use_sitemap
    cfg.sitemap_only_if_nav_failed = sitemap_only_if_nav_failed
    cfg.nav_link_keywords = KEYWORDS
    cfg.sitemap_max_sitemaps = sitemap_max_sitemaps
    return cfg


def test_discover_pages_returns_nav_links(tmp_path) -> None:
    cfg = _make_config()
    pages = discover_pages(FIXTURE_HTML, BASE_URL, cfg, max_pages=15)
    assert any("about" in p for p in pages)
    assert any("services" in p for p in pages)


def test_discover_pages_caps_at_max_minus_one() -> None:
    cfg = _make_config(use_sitemap=False)
    pages = discover_pages(FIXTURE_HTML, BASE_URL, cfg, max_pages=3)
    assert len(pages) <= 2  # homepage takes 1 slot


def test_sitemap_fallback_not_called_when_nav_succeeds(tmp_path) -> None:
    cfg = _make_config(use_sitemap=True, sitemap_only_if_nav_failed=True)
    with patch("src.extraction.discovery.sitemap_fallback") as mock_sitemap:
        pages = discover_pages(FIXTURE_HTML, BASE_URL, cfg, max_pages=15)
    mock_sitemap.assert_not_called()


def test_sitemap_fallback_called_when_nav_empty() -> None:
    html = "<html><body>No nav here</body></html>"
    cfg = _make_config(use_sitemap=True, sitemap_only_if_nav_failed=True)
    with patch("src.extraction.discovery.sitemap_fallback", return_value=["https://example.com/about"]) as mock_sitemap:
        pages = discover_pages(html, BASE_URL, cfg, max_pages=15)
    mock_sitemap.assert_called_once()
    assert "https://example.com/about" in pages


def test_sitemap_fallback_filters_non_keyword_urls() -> None:
    html = "<html><body>No nav here</body></html>"
    cfg = _make_config(use_sitemap=True, sitemap_only_if_nav_failed=True)
    with patch(
        "src.extraction.discovery.sitemap_fallback",
        return_value=["https://example.com/blog/post", "https://example.com/services"],
    ):
        pages = discover_pages(html, BASE_URL, cfg, max_pages=15)
    assert pages == ["https://example.com/services"]


def test_sitemap_fallback_passes_bounded_max_sitemaps() -> None:
    with patch("src.extraction.discovery.sitemap_search", return_value=[]) as mock_search:
        sitemap_fallback(BASE_URL, max_pages=15, max_sitemaps=200)
    mock_search.assert_called_once_with(BASE_URL, sleep_time=0, max_sitemaps=30)


def test_discover_pages_stops_after_max_pages_from_sitemap() -> None:
    html = "<html><body>No nav here</body></html>"
    cfg = _make_config(use_sitemap=True, sitemap_only_if_nav_failed=True, sitemap_max_sitemaps=10)
    sitemap_urls = [
        "https://example.com/about",
        "https://example.com/services",
        "https://example.com/products",
        "https://example.com/company",
    ]
    with patch("src.extraction.discovery.sitemap_fallback", return_value=sitemap_urls):
        pages = discover_pages(html, BASE_URL, cfg, max_pages=3)
    assert pages == ["https://example.com/about", "https://example.com/services"]


def test_sitemap_always_used_when_flag_false() -> None:
    cfg = _make_config(use_sitemap=True, sitemap_only_if_nav_failed=False)
    with patch("src.extraction.discovery.sitemap_fallback", return_value=["https://example.com/extra"]) as mock_sitemap:
        pages = discover_pages(FIXTURE_HTML, BASE_URL, cfg, max_pages=15)
    mock_sitemap.assert_called_once()


def test_follow_nav_false_returns_empty() -> None:
    cfg = _make_config(follow_nav=False)
    pages = discover_pages(FIXTURE_HTML, BASE_URL, cfg, max_pages=15)
    assert pages == []
