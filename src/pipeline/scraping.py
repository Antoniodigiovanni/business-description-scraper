from __future__ import annotations

import logging
from typing import Optional

from ..config import Config
from ..extraction.heuristics import needs_js_rendering
from ..io.io_utils import LogRow
from ..scraping.rate_limit import HostRateLimiter
from ..scraping.robots import RobotsCache
from ..scraping.scraper import extract_text, failure_status, fetch_with_retry
from .utils import host, make_log_row, now_iso

logger = logging.getLogger(__name__)


def scrape_page(
    url: str,
    cfg: Config,
    limiter: HostRateLimiter,
    robots: RobotsCache,
) -> tuple[Optional[str], Optional[str], Optional[int]]:
    """Fetch one page respecting robots.txt and rate limiting. Returns (html, error, status)."""
    if cfg.scraping.respect_robots_txt and not robots.can_fetch(url):
        logger.debug("robots.txt disallows %s — skipping", url)
        return None, "robots_disallowed", None
    limiter.wait(host(url))
    status, html, error, _ = fetch_with_retry(
        url,
        timeout=cfg.scraping.request_timeout_seconds,
        user_agent=cfg.scraping.user_agent,
        max_retries=cfg.scraping.max_retries,
        backoff_seconds=cfg.scraping.retry_backoff_seconds,
    )
    return html, error, status


def scrape_discovered_pages(
    urls: list[str],
    company_id: str,
    base_url: str,
    mode: str,
    cfg: Config,
    limiter: HostRateLimiter,
    robots: RobotsCache,
    js_renderer: Optional[object],
) -> tuple[list[str], list[Optional[str]], list[LogRow]]:
    """Scrape discovered pages. Returns (texts, htmls, log_rows)."""
    texts: list[str] = []
    htmls: list[Optional[str]] = []
    log_rows: list[LogRow] = []
    for page_url in urls:
        ts = now_iso()
        if mode == "js":
            assert js_renderer is not None
            status, text, error, html = js_renderer.render_and_extract_with_html(page_url)  # type: ignore[attr-defined]
        else:
            html, error, status = scrape_page(page_url, cfg, limiter, robots)
            text = extract_text(html) if html else ""
        texts.append(text)
        htmls.append(html if text else None)
        log_rows.append(make_log_row(
            company_id, page_url, 1, ts,
            http_status=status, mode=mode, text_len=len(text),
            error_type=(
                error if error == "robots_disallowed"
                else failure_status(status, error) if error
                else None
            ),
            error_msg=error if isinstance(error, str) else None,
            outcome="success" if text else "failed_final",
        ))
    return texts, htmls, log_rows


def maybe_escalate_to_js(
    resolved_url: str,
    homepage_html: str,
    homepage_text: str,
    company_id: str,
    log_rows: list[LogRow],
    cfg: Config,
    js_renderer: object,
) -> tuple[str, Optional[str], str]:
    """Run JS heuristic; escalate if needed. Returns (text, html, mode)."""
    js_needed, reason = needs_js_rendering(
        homepage_html, homepage_text,
        cfg.scraping.min_text_threshold_chars,
        cfg.js_rendering.needs_js_heuristic,
    )
    if not js_needed:
        return homepage_text, homepage_html, "static"

    logger.debug("JS escalation for %s: %s", resolved_url, reason)
    log_rows.append(make_log_row(
        company_id, resolved_url, len(log_rows) + 1, now_iso(),
        http_status=None, mode="js", text_len=0,
        error_type=None, error_msg=f"JS escalation: {reason}", outcome="retried",
    ))
    _, js_text, _, js_html = js_renderer.render_and_extract_with_html(resolved_url)  # type: ignore[attr-defined]
    if js_text:
        return js_text, js_html, "js_after_static_failed"
    return homepage_text, homepage_html, "static"
