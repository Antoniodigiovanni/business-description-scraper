from __future__ import annotations

from typing import Optional
from urllib.parse import urlparse

from ..config import Config
from ..extraction.discovery import discover_pages
from ..io.io_utils import CompanyRow, JsFallbackRow, LogRow, MainRow, RawHtmlRow
from ..scraping.rate_limit import HostRateLimiter
from ..scraping.robots import RobotsCache
from ..scraping.scraper import (
    extract_text,
    failure_status,
    resolve_url,
    should_try_js_after_static_failure,
)
from .scraping import maybe_escalate_to_js, scrape_discovered_pages, scrape_page
from .utils import (
    build_raw_html_rows,
    format_page_text,
    make_failed_main_row,
    make_log_row,
    now_iso,
)


def _process_js_only(
    row: CompanyRow,
    cfg: Config,
    limiter: HostRateLimiter,
    robots: RobotsCache,
    js_renderer: object,
    ts: str,
) -> tuple[MainRow, list[LogRow], None, list[RawHtmlRow]]:
    """Scrape all pages for a company using Playwright only (use_js: true path)."""
    log_rows: list[LogRow] = []
    threshold = cfg.scraping.min_text_threshold_chars

    resolved_url = None
    homepage_text = ""
    homepage_html: Optional[str] = None
    for url in row.urls:
        status, text, error, html = js_renderer.render_and_extract_with_html(url)  # type: ignore[attr-defined]
        outcome = "success" if html else "failed_final"
        log_rows.append(make_log_row(
            row.company_id, url, 1, ts,
            http_status=status, mode="js", text_len=len(text),
            error_type=failure_status(status, error) if error else None,
            error_msg=error, outcome=outcome,
        ))
        if html:
            resolved_url = url
            homepage_text = text
            homepage_html = html
            break

    if resolved_url is None:
        status = failure_status(log_rows[0].http_status_code, log_rows[0].error_message) if log_rows else "all_urls_failed"
        return make_failed_main_row(row.company_id, ts, status), log_rows, None, []

    static_html, _, _ = scrape_page(resolved_url, cfg, limiter, robots)
    additional_urls: list[str] = []
    if static_html:
        additional_urls = discover_pages(
            static_html, resolved_url, cfg.page_discovery, cfg.scraping.max_pages_per_company
        )

    disc_texts, disc_htmls, disc_logs = scrape_discovered_pages(
        additional_urls, row.company_id, resolved_url, "js", cfg, limiter, robots, js_renderer
    )
    log_rows.extend(disc_logs)
    total_chars = len(homepage_text) + sum(len(t) for t in disc_texts)
    status_val = "success" if total_chars >= threshold else "thin_content"

    raw_html_rows = build_raw_html_rows(
        row.company_id, resolved_url,
        homepage_html, "js",
        additional_urls, disc_htmls, "js",
        ts,
    )
    homepage_slug = urlparse(resolved_url).path.rstrip("/") or "/"
    return MainRow(
        company_id=row.company_id,
        resolved_url=resolved_url,
        homepage_text=f"[{homepage_slug}]\n{homepage_text}" if homepage_text else None,
        discovered_pages_text=format_page_text(additional_urls, disc_texts) or None,
        total_chars=total_chars,
        pages_scraped_count=1 + sum(1 for text in disc_texts if text),
        extraction_mode_used="js",
        scrape_timestamp=ts,
        status=status_val,
    ), log_rows, None, raw_html_rows


def _process_static(
    row: CompanyRow,
    cfg: Config,
    limiter: HostRateLimiter,
    robots: RobotsCache,
    js_renderer: Optional[object],
    ts: str,
) -> tuple[MainRow, list[LogRow], Optional[JsFallbackRow], list[RawHtmlRow]]:
    """Scrape a company starting with a static fetch, optionally escalating to JS (use_js: false/optional path)."""
    resolved_url, homepage_html, attempt_entries = resolve_url(
        row.urls,
        timeout=cfg.scraping.request_timeout_seconds,
        user_agent=cfg.scraping.user_agent,
        max_retries=cfg.scraping.max_retries,
        backoff_seconds=cfg.scraping.retry_backoff_seconds,
        min_text_chars=cfg.scraping.min_text_threshold_chars,
    )
    log_rows = [
        make_log_row(
            row.company_id, e["url_attempted"], i + 1, ts,
            http_status=e.get("http_status_code"), mode="static",
            text_len=e["text_length_extracted"],
            error_type=e.get("error_type"), error_msg=e.get("error_message"),
            outcome=e["outcome"],
        )
        for i, e in enumerate(attempt_entries)
    ]

    homepage_text = extract_text(homepage_html) if homepage_html else ""
    extraction_mode = "static"
    effective_homepage_html: Optional[str] = homepage_html

    if resolved_url is None or homepage_html is None:
        if cfg.scraping.use_js == "optional" and js_renderer is not None:
            for e in attempt_entries:
                http_status = e.get("http_status_code")
                if not should_try_js_after_static_failure(http_status):
                    continue
                candidate_url = e["url_attempted"]
                log_rows.append(make_log_row(
                    row.company_id, candidate_url, len(log_rows) + 1, ts,
                    http_status=None, mode="js", text_len=0,
                    error_type=None,
                    error_msg=f"JS escalation after static {http_status}",
                    outcome="retried",
                ))
                status, js_text, error, js_html = js_renderer.render_and_extract_with_html(candidate_url)  # type: ignore[attr-defined]
                log_rows.append(make_log_row(
                    row.company_id, candidate_url, len(log_rows) + 1, ts,
                    http_status=status, mode="js", text_len=len(js_text),
                    error_type=failure_status(status, error) if error else None,
                    error_msg=error, outcome="success" if js_html else "failed_final",
                ))
                if js_html:
                    resolved_url = candidate_url
                    homepage_html = js_html
                    effective_homepage_html = js_html
                    homepage_text = js_text
                    extraction_mode = "js_after_static_failed"
                    break
        if resolved_url is None or homepage_html is None:
            first_error = attempt_entries[0] if attempt_entries else {}
            status = failure_status(
                first_error.get("http_status_code"),
                first_error.get("error_message"),
            )
            return make_failed_main_row(row.company_id, ts, status), log_rows, None, []

    if cfg.scraping.use_js == "optional" and js_renderer is not None and extraction_mode == "static":
        homepage_text, effective_homepage_html, extraction_mode = maybe_escalate_to_js(
            resolved_url, homepage_html, homepage_text, row.company_id, log_rows, cfg, js_renderer
        )

    additional_urls = discover_pages(
        homepage_html, resolved_url, cfg.page_discovery, max_pages=cfg.scraping.max_pages_per_company
    )
    page_mode = "js" if extraction_mode == "js_after_static_failed" else "static"
    disc_texts, disc_htmls, disc_logs = scrape_discovered_pages(
        additional_urls, row.company_id, resolved_url, page_mode, cfg, limiter, robots,
        js_renderer if page_mode == "js" else None,
    )
    log_rows.extend(disc_logs)

    total_chars = len(homepage_text) + sum(len(t) for t in disc_texts)
    threshold = cfg.scraping.min_text_threshold_chars

    js_fallback: Optional[JsFallbackRow] = None
    if total_chars < threshold:
        status = "thin_content"
        if cfg.scraping.use_js == "false":
            js_fallback = JsFallbackRow(
                company_id=row.company_id,
                url=resolved_url,
                text_length=total_chars,
                reason=f"Total chars {total_chars} < threshold {threshold}",
            )
    else:
        status = "success"

    raw_html_rows = build_raw_html_rows(
        row.company_id, resolved_url,
        effective_homepage_html, extraction_mode,
        additional_urls, disc_htmls, page_mode,
        ts,
    )
    homepage_slug = urlparse(resolved_url).path.rstrip("/") or "/"
    return MainRow(
        company_id=row.company_id,
        resolved_url=resolved_url,
        homepage_text=f"[{homepage_slug}]\n{homepage_text}" if homepage_text else None,
        discovered_pages_text=format_page_text(additional_urls, disc_texts) or None,
        total_chars=total_chars,
        pages_scraped_count=1 + sum(1 for text in disc_texts if text),
        extraction_mode_used=extraction_mode,
        scrape_timestamp=ts,
        status=status,
    ), log_rows, js_fallback, raw_html_rows


def process_company(
    row: CompanyRow,
    cfg: Config,
    limiter: HostRateLimiter,
    robots: RobotsCache,
    js_renderer: Optional[object] = None,
) -> tuple[MainRow, list[LogRow], Optional[JsFallbackRow], list[RawHtmlRow]]:
    """Entry point for per-company scraping; dispatches to JS-only or static path based on config."""
    ts = now_iso()
    if not row.urls:
        return make_failed_main_row(row.company_id, ts, "no_urls_provided"), [], None, []
    if cfg.scraping.use_js == "true":
        assert js_renderer is not None
        return _process_js_only(row, cfg, limiter, robots, js_renderer, ts)
    return _process_static(row, cfg, limiter, robots, js_renderer, ts)
