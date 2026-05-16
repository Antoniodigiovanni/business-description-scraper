from __future__ import annotations

import argparse
import logging
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

from config import Config, load_config
from discovery import discover_pages
from heuristics import needs_js_rendering
from io_utils import (
    CompanyRow,
    JsFallbackQueueWriter,
    JsFallbackRow,
    LogRow,
    LogWriter,
    MainOutputWriter,
    MainRow,
    RawHtmlRow,
    RawHtmlWriter,
    already_processed_ids,
    read_input,
)
from rate_limit import HostRateLimiter
from robots import RobotsCache
from scraper import extract_text, fetch_with_retry, resolve_url

logger = logging.getLogger(__name__)


def _setup_logging(cfg: Config) -> None:
    level = getattr(logging, cfg.logging.level, logging.INFO)
    fmt = "%(asctime)s %(levelname)-8s %(name)s: %(message)s"
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if cfg.logging.log_file:
        cfg.logging.log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(cfg.logging.log_file))
    logging.basicConfig(level=level, format=fmt, handlers=handlers)


def _host(url: str) -> str:
    return urlparse(url).netloc


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _format_page_text(urls: list[str], texts: list[str]) -> str:
    """ Label each page's text with its URL path so LLMs can distinguish content by section. """
    sections = []
    for url, text in zip(urls, texts):
        slug = urlparse(url).path.rstrip("/") or "/"
        sections.append(f"[{slug}]\n{text}")
    return "\n\n".join(sections)


def _make_failed_main_row(company_id: str, ts: str, status: str) -> MainRow:
    return MainRow(
        company_id=company_id,
        resolved_url=None,
        homepage_text=None,
        discovered_pages_text=None,
        total_chars=0,
        pages_scraped_count=0,
        extraction_mode_used="none",
        scrape_timestamp=ts,
        status=status,
    )


# ---------------------------------------------------------------------------
# Page fetching helpers
# ---------------------------------------------------------------------------

def _scrape_page(
    url: str,
    cfg: Config,
    limiter: HostRateLimiter,
    robots: RobotsCache,
) -> tuple[Optional[str], Optional[str]]:
    """Fetch one page respecting robots.txt and rate limiting. Returns (html, error)."""
    if cfg.scraping.respect_robots_txt and not robots.can_fetch(url):
        logger.debug("robots.txt disallows %s — skipping", url)
        return None, "robots_disallowed"
    limiter.wait(_host(url))
    _, html, error, _ = fetch_with_retry(
        url,
        timeout=cfg.scraping.request_timeout_seconds,
        user_agent=cfg.scraping.user_agent,
        max_retries=cfg.scraping.max_retries,
        backoff_seconds=cfg.scraping.retry_backoff_seconds,
    )
    return html, error


def _make_log_row(
    company_id: str,
    url: str,
    attempt_num: int,
    ts: str,
    http_status: Optional[int],
    mode: str,
    text_len: int,
    error_type: Optional[str],
    error_msg: Optional[str],
    outcome: str,
) -> LogRow:
    return LogRow(
        company_id=company_id,
        url_attempted=url,
        attempt_number=attempt_num,
        timestamp=ts,
        http_status_code=http_status,
        extraction_mode=mode,
        text_length_extracted=text_len,
        error_type=error_type,
        error_message=error_msg,
        outcome=outcome,
    )


def _scrape_discovered_pages(
    urls: list[str],
    company_id: str,
    base_url: str,
    mode: str,
    cfg: Config,
    limiter: HostRateLimiter,
    robots: RobotsCache,
    js_renderer: Optional[object],
) -> tuple[list[str], list[Optional[str]], list[LogRow]]:
    """Scrape discovered pages. Returns (texts, htmls, log_rows).

    htmls entries are None when the page failed or when JS mode discards HTML.
    """
    texts: list[str] = []
    htmls: list[Optional[str]] = []
    log_rows: list[LogRow] = []
    for page_url in urls:
        ts = _now_iso()
        if mode == "js":
            assert js_renderer is not None
            status, text, error, html = js_renderer.render_and_extract_with_html(page_url)  # type: ignore[attr-defined]
        else:
            html, error = _scrape_page(page_url, cfg, limiter, robots)
            text = extract_text(html) if html else ""
            status = None
        if text:
            texts.append(text)
        htmls.append(html if text else None)
        log_rows.append(_make_log_row(
            company_id, page_url, 1, ts,
            http_status=status, mode=mode, text_len=len(text),
            error_type=type(error).__name__ if error else None,
            error_msg=error if isinstance(error, str) else None,
            outcome="success" if text else "failed_final",
        ))
    return texts, htmls, log_rows


def _build_raw_html_rows(
    company_id: str,
    base_url: str,
    homepage_html: Optional[str],
    homepage_mode: str,
    discovered_urls: list[str],
    discovered_htmls: list[Optional[str]],
    discovered_mode: str,
    ts: str,
) -> list[RawHtmlRow]:
    rows: list[RawHtmlRow] = []
    if homepage_html:
        rows.append(RawHtmlRow(
            company_id=company_id,
            base_url=base_url,
            url=base_url,
            page_role="homepage",
            extraction_mode=homepage_mode,
            html=homepage_html,
            scrape_timestamp=ts,
        ))
    for url, html in zip(discovered_urls, discovered_htmls):
        if html:
            rows.append(RawHtmlRow(
                company_id=company_id,
                base_url=base_url,
                url=url,
                page_role="discovered",
                extraction_mode=discovered_mode,
                html=html,
                scrape_timestamp=ts,
            ))
    return rows


# ---------------------------------------------------------------------------
# Mode-specific processing
# ---------------------------------------------------------------------------

def _process_js_only(
    row: CompanyRow,
    cfg: Config,
    limiter: HostRateLimiter,
    robots: RobotsCache,
    js_renderer: object,
    ts: str,
) -> tuple[MainRow, list[LogRow], None, list[RawHtmlRow]]:
    log_rows: list[LogRow] = []
    threshold = cfg.scraping.min_text_threshold_chars

    resolved_url = None
    homepage_text = ""
    homepage_html: Optional[str] = None
    for url in row.urls:
        status, text, error, html = js_renderer.render_and_extract_with_html(url)  # type: ignore[attr-defined]
        outcome = "success" if text and len(text) > threshold else "failed_final"
        log_rows.append(_make_log_row(
            row.company_id, url, 1, ts,
            http_status=status, mode="js", text_len=len(text),
            error_type=None, error_msg=error, outcome=outcome,
        ))
        if outcome == "success":
            resolved_url = url
            homepage_text = text
            homepage_html = html
            break

    if resolved_url is None:
        return _make_failed_main_row(row.company_id, ts, "all_urls_failed"), log_rows, None, []

    additional_urls: list[str] = []
    static_html, _ = _scrape_page(resolved_url, cfg, limiter, robots)
    if static_html:
        additional_urls = discover_pages(
            static_html, resolved_url, cfg.page_discovery, cfg.scraping.max_pages_per_company
        )

    disc_texts, disc_htmls, disc_logs = _scrape_discovered_pages(
        additional_urls, row.company_id, resolved_url, "js", cfg, limiter, robots, js_renderer
    )
    log_rows.extend(disc_logs)
    total_chars = len(homepage_text) + sum(len(t) for t in disc_texts)
    status_val = "success" if total_chars >= threshold else "thin_content"

    raw_html_rows = _build_raw_html_rows(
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
        discovered_pages_text=_format_page_text(additional_urls, disc_texts) or None,
        total_chars=total_chars,
        pages_scraped_count=1 + len(disc_texts),
        extraction_mode_used="js",
        scrape_timestamp=ts,
        status=status_val,
    ), log_rows, None, raw_html_rows


def _maybe_escalate_to_js(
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
    log_rows.append(_make_log_row(
        company_id, resolved_url, len(log_rows) + 1, _now_iso(),
        http_status=None, mode="js", text_len=0,
        error_type=None, error_msg=f"JS escalation: {reason}", outcome="retried",
    ))
    _, js_text, _, js_html = js_renderer.render_and_extract_with_html(resolved_url)  # type: ignore[attr-defined]
    if js_text:
        return js_text, js_html, "js_after_static_failed"
    return homepage_text, homepage_html, "static"


def _process_static(
    row: CompanyRow,
    cfg: Config,
    limiter: HostRateLimiter,
    robots: RobotsCache,
    js_renderer: Optional[object],
    ts: str,
) -> tuple[MainRow, list[LogRow], Optional[JsFallbackRow], list[RawHtmlRow]]:
    resolved_url, homepage_html, attempt_entries = resolve_url(
        row.urls,
        timeout=cfg.scraping.request_timeout_seconds,
        user_agent=cfg.scraping.user_agent,
        max_retries=cfg.scraping.max_retries,
        backoff_seconds=cfg.scraping.retry_backoff_seconds,
        min_text_chars=cfg.scraping.min_text_threshold_chars,
    )
    log_rows = [
        _make_log_row(
            row.company_id, e["url_attempted"], i + 1, ts,
            http_status=e.get("http_status_code"), mode="static",
            text_len=e["text_length_extracted"],
            error_type=e.get("error_type"), error_msg=e.get("error_message"),
            outcome=e["outcome"],
        )
        for i, e in enumerate(attempt_entries)
    ]

    if resolved_url is None or homepage_html is None:
        return _make_failed_main_row(row.company_id, ts, "all_urls_failed"), log_rows, None, []

    homepage_text = extract_text(homepage_html)
    extraction_mode = "static"
    effective_homepage_html: Optional[str] = homepage_html

    if cfg.scraping.use_js == "optional" and js_renderer is not None:
        homepage_text, effective_homepage_html, extraction_mode = _maybe_escalate_to_js(
            resolved_url, homepage_html, homepage_text, row.company_id, log_rows, cfg, js_renderer
        )

    additional_urls = discover_pages(
        homepage_html, resolved_url, cfg.page_discovery, max_pages=cfg.scraping.max_pages_per_company
    )
    page_mode = "js" if extraction_mode == "js_after_static_failed" else "static"
    disc_texts, disc_htmls, disc_logs = _scrape_discovered_pages(
        additional_urls, row.company_id, resolved_url, page_mode, cfg, limiter, robots,
        js_renderer if page_mode == "js" else None,
    )
    log_rows.extend(disc_logs)

    total_chars = len(homepage_text) + sum(len(t) for t in disc_texts)
    threshold = cfg.scraping.min_text_threshold_chars

    if total_chars < threshold:
        status = "thin_content"
        js_fallback: Optional[JsFallbackRow] = None
        if cfg.scraping.use_js == "false":
            js_fallback = JsFallbackRow(
                company_id=row.company_id,
                url=resolved_url,
                text_length=total_chars,
                reason=f"Total chars {total_chars} < threshold {threshold}",
            )
    else:
        status = "success"
        js_fallback = None

    raw_html_rows = _build_raw_html_rows(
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
        discovered_pages_text=_format_page_text(additional_urls, disc_texts) or None,
        total_chars=total_chars,
        pages_scraped_count=1 + len(disc_texts),
        extraction_mode_used=extraction_mode,
        scrape_timestamp=ts,
        status=status,
    ), log_rows, js_fallback, raw_html_rows


# ---------------------------------------------------------------------------
# Public entry point per company
# ---------------------------------------------------------------------------

def process_company(
    row: CompanyRow,
    cfg: Config,
    limiter: HostRateLimiter,
    robots: RobotsCache,
    js_renderer: Optional[object] = None,
) -> tuple[MainRow, list[LogRow], Optional[JsFallbackRow], list[RawHtmlRow]]:
    ts = _now_iso()
    if not row.urls:
        return _make_failed_main_row(row.company_id, ts, "no_urls_provided"), [], None, []
    if cfg.scraping.use_js == "true":
        assert js_renderer is not None
        return _process_js_only(row, cfg, limiter, robots, js_renderer, ts)
    return _process_static(row, cfg, limiter, robots, js_renderer, ts)


# ---------------------------------------------------------------------------
# Batching and parallelism
# ---------------------------------------------------------------------------

def _group_by_domain(rows: list[CompanyRow]) -> dict[str, list[CompanyRow]]:
    groups: dict[str, list[CompanyRow]] = {}
    for row in rows:
        domain = _host(row.urls[0]) if row.urls else "__no_url__"
        groups.setdefault(domain, []).append(row)
    return groups


def _process_batch(
    rows: list[CompanyRow],
    cfg: Config,
    limiter: HostRateLimiter,
    robots: RobotsCache,
    main_writer: MainOutputWriter,
    log_writer: LogWriter,
    js_fallback_writer: Optional[JsFallbackQueueWriter],
    raw_html_writer: Optional[RawHtmlWriter],
    js_renderer: Optional[object] = None,
) -> None:
    for row in rows:
        try:
            main_row, log_rows, js_fallback, raw_html_rows = process_company(
                row, cfg, limiter, robots, js_renderer=js_renderer
            )
            main_writer.write(main_row)
            log_writer.write_many(log_rows)
            if js_fallback and js_fallback_writer:
                js_fallback_writer.write(js_fallback)
            if raw_html_rows and raw_html_writer:
                raw_html_writer.write_many(raw_html_rows)
            logger.info(
                "Completed %s: status=%s total_chars=%d",
                row.company_id, main_row.status, main_row.total_chars,
            )
        except Exception as exc:
            logger.error("Unexpected error processing %s: %s", row.company_id, exc, exc_info=True)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Business description scraper")
    parser.add_argument("--config", type=Path, required=True, help="Path to config.yaml")
    return parser.parse_args()


def _check_playwright(use_js: str) -> None:
    try:
        from playwright.sync_api import sync_playwright  # noqa: F401
    except ImportError:
        raise RuntimeError(
            f"use_js is set to '{use_js}' but playwright is not installed. "
            "Either install playwright (`pip install playwright && playwright install chromium`) "
            "or set use_js=false in the config."
        )


def run(cfg: Config) -> None:
    _setup_logging(cfg)

    if cfg.scraping.use_js in ("true", "optional"):
        _check_playwright(cfg.scraping.use_js)

    cfg.output.main_path.parent.mkdir(parents=True, exist_ok=True)
    processed_ids = already_processed_ids(cfg.output.main_path, cfg.output.main_format)
    logger.info("Resuming: %d companies already processed", len(processed_ids))

    all_rows = [r for r in read_input(cfg.input.path, cfg.input.format) if r.company_id not in processed_ids]
    logger.info("%d companies to process", len(all_rows))

    main_writer = MainOutputWriter(cfg.output.main_path, cfg.output.main_format)
    log_writer = LogWriter(cfg.output.log_path)
    js_fallback_writer = (
        JsFallbackQueueWriter(cfg.output.js_fallback_queue_path)
        if cfg.scraping.use_js == "false"
        else None
    )
    raw_html_writer = (
        RawHtmlWriter(cfg.output.raw_html_path)
        if cfg.output.raw_html_path
        else None
    )
    limiter = HostRateLimiter(cfg.scraping.per_host_rate_limit_seconds)
    robots = RobotsCache(cfg.scraping.user_agent, cfg.scraping.request_timeout_seconds)
    domain_groups = _group_by_domain(all_rows)

    def make_worker(rows: list[CompanyRow]) -> None:
        if cfg.scraping.use_js in ("true", "optional"):
            from js_scraper import JsRenderer  # noqa: PLC0415 — guarded import
            with JsRenderer(
                timeout_ms=cfg.js_rendering.playwright_timeout_seconds * 1000,
                wait_until=cfg.js_rendering.playwright_wait_until,
            ) as renderer:
                _process_batch(rows, cfg, limiter, robots, main_writer, log_writer,
                               js_fallback_writer, raw_html_writer, renderer)
        else:
            _process_batch(rows, cfg, limiter, robots, main_writer, log_writer,
                           js_fallback_writer, raw_html_writer)

    batches = list(domain_groups.values())
    if cfg.parallelism.enabled:
        with ThreadPoolExecutor(max_workers=cfg.parallelism.max_workers) as executor:
            futures = {executor.submit(make_worker, batch): batch for batch in batches}
            for future in as_completed(futures):
                exc = future.exception()
                if exc:
                    logger.error("Batch failed: %s", exc)
    else:
        for batch in batches:
            make_worker(batch)

    main_writer.close()
    logger.info("Done.")


def main() -> None:
    args = _parse_args()
    cfg = load_config(args.config)
    run(cfg)


if __name__ == "__main__":
    main()
