from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional
from urllib.parse import urlparse

from ..io.io_utils import JsFallbackRow, LogRow, MainRow, RawHtmlRow


def host(url: str) -> str:
    return urlparse(url).netloc


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def format_page_text(urls: list[str], texts: list[str]) -> str:
    """Label each page's text with its URL path so LLMs can distinguish content by section."""
    sections = []
    for url, text in zip(urls, texts):
        if not text:
            continue
        slug = urlparse(url).path.rstrip("/") or "/"
        sections.append(f"[{slug}]\n{text}")
    return "\n\n".join(sections)


def make_failed_main_row(company_id: str, ts: str, status: str) -> MainRow:
    """Return a zero-content MainRow with the given failure status."""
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


def make_log_row(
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
    """Construct a LogRow from flat keyword arguments."""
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


def build_raw_html_rows(
    company_id: str,
    base_url: str,
    homepage_html: Optional[str],
    homepage_mode: str,
    discovered_urls: list[str],
    discovered_htmls: list[Optional[str]],
    discovered_mode: str,
    ts: str,
) -> list[RawHtmlRow]:
    """Build RawHtmlRow records for the homepage and any discovered pages that yielded HTML."""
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
