from __future__ import annotations

import logging
import time
from typing import Optional, Tuple

import requests
import trafilatura

logger = logging.getLogger(__name__)

# Sentinel for "no HTTP status available" (connection-level errors)
NO_STATUS = -1


def fetch(
    url: str,
    timeout: int,
    user_agent: str,
) -> Tuple[int, Optional[str], Optional[str]]:
    """Return (http_status, html, error_message).

    http_status is NO_STATUS (-1) on connection-level failures.
    html is None on any error or non-200 response.
    """
    headers = {"User-Agent": user_agent}
    try:
        resp = requests.get(url, timeout=timeout, headers=headers, allow_redirects=True)
        resp.raise_for_status()
        return resp.status_code, resp.text, None
    except requests.exceptions.Timeout as exc:
        return NO_STATUS, None, f"Timeout: {exc}"
    except requests.exceptions.ConnectionError as exc:
        return NO_STATUS, None, f"ConnectionError: {exc}"
    except requests.exceptions.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else NO_STATUS
        return status, None, f"HTTPError {status}: {exc}"
    except requests.exceptions.RequestException as exc:
        return NO_STATUS, None, f"RequestException: {exc}"


def extract_text(html: str) -> str:
    text = trafilatura.extract(html, include_comments=False, include_tables=True)
    return text or ""


def _is_retryable(status: int) -> bool:
    return status == NO_STATUS or status >= 500


def fetch_with_retry(
    url: str,
    timeout: int,
    user_agent: str,
    max_retries: int,
    backoff_seconds: float,
) -> Tuple[int, Optional[str], Optional[str], int]:
    """Retry on connection errors and 5xx responses. Never retry 4xx.

    Returns (http_status, html, error_message, attempts_made).
    """
    attempts = 0
    last_status, last_html, last_error = NO_STATUS, None, None

    for attempt in range(max_retries + 1):
        attempts = attempt + 1
        status, html, error = fetch(url, timeout, user_agent)
        last_status, last_html, last_error = status, html, error

        if html is not None:
            return status, html, None, attempts

        if not _is_retryable(status):
            logger.debug("Non-retryable status %s for %s — skipping retries", status, url)
            break

        if attempt < max_retries:
            logger.warning(
                "Attempt %d/%d failed for %s (%s) — retrying in %.1fs",
                attempt + 1,
                max_retries + 1,
                url,
                error,
                backoff_seconds,
            )
            time.sleep(backoff_seconds)

    return last_status, last_html, last_error, attempts


def resolve_url(
    urls: list[str],
    timeout: int,
    user_agent: str,
    max_retries: int,
    backoff_seconds: float,
    min_text_chars: int,
) -> Tuple[Optional[str], Optional[str], list[dict]]:
    """Try URLs in order; return first with a 200 and >500 chars of text.

    Returns (resolved_url, html, attempt_log_entries).
    attempt_log_entries are partial dicts — callers fill in company_id etc.
    """
    attempt_log: list[dict] = []

    for url in urls:
        status, html, error, attempts = fetch_with_retry(
            url, timeout, user_agent, max_retries, backoff_seconds
        )
        text = extract_text(html) if html else ""
        is_final_attempt = True

        entry: dict = {
            "url_attempted": url,
            "http_status_code": status if status != NO_STATUS else None,
            "text_length_extracted": len(text),
            "error_type": type(error).__name__ if error else None,
            "error_message": error,
        }

        if html and len(text) > min_text_chars:
            entry["outcome"] = "success"
            attempt_log.append(entry)
            return url, html, attempt_log

        entry["outcome"] = "failed_final"
        attempt_log.append(entry)
        logger.debug(
            "URL %s failed (status=%s, text_len=%d) — moving to next",
            url,
            status,
            len(text),
        )

    return None, None, attempt_log
