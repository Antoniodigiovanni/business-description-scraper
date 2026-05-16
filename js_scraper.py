from __future__ import annotations

from typing import Optional, Tuple

from scraper import extract_text

# Playwright is imported at module load only when use_js != "false".
# This module must NOT be imported unless needed — main.py guards the import.
try:
    from playwright.sync_api import sync_playwright
except ImportError:
    raise RuntimeError(
        "js_scraper was imported but playwright is not installed. "
        "Either install playwright (`pip install playwright && playwright install chromium`) "
        "or set use_js=false in the config."
    )


class JsRenderer:
    """Context manager that renders pages with a headless Chromium browser."""

    def __init__(self, timeout_ms: int, wait_until: str) -> None:
        self._timeout_ms = timeout_ms
        self._wait_until = wait_until
        self._playwright_cm = None   # PlaywrightContextManager — owns __exit__
        self._playwright = None      # SyncPlaywright — owns .chromium
        self._browser = None

    def __enter__(self) -> JsRenderer:
        self._playwright_cm = sync_playwright()
        self._playwright = self._playwright_cm.__enter__()
        self._browser = self._playwright.chromium.launch(headless=True)
        return self

    def __exit__(self, *args: object) -> None:
        if self._browser:
            self._browser.close()
            self._browser = None
        if self._playwright_cm:
            self._playwright_cm.__exit__(*args)
            self._playwright_cm = None

    def render(self, url: str) -> Tuple[Optional[int], Optional[str], Optional[str]]:
        """Return (http_status, html, error_message).

        http_status may be None if navigation fails before a response is received.
        """
        assert self._browser is not None, "JsRenderer used outside context manager"
        page = self._browser.new_page()
        try:
            response = page.goto(
                url,
                timeout=self._timeout_ms,
                wait_until=self._wait_until,
            )
            status = response.status if response else None
            html = page.content()
            return status, html, None
        except Exception as exc:
            return None, None, str(exc)
        finally:
            page.close()

    def render_and_extract(self, url: str) -> Tuple[Optional[int], str, Optional[str]]:
        """Render URL and return (http_status, extracted_text, error_message)."""
        status, html, error = self.render(url)
        text = extract_text(html) if html else ""
        return status, text, error

    def render_and_extract_with_html(
        self, url: str
    ) -> Tuple[Optional[int], str, Optional[str], Optional[str]]:
        """Render URL and return (http_status, extracted_text, error_message, raw_html)."""
        status, html, error = self.render(url)
        text = extract_text(html) if html else ""
        return status, text, error, html
