from __future__ import annotations

import threading
from typing import Optional, Tuple

from .scraper import extract_text

# Playwright is imported at module load only when use_js != "false".
# This module must NOT be imported unless needed — runner.py guards the import.
try:
    from playwright.sync_api import sync_playwright
except ImportError:
    raise RuntimeError(
        "js_scraper was imported but playwright is not installed. "
        "Either install playwright (`pip install playwright && playwright install chromium`) "
        "or set use_js=false in the config."
    )


class JsRenderer:
    """Context manager providing one Chromium browser per worker thread.

    A single JsRenderer instance is shared across threads. Each thread lazily
    starts its own browser on first use and keeps it alive for the lifetime of
    the run. __exit__ closes every browser that was created.
    """

    def __init__(self, timeout_ms: int, wait_until: str) -> None:
        self._timeout_ms = timeout_ms
        self._wait_until = wait_until
        self._local = threading.local()
        self._lock = threading.Lock()
        self._all_browsers: list[tuple] = []  # (pw_cm, browser) per thread

    def __enter__(self) -> JsRenderer:
        return self

    def __exit__(self, *args: object) -> None:
        with self._lock:
            browsers = list(self._all_browsers)
            self._all_browsers.clear()
        for pw_cm, browser in browsers:
            try:
                browser.close()
            except Exception:
                pass
            try:
                pw_cm.__exit__(None, None, None)
            except Exception:
                pass

    def _browser(self) -> object:
        """Return the calling thread's Chromium browser, launching it on first use."""
        if not getattr(self._local, "browser", None):
            pw_cm = sync_playwright()
            pw = pw_cm.__enter__()
            browser = pw.chromium.launch(headless=True)
            self._local.pw_cm = pw_cm
            self._local.browser = browser
            with self._lock:
                self._all_browsers.append((pw_cm, browser))
        return self._local.browser

    def render(self, url: str) -> Tuple[Optional[int], Optional[str], Optional[str]]:
        """Return (http_status, html, error_message)."""
        page = None
        try:
            page = self._browser().new_page()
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
            if page is not None:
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


class JsRenderLimiter:
    """Wraps a JsRenderer and caps concurrent render calls with a shared semaphore.

    Lets static company parallelism run wide while keeping Playwright browser
    count bounded across all worker threads.
    """

    def __init__(self, renderer: JsRenderer, semaphore: threading.Semaphore) -> None:
        self._renderer = renderer
        self._sem = semaphore

    def render(self, url: str) -> Tuple[Optional[int], Optional[str], Optional[str]]:
        """Acquire semaphore then delegate to the underlying renderer."""
        with self._sem:
            return self._renderer.render(url)

    def render_and_extract(self, url: str) -> Tuple[Optional[int], str, Optional[str]]:
        """Acquire semaphore then delegate to the underlying renderer."""
        with self._sem:
            return self._renderer.render_and_extract(url)

    def render_and_extract_with_html(
        self, url: str
    ) -> Tuple[Optional[int], str, Optional[str], Optional[str]]:
        """Acquire semaphore then delegate to the underlying renderer."""
        with self._sem:
            return self._renderer.render_and_extract_with_html(url)
