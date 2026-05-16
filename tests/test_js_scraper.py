from __future__ import annotations

import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from src.scraping.js_scraper import JsRenderer


# ---------------------------------------------------------------------------
# Local HTTP server fixture
# ---------------------------------------------------------------------------

STATIC_HTML = b"""
<html>
<body>
  <h1>Test Company</h1>
  <p>We make widgets for industrial use. Our products are used in over 50 countries.</p>
  <p>Founded in 1990, we have grown to employ over 500 people worldwide.</p>
</body>
</html>
"""

SPA_HTML = b"""
<html>
<head><script>window.__NEXT_DATA__ = {}</script></head>
<body>
  <div id="root">
    <h1>SPA Company</h1>
    <p>This content is rendered by JavaScript on the client side.</p>
    <p>We provide cloud-based solutions for enterprise customers across the globe.</p>
  </div>
</body>
</html>
"""


def _make_handler(content: bytes, content_type: str = "text/html") -> type:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.end_headers()
            self.wfile.write(content)

        def log_message(self, *args: object) -> None:
            pass  # suppress server logs in test output

    return Handler


def _start_server(handler: type) -> tuple[HTTPServer, str]:
    server = HTTPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}"


# ---------------------------------------------------------------------------
# JsRenderer tests
# ---------------------------------------------------------------------------

def test_renderer_fetches_static_page() -> None:
    server, url = _start_server(_make_handler(STATIC_HTML))
    try:
        with JsRenderer(timeout_ms=10000, wait_until="load") as renderer:
            status, html, error = renderer.render(url)
        assert status == 200
        assert html is not None
        assert "Test Company" in html
        assert error is None
    finally:
        server.shutdown()


def test_renderer_extracts_text_from_static_page() -> None:
    server, url = _start_server(_make_handler(STATIC_HTML))
    try:
        with JsRenderer(timeout_ms=10000, wait_until="load") as renderer:
            status, text, error = renderer.render_and_extract(url)
        assert status == 200
        assert "widgets" in text.lower()
        assert error is None
    finally:
        server.shutdown()


def test_renderer_extracts_text_from_spa_page() -> None:
    server, url = _start_server(_make_handler(SPA_HTML))
    try:
        with JsRenderer(timeout_ms=10000, wait_until="load") as renderer:
            status, text, error = renderer.render_and_extract(url)
        assert status == 200
        assert "SPA Company" in text or "cloud" in text.lower()
        assert error is None
    finally:
        server.shutdown()


def test_renderer_returns_error_on_bad_url() -> None:
    with JsRenderer(timeout_ms=3000, wait_until="load") as renderer:
        status, html, error = renderer.render("http://127.0.0.1:1")
    assert html is None
    assert error is not None


def test_renderer_context_manager_cleans_up() -> None:
    server, url = _start_server(_make_handler(STATIC_HTML))
    try:
        renderer = JsRenderer(timeout_ms=10000, wait_until="load")
        with renderer:
            renderer.render(url)  # trigger lazy browser creation
            assert len(renderer._all_browsers) == 1
        assert len(renderer._all_browsers) == 0
    finally:
        server.shutdown()


def test_renderer_multiple_pages_same_context() -> None:
    server1, url1 = _start_server(_make_handler(STATIC_HTML))
    server2, url2 = _start_server(_make_handler(SPA_HTML))
    try:
        with JsRenderer(timeout_ms=10000, wait_until="load") as renderer:
            _, text1, _ = renderer.render_and_extract(url1)
            _, text2, _ = renderer.render_and_extract(url2)
        assert "widgets" in text1.lower()
        assert "SPA" in text2 or "cloud" in text2.lower()
    finally:
        server1.shutdown()
        server2.shutdown()
