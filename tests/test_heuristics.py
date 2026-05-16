from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from src.extraction.heuristics import needs_js_rendering

MIN_THRESHOLD = 500
LONG_TEXT = "word " * 200  # > 500 chars


def _cfg(
    ratio_threshold: float = 0.1,
    spa_patterns: list[str] | None = None,
    anti_bot: list[str] | None = None,
) -> MagicMock:
    cfg = MagicMock()
    cfg.body_to_script_ratio_threshold = ratio_threshold
    cfg.spa_signature_patterns = spa_patterns or [
        'id="root"', 'id="app"', "__NEXT_DATA__", "data-reactroot",
    ]
    cfg.anti_bot_keywords = anti_bot or [
        "Checking your browser", "DDoS protection",
        "Please enable JavaScript", "cf-browser-verification",
    ]
    return cfg


# ---------------------------------------------------------------------------
# Not flagged cases
# ---------------------------------------------------------------------------

def test_plain_article_not_flagged() -> None:
    html = f"<html><body><p>{LONG_TEXT}</p></body></html>"
    flagged, reason = needs_js_rendering(html, LONG_TEXT, MIN_THRESHOLD, _cfg())
    assert flagged is False
    assert reason == ""


def test_long_page_not_flagged_despite_spa_pattern() -> None:
    # Text is long → not flagged even with SPA marker
    html = f'<html><body id="root"><p>{LONG_TEXT}</p></body></html>'
    flagged, _ = needs_js_rendering(html, LONG_TEXT, MIN_THRESHOLD, _cfg())
    assert flagged is False


# ---------------------------------------------------------------------------
# Flagged: SPA signature
# ---------------------------------------------------------------------------

def test_react_spa_shell_flagged() -> None:
    # ratio check may fire before SPA pattern; just assert the page is flagged
    html = '<html><body><div id="root"></div><script>/* bundle */</script></body></html>'
    text = "Loading"
    flagged, reason = needs_js_rendering(html, text, MIN_THRESHOLD, _cfg())
    assert flagged is True
    assert reason != ""


def test_next_data_flagged() -> None:
    # SPA pattern present; page is thin → must be flagged
    html = "<html><body><script>window.__NEXT_DATA__={}</script></body></html>"
    text = "short"
    flagged, reason = needs_js_rendering(html, text, MIN_THRESHOLD, _cfg())
    assert flagged is True
    assert reason != ""


def test_spa_pattern_reason_when_ratio_ok() -> None:
    # Use a high ratio threshold so ratio check doesn't fire first
    html = '<html><body><p>hi</p><div id="root"></div></body></html>'
    text = "hi"
    # ratio_threshold=0 means ratio must be < 0 — impossible, so ratio never fires
    cfg = _cfg(ratio_threshold=0.0)
    flagged, reason = needs_js_rendering(html, text, MIN_THRESHOLD, cfg)
    assert flagged is True
    assert 'id="root"' in reason


# ---------------------------------------------------------------------------
# Flagged: anti-bot
# ---------------------------------------------------------------------------

def test_cloudflare_interstitial_flagged() -> None:
    html = "<html><body>Checking your browser before accessing</body></html>"
    text = "Checking your browser before accessing"
    flagged, reason = needs_js_rendering(html, text, MIN_THRESHOLD, _cfg())
    assert flagged is True
    assert "anti-bot" in reason


def test_please_enable_js_in_text_flagged() -> None:
    html = "<html><body>Please enable JavaScript to use this site.</body></html>"
    text = "Please enable JavaScript to use this site."
    flagged, reason = needs_js_rendering(html, text, MIN_THRESHOLD, _cfg())
    assert flagged is True


# ---------------------------------------------------------------------------
# Flagged: body/script ratio
# ---------------------------------------------------------------------------

def test_high_script_ratio_flagged() -> None:
    big_script = "var x=" + "a" * 5000 + ";"
    html = f"<html><body><p>hi</p><script>{big_script}</script></body></html>"
    text = "hi"
    flagged, reason = needs_js_rendering(html, text, MIN_THRESHOLD, _cfg(ratio_threshold=0.1))
    assert flagged is True
    assert "ratio" in reason


# ---------------------------------------------------------------------------
# Flagged: loading state
# ---------------------------------------------------------------------------

def test_loading_dots_flagged() -> None:
    html = "<html><body><div>Loading...</div></body></html>"
    text = "Loading..."
    flagged, reason = needs_js_rendering(html, text, MIN_THRESHOLD, _cfg())
    assert flagged is True
    assert "loading" in reason.lower()


# ---------------------------------------------------------------------------
# Not flagged: text above threshold despite JS signals
# Already covered by test_long_page_not_flagged_despite_spa_pattern
# ---------------------------------------------------------------------------

def test_threshold_boundary_not_flagged() -> None:
    text = "w " * 251  # just over 500 chars
    html = f'<html><body id="root"><p>{text}</p></body></html>'
    flagged, _ = needs_js_rendering(html, text, MIN_THRESHOLD, _cfg())
    assert flagged is False
