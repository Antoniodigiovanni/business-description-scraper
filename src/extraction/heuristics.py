from __future__ import annotations

import re
from typing import TYPE_CHECKING, Tuple

from bs4 import BeautifulSoup

if TYPE_CHECKING:
    from ..config import NeedsJsHeuristicConfig

LOADING_STATE_PATTERNS = re.compile(
    r"loading\.\.\.|spinner|skeleton-loader|please wait",
    re.IGNORECASE,
)


def _body_to_script_ratio(html: str) -> float:
    """Return ratio of body text chars to inline script chars; inf when no scripts are present."""
    soup = BeautifulSoup(html, "lxml")
    script_chars = sum(len(s.get_text()) for s in soup.find_all("script"))
    body_tag = soup.find("body")
    body_chars = len(body_tag.get_text()) if body_tag else len(soup.get_text())
    if script_chars == 0:
        return float("inf")
    return body_chars / script_chars


def needs_js_rendering(
    html: str,
    text: str,
    min_text_threshold: int,
    heuristic_cfg: NeedsJsHeuristicConfig,
) -> Tuple[bool, str]:
    """Return (needs_js, reason_str).

    Flags True only when text is thin AND at least one structural JS signal is present.
    """
    if len(text) >= min_text_threshold:
        return False, ""

    ratio = _body_to_script_ratio(html)
    if ratio < heuristic_cfg.body_to_script_ratio_threshold:
        return True, f"body/script ratio {ratio:.3f} < {heuristic_cfg.body_to_script_ratio_threshold}"

    for pattern in heuristic_cfg.spa_signature_patterns:
        if pattern in html:
            return True, f"SPA signature detected: {pattern!r}"

    for keyword in heuristic_cfg.anti_bot_keywords:
        if keyword in html or keyword in text:
            return True, f"anti-bot keyword detected: {keyword!r}"

    if LOADING_STATE_PATTERNS.search(text):
        return True, "loading-state pattern in extracted text"

    return False, ""
