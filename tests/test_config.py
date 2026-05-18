from __future__ import annotations

import textwrap
from pathlib import Path

import pytest
import yaml

from src.config import Config, load_config


def _write_config(tmp_path: Path, overrides: dict) -> Path:
    base: dict = {
        "input": {"path": "data/in.csv", "format": "csv"},
        "output": {
            "main_path": "output/results.parquet",
            "main_format": "parquet",
            "log_path": "output/log.csv",
            "js_fallback_queue_path": "output/js_fallback.csv",
        },
        "scraping": {
            "use_js": "false",
            "respect_robots_txt": True,
            "user_agent": "TestBot/1.0",
            "request_timeout_seconds": 10,
            "per_host_rate_limit_seconds": 1.0,
            "max_retries": 2,
            "retry_backoff_seconds": 2.0,
            "max_pages_per_company": 15,
            "min_text_threshold_chars": 500,
        },
        "page_discovery": {
            "scrape_homepage": True,
            "follow_nav_links": True,
            "nav_link_keywords": ["about", "company"],
            "use_sitemap_search": True,
            "sitemap_only_if_nav_failed": True,
        },
        "js_rendering": {
            "needs_js_heuristic": {
                "body_to_script_ratio_threshold": 0.1,
                "spa_signature_patterns": ['id="root"'],
                "anti_bot_keywords": ["Please enable JavaScript"],
            },
            "playwright_timeout_seconds": 30,
            "playwright_wait_until": "networkidle",
        },
        "parallelism": {"enabled": True, "max_workers": 4, "max_js_workers": 2},
    }
    base.update(overrides)
    p = tmp_path / "config.yaml"
    p.write_text(yaml.dump(base))
    return p


def test_valid_config_loads(tmp_path: Path) -> None:
    cfg_path = _write_config(tmp_path, {})
    cfg = load_config(cfg_path)
    assert cfg.scraping.use_js == "false"
    assert cfg.parallelism.max_workers == 4


@pytest.mark.parametrize("bad_value", ["js", "yes", "1", "", "maybe"])
def test_invalid_use_js_raises(tmp_path: Path, bad_value: str) -> None:
    cfg_path = _write_config(tmp_path, {})
    raw = yaml.safe_load(cfg_path.read_text())
    raw["scraping"]["use_js"] = bad_value
    cfg_path.write_text(yaml.dump(raw))
    with pytest.raises(Exception, match="use_js must be one of"):
        load_config(cfg_path)


@pytest.mark.parametrize("valid_value", ["false", "true", "optional"])
def test_valid_use_js_values(tmp_path: Path, valid_value: str) -> None:
    cfg_path = _write_config(tmp_path, {})
    raw = yaml.safe_load(cfg_path.read_text())
    raw["scraping"]["use_js"] = valid_value
    cfg_path.write_text(yaml.dump(raw))
    cfg = load_config(cfg_path)
    assert cfg.scraping.use_js == valid_value


def test_missing_required_field_raises(tmp_path: Path) -> None:
    cfg_path = _write_config(tmp_path, {})
    raw = yaml.safe_load(cfg_path.read_text())
    del raw["scraping"]["max_retries"]
    cfg_path.write_text(yaml.dump(raw))
    with pytest.raises(Exception):
        load_config(cfg_path)


def test_bad_format_value_raises(tmp_path: Path) -> None:
    cfg_path = _write_config(tmp_path, {})
    raw = yaml.safe_load(cfg_path.read_text())
    raw["input"]["format"] = "json"
    cfg_path.write_text(yaml.dump(raw))
    with pytest.raises(Exception):
        load_config(cfg_path)


def test_bad_main_format_value_raises(tmp_path: Path) -> None:
    cfg_path = _write_config(tmp_path, {})
    raw = yaml.safe_load(cfg_path.read_text())
    raw["output"]["main_format"] = "feather"
    cfg_path.write_text(yaml.dump(raw))
    with pytest.raises(Exception):
        load_config(cfg_path)


def test_paths_are_pathlib(tmp_path: Path) -> None:
    cfg_path = _write_config(tmp_path, {})
    cfg = load_config(cfg_path)
    assert isinstance(cfg.input.path, Path)
    assert isinstance(cfg.output.main_path, Path)
    assert isinstance(cfg.output.log_path, Path)


def test_use_js_case_insensitive(tmp_path: Path) -> None:
    cfg_path = _write_config(tmp_path, {})
    raw = yaml.safe_load(cfg_path.read_text())
    raw["scraping"]["use_js"] = "FALSE"
    cfg_path.write_text(yaml.dump(raw))
    cfg = load_config(cfg_path)
    assert cfg.scraping.use_js == "false"


@pytest.mark.parametrize("valid_value", ["commit", "domcontentloaded", "load", "networkidle"])
def test_valid_playwright_wait_until_values(tmp_path: Path, valid_value: str) -> None:
    cfg_path = _write_config(tmp_path, {})
    raw = yaml.safe_load(cfg_path.read_text())
    raw["js_rendering"]["playwright_wait_until"] = valid_value
    cfg_path.write_text(yaml.dump(raw))
    cfg = load_config(cfg_path)
    assert cfg.js_rendering.playwright_wait_until == valid_value


def test_playwright_wait_until_case_insensitive(tmp_path: Path) -> None:
    cfg_path = _write_config(tmp_path, {})
    raw = yaml.safe_load(cfg_path.read_text())
    raw["js_rendering"]["playwright_wait_until"] = "LOAD"
    cfg_path.write_text(yaml.dump(raw))
    cfg = load_config(cfg_path)
    assert cfg.js_rendering.playwright_wait_until == "load"


def test_invalid_playwright_wait_until_raises(tmp_path: Path) -> None:
    cfg_path = _write_config(tmp_path, {})
    raw = yaml.safe_load(cfg_path.read_text())
    raw["js_rendering"]["playwright_wait_until"] = "idle-ish"
    cfg_path.write_text(yaml.dump(raw))
    with pytest.raises(Exception, match="playwright_wait_until must be one of"):
        load_config(cfg_path)


def test_max_js_workers_default(tmp_path: Path) -> None:
    cfg_path = _write_config(tmp_path, {})
    raw = yaml.safe_load(cfg_path.read_text())
    del raw["parallelism"]["max_js_workers"]
    cfg_path.write_text(yaml.dump(raw))
    cfg = load_config(cfg_path)
    assert cfg.parallelism.max_js_workers == 2


def test_max_js_workers_accepts_positive(tmp_path: Path) -> None:
    cfg_path = _write_config(tmp_path, {})
    raw = yaml.safe_load(cfg_path.read_text())
    raw["parallelism"]["max_js_workers"] = 5
    cfg_path.write_text(yaml.dump(raw))
    cfg = load_config(cfg_path)
    assert cfg.parallelism.max_js_workers == 5


@pytest.mark.parametrize("bad_value", [0, -1])
def test_max_js_workers_rejects_non_positive(tmp_path: Path, bad_value: int) -> None:
    cfg_path = _write_config(tmp_path, {})
    raw = yaml.safe_load(cfg_path.read_text())
    raw["parallelism"]["max_js_workers"] = bad_value
    cfg_path.write_text(yaml.dump(raw))
    with pytest.raises(Exception):
        load_config(cfg_path)
