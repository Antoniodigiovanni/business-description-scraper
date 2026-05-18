from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator


class InputConfig(BaseModel):
    """Source file location and format."""

    path: Path
    format: Literal["csv", "parquet"]


class OutputConfig(BaseModel):
    """Paths for all output files produced by the scraper."""

    main_path: Path
    main_format: Literal["csv", "parquet"]
    log_path: Path
    js_fallback_queue_path: Path
    raw_html_path: Optional[Path] = None  # if set, writes a JSONL of raw HTML per page


class ScrapingConfig(BaseModel):
    """HTTP fetch behaviour, retry policy, and text-quality thresholds."""

    use_js: Literal["false", "true", "optional"]
    respect_robots_txt: bool
    user_agent: str
    request_timeout_seconds: int
    per_host_rate_limit_seconds: float
    max_retries: int
    retry_backoff_seconds: float
    max_pages_per_company: int
    min_text_threshold_chars: int

    @field_validator("use_js", mode="before")
    @classmethod
    def validate_use_js(cls, v: object) -> str:
        normalized = str(v).lower()
        allowed = ("false", "true", "optional")
        if normalized not in allowed:
            raise ValueError(
                f"use_js must be one of {allowed!r}, got {v!r}"
            )
        return normalized


class PageDiscoveryConfig(BaseModel):
    """Controls which additional pages are scraped beyond the homepage."""

    scrape_homepage: bool
    follow_nav_links: bool
    nav_link_keywords: list[str]
    use_sitemap_search: bool
    sitemap_only_if_nav_failed: bool
    sitemap_max_sitemaps: int = 25


class NeedsJsHeuristicConfig(BaseModel):
    """Thresholds and patterns used to decide whether a page needs JS rendering."""

    body_to_script_ratio_threshold: float
    spa_signature_patterns: list[str]
    anti_bot_keywords: list[str]


class JsRenderingConfig(BaseModel):
    """Playwright browser settings and the JS-detection heuristic config."""

    needs_js_heuristic: NeedsJsHeuristicConfig
    playwright_timeout_seconds: int
    playwright_wait_until: Literal["commit", "domcontentloaded", "load", "networkidle"] = "load"

    @field_validator("playwright_wait_until", mode="before")
    @classmethod
    def validate_wait_until(cls, v: object) -> str:
        normalized = str(v).lower()
        allowed = ("commit", "domcontentloaded", "load", "networkidle")
        if normalized not in allowed:
            raise ValueError(
                f"playwright_wait_until must be one of {allowed!r}, got {v!r}"
            )
        return normalized


class ParallelismConfig(BaseModel):
    """Thread-pool settings for parallel company processing."""

    enabled: bool
    max_workers: int
    max_js_workers: int = Field(default=2, ge=1)


class LoggingConfig(BaseModel):
    """Python logging level and optional log file path."""

    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_file: Optional[Path] = None

    @field_validator("level", mode="before")
    @classmethod
    def upper_level(cls, v: object) -> str:
        return str(v).upper()


class Config(BaseModel):
    """Root configuration object validated from config.yaml."""

    input: InputConfig
    output: OutputConfig
    scraping: ScrapingConfig
    page_discovery: PageDiscoveryConfig
    js_rendering: JsRenderingConfig
    parallelism: ParallelismConfig
    logging: LoggingConfig = LoggingConfig()

    @model_validator(mode="after")
    def check_js_rendering_needed(self) -> Config:
        if self.scraping.use_js == "false":
            return self
        return self


def load_config(path: Path) -> Config:
    """Read and validate config.yaml, returning a fully-typed Config object."""
    with path.open() as fh:
        raw = yaml.safe_load(fh)
    return Config.model_validate(raw)
