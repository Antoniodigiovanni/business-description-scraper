from __future__ import annotations

import contextlib
import logging
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional

from .config import Config
from .io.io_utils import (
    CompanyRow,
    JsFallbackQueueWriter,
    LogWriter,
    MainOutputWriter,
    RawHtmlWriter,
    already_processed_ids,
    read_input,
)
from .pipeline import process_company
from .pipeline.utils import make_failed_main_row, make_log_row, now_iso
from .scraping.rate_limit import HostRateLimiter
from .scraping.robots import RobotsCache

logger = logging.getLogger(__name__)


def setup_logging(cfg: Config) -> None:
    """Configure root logger with level and handlers from config."""
    level = getattr(logging, cfg.logging.level, logging.INFO)
    fmt = "%(asctime)s %(levelname)-8s %(name)s: %(message)s"
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if cfg.logging.log_file:
        cfg.logging.log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(cfg.logging.log_file))
    logging.basicConfig(level=level, format=fmt, handlers=handlers)


def check_playwright(use_js: str) -> None:
    """Raise RuntimeError if playwright is not installed but JS rendering is requested."""
    try:
        from playwright.sync_api import sync_playwright  # noqa: F401
    except ImportError:
        raise RuntimeError(
            f"use_js is set to '{use_js}' but playwright is not installed. "
            "Either install playwright (`pip install playwright && playwright install chromium`) "
            "or set use_js=false in the config."
        )


@contextlib.contextmanager
def _maybe_renderer(cfg: Config):
    """Yield a JsRenderLimiter if JS is enabled, else yield None."""
    if cfg.scraping.use_js in ("true", "optional"):
        import threading  # noqa: PLC0415
        from .scraping.js_scraper import JsRenderer, JsRenderLimiter  # noqa: PLC0415
        with JsRenderer(
            timeout_ms=cfg.js_rendering.playwright_timeout_seconds * 1000,
            wait_until=cfg.js_rendering.playwright_wait_until,
        ) as renderer:
            yield JsRenderLimiter(renderer, threading.Semaphore(cfg.parallelism.max_js_workers))
    else:
        yield None


def _process_one(
    row: CompanyRow,
    cfg: Config,
    limiter: HostRateLimiter,
    robots: RobotsCache,
    main_writer: MainOutputWriter,
    log_writer: LogWriter,
    js_fallback_writer: Optional[JsFallbackQueueWriter],
    raw_html_writer: Optional[RawHtmlWriter],
    renderer: Optional[object],
) -> None:
    """Process a single company and write all output rows; log and swallow unexpected errors."""
    logger.info("Starting %s", row.company_id)
    try:
        main_row, log_rows, js_fallback, raw_html_rows = process_company(
            row, cfg, limiter, robots, js_renderer=renderer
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
        ts = now_iso()
        main_writer.write(make_failed_main_row(row.company_id, ts, "all_urls_failed"))
        log_writer.write(make_log_row(
            row.company_id,
            row.urls[0] if row.urls else "",
            1,
            ts,
            http_status=None,
            mode="none",
            text_len=0,
            error_type=type(exc).__name__,
            error_msg=str(exc),
            outcome="failed_final",
        ))


def run(cfg: Config) -> None:
    """Main entry point: read input, dispatch scraping, write all outputs."""
    setup_logging(cfg)

    if cfg.scraping.use_js in ("true", "optional"):
        check_playwright(cfg.scraping.use_js)

    cfg.output.main_path.parent.mkdir(parents=True, exist_ok=True)
    processed_ids = already_processed_ids(cfg.output.main_path, cfg.output.main_format)
    logger.info("Resuming: %d companies already processed", len(processed_ids))

    all_rows = [r for r in read_input(cfg.input.path, cfg.input.format) if r.company_id not in processed_ids]
    total = len(all_rows)
    logger.info("%d companies to process", total)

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

    start = time.monotonic()

    try:
        with _maybe_renderer(cfg) as renderer:
            if cfg.parallelism.enabled:
                with ThreadPoolExecutor(max_workers=cfg.parallelism.max_workers) as executor:
                    futures = [
                        executor.submit(
                            _process_one, row, cfg, limiter, robots,
                            main_writer, log_writer, js_fallback_writer, raw_html_writer,
                            renderer,
                        )
                        for row in all_rows
                    ]
                    done = 0
                    for future in as_completed(futures):
                        exc = future.exception()
                        if exc:
                            logger.error("Worker error: %s", exc)
                        done += 1
                        log_interval = 10 if total <= 100 else 50
                        if done % log_interval == 0 or done == total:
                            elapsed = time.monotonic() - start
                            rate = done / elapsed if elapsed > 0 else 0
                            eta = (total - done) / rate if rate > 0 else float("inf")
                            logger.info(
                                "Progress: %d/%d (%.1f/min) — ETA %.0fs",
                                done, total, rate * 60, eta,
                            )
            else:
                for row in all_rows:
                    _process_one(row, cfg, limiter, robots, main_writer, log_writer,
                                 js_fallback_writer, raw_html_writer, renderer)

        elapsed = time.monotonic() - start
        rate = total / elapsed if elapsed > 0 else 0
        logger.info("Done. %d companies in %.1fs (%.1f/min)", total, elapsed, rate * 60)
    finally:
        main_writer.close()
