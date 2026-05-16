from __future__ import annotations

import logging
import sys
import threading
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
from .scraping.rate_limit import HostRateLimiter
from .scraping.robots import RobotsCache

logger = logging.getLogger(__name__)

# One JsRenderer per worker thread, initialised by _worker_init.
_thread_local = threading.local()


def setup_logging(cfg: Config) -> None:
    level = getattr(logging, cfg.logging.level, logging.INFO)
    fmt = "%(asctime)s %(levelname)-8s %(name)s: %(message)s"
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if cfg.logging.log_file:
        cfg.logging.log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(cfg.logging.log_file))
    logging.basicConfig(level=level, format=fmt, handlers=handlers)


def check_playwright(use_js: str) -> None:
    try:
        from playwright.sync_api import sync_playwright  # noqa: F401
    except ImportError:
        raise RuntimeError(
            f"use_js is set to '{use_js}' but playwright is not installed. "
            "Either install playwright (`pip install playwright && playwright install chromium`) "
            "or set use_js=false in the config."
        )


def _worker_init(use_js: str, timeout_ms: int, wait_until: str) -> None:
    """Called once per thread in the pool to set up a per-thread JsRenderer."""
    if use_js in ("true", "optional"):
        from .scraping.js_scraper import JsRenderer  # noqa: PLC0415
        renderer = JsRenderer(timeout_ms=timeout_ms, wait_until=wait_until)
        renderer.__enter__()
        _thread_local.renderer = renderer
    else:
        _thread_local.renderer = None


def _process_one(
    row: CompanyRow,
    cfg: Config,
    limiter: HostRateLimiter,
    robots: RobotsCache,
    main_writer: MainOutputWriter,
    log_writer: LogWriter,
    js_fallback_writer: Optional[JsFallbackQueueWriter],
    raw_html_writer: Optional[RawHtmlWriter],
) -> None:
    renderer = getattr(_thread_local, "renderer", None)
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


def process_batch(
    rows: list[CompanyRow],
    cfg: Config,
    limiter: HostRateLimiter,
    robots: RobotsCache,
    main_writer: MainOutputWriter,
    log_writer: LogWriter,
    js_fallback_writer: Optional[JsFallbackQueueWriter],
    raw_html_writer: Optional[RawHtmlWriter],
    js_renderer: Optional[object] = None,
) -> None:
    for row in rows:
        _thread_local.renderer = js_renderer
        _process_one(row, cfg, limiter, robots, main_writer, log_writer,
                     js_fallback_writer, raw_html_writer)


def run(cfg: Config) -> None:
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

    if cfg.parallelism.enabled:
        with ThreadPoolExecutor(
            max_workers=cfg.parallelism.max_workers,
            initializer=_worker_init,
            initargs=(
                cfg.scraping.use_js,
                cfg.js_rendering.playwright_timeout_seconds * 1000,
                cfg.js_rendering.playwright_wait_until,
            ),
        ) as executor:
            futures = [
                executor.submit(_process_one, row, cfg, limiter, robots,
                                main_writer, log_writer, js_fallback_writer, raw_html_writer)
                for row in all_rows
            ]
            done = 0
            for future in as_completed(futures):
                exc = future.exception()
                if exc:
                    logger.error("Worker error: %s", exc)
                done += 1
                if done % 100 == 0 or done == total:
                    elapsed = time.monotonic() - start
                    rate = done / elapsed if elapsed > 0 else 0
                    eta = (total - done) / rate if rate > 0 else float("inf")
                    logger.info(
                        "Progress: %d/%d (%.1f/min) — ETA %.0fs",
                        done, total, rate * 60, eta,
                    )
    else:
        if cfg.scraping.use_js in ("true", "optional"):
            from .scraping.js_scraper import JsRenderer  # noqa: PLC0415
            with JsRenderer(
                timeout_ms=cfg.js_rendering.playwright_timeout_seconds * 1000,
                wait_until=cfg.js_rendering.playwright_wait_until,
            ) as renderer:
                process_batch(all_rows, cfg, limiter, robots, main_writer, log_writer,
                              js_fallback_writer, raw_html_writer, renderer)
        else:
            process_batch(all_rows, cfg, limiter, robots, main_writer, log_writer,
                          js_fallback_writer, raw_html_writer)

    elapsed = time.monotonic() - start
    rate = total / elapsed if elapsed > 0 else 0
    logger.info("Done. %d companies in %.1fs (%.1f/min)", total, elapsed, rate * 60)
    main_writer.close()
