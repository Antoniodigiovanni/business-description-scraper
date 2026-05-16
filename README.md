# Business Description Scraper

Extraction phase of a company peer-modeling data pipeline. Reads a CSV/Parquet file of company URLs, scrapes each site (homepage + discovered internal pages), and writes structured text output for downstream LLM processing.

No LLM calls, no synthesis — pure extraction only.

---

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For Playwright JS rendering:

```bash
pip install -r requirements-js.txt
playwright install chromium
```

---

## Run

```bash
python main.py --config config.yaml
```

The scraper is **resumable**: if the output file already exists, it reads the processed `company_id`s and skips them. Safe to kill and restart after any crash.

---

## Config (`config.yaml`)

All operational parameters live here. Key sections:

| Section | Purpose |
|---|---|
| `input` | Path and format (`csv` or `parquet`) of the input file |
| `output` | Paths for main results, per-attempt log, JS fallback queue |
| `scraping` | Timeouts, retries, rate limits, page limits, text threshold |
| `page_discovery` | Nav-link extraction keywords, sitemap settings |
| `js_rendering` | Playwright settings and `needs_js` heuristic thresholds |
| `parallelism` | Thread count and batch size |
| `logging` | Log level and optional log file |

See the bundled `config.yaml` for annotated defaults.

---

## `use_js` modes

Set `scraping.use_js` to one of three values:

### `use_js: false` (default)
Pure static extraction via `requests` + `trafilatura`. Playwright is **never imported**. Companies whose extracted text is below `min_text_threshold_chars` are written to `js_fallback_queue_path` for later reprocessing.

### `use_js: true`
Pure JS rendering. Every company is rendered with Playwright/Chromium headless. No JS fallback queue is written. Use this when your dataset is predominantly SPAs or JS-heavy sites.

### `use_js: optional`
Opportunistic escalation. Static extraction runs first; the `needs_js_rendering()` heuristic examines the result. If JS signals are detected (SPA patterns, low body/script ratio, anti-bot pages, loading-state text), the page is re-extracted with Playwright. `extraction_mode_used` reflects what actually ran (`static`, `js_after_static_failed`).

---

## Output schema

### Main output (`main_path`)

One row per company.

| Column | Values |
|---|---|
| `company_id` | Opaque string identifier from input |
| `resolved_url` | First URL that returned usable content |
| `homepage_text` | Extracted text from the homepage |
| `discovered_pages_text` | Concatenated text from internal pages |
| `total_chars` | Total character count |
| `pages_scraped_count` | Number of pages scraped |
| `extraction_mode_used` | `static` \| `js` \| `js_after_static_failed` \| `none` |
| `scrape_timestamp` | ISO 8601 UTC |
| `status` | `success` \| `thin_content` \| `all_urls_failed` \| `no_urls_provided` |

### Per-attempt log (`log_path`)

One row per URL attempt. Useful for debugging and reprocessing decisions.

| Column | Values |
|---|---|
| `company_id` | |
| `url_attempted` | |
| `attempt_number` | 1-based, increments on retry |
| `timestamp` | ISO 8601 UTC |
| `http_status_code` | Null on connection-level errors |
| `extraction_mode` | `static` \| `js` |
| `text_length_extracted` | Characters extracted at this attempt |
| `error_type` | Null on success |
| `error_message` | Null on success |
| `outcome` | `success` \| `retried` \| `failed_final` \| `skipped` |

### JS fallback queue (`js_fallback_queue_path`)

Only written when `use_js: false`. Lists companies with thin content for reprocessing with JS rendering.

| Column | Values |
|---|---|
| `company_id` | |
| `url` | The resolved URL |
| `text_length` | Characters extracted |
| `reason` | Human-readable explanation |

---

## Development

```bash
pip install pytest
python -m pytest tests/ -v
```

Tests cover: config validation, I/O round-trips, rate limiting, robots.txt, static scraper retry logic, nav-link extraction, sitemap fallback, and JS-rendering heuristic.
