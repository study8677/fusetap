# FuseTap MVP Summary (`v0.1.0`)

## 1. Product Positioning & Architecture

**FuseTap** is an ultra-lightweight, pure-local, zero-DB cost circuit breaker and prompt-cache diagnostic monitor for Coding Agents (**Claude Code**, **Codex CLI**, **Antigravity / AGY**, and custom **Anthropic / OpenAI / Gemini** agent loops).

- **100% Python 3.11+ Standard Library** — `dependencies = []` in `pyproject.toml`; zero third-party runtime dependencies, zero `sqlite3` or external databases, zero background daemons, and zero cloud telemetry.
- **Pure Local JSONL Ledgers** — Session events and fuse state persist atomically under `~/.fusetap/sessions/` (or `$FUSETAP_HOME/sessions/` / `--home DIR`):
  - `<session_id>.jsonl` — lock-protected `O_APPEND` stream of `RequestEvent` records (one JSON object per turn).
  - `<session_id>.fuse.json` — atomic `os.replace` snapshot of `FuseState` (latched trip status, cumulative spend, stop-loss savings, reset count).
  - `<session_id>.cursor.json` — byte-offset and inode tracker for duplicate-free incremental transcript ingestion in `fusetap hook`.

---

## 2. Delivered Core Modules & Key Files

| Pillar | Files | Capabilities Delivered |
| :--- | :--- | :--- |
| **1. Models & Pricing Engine** | `src/fusetap/models.py`<br>`src/fusetap/pricing.py` | Lossless JSON-serializable dataclasses; provider usage extractors (`Anthropic`, `OpenAI` Chat & Responses with `cached_tokens` subtraction, `Google` Gemini `usageMetadata` + thinking tokens); 40 built-in 4-rate (`input`, `output`, `cache_read`, `cache_write`) model definitions across Claude, GPT-5/4.1/4o/o1/o3/o4/Codex, and Gemini 2.0/2.5/3; prefix/date/Bedrock/Vertex normalization; net `cache_savings` calculation; `~/.fusetap/pricing.json`, `FUSETAP_PRICING_FILE`, `FUSETAP_PRICING_JSON`, and `FUSETAP_PRICE_MULTIPLIER` relay overrides. |
| **2. Anomaly Detectors, Circuit Breaker & Ledger** | `src/fusetap/detector.py`<br>`src/fusetap/breaker.py`<br>`src/fusetap/ledger.py` | `CacheAvalancheDetector` (per-model hit-rate cliff drop & consecutive large rebuild streak detection, ignoring `<2,000`-token side calls); 3D `LoopDetector` (volatile-scrubbed request fingerprints, canonical tool-call signatures, masked error signatures with pre-flight `peek()`); thread-safe `CircuitBreaker` combining **Budget** (`--max-cost` + 80% warning), **Sliding-Window Burn-Rate** (`--max-rate-per-min`), **Loop** (`--max-loop`), and optional **Cache Avalanche** (`--trip-on-avalanche`) fuses with `--warn-only`, `reset()`, stop-loss estimation, and `from_ledger()` rehydration. |
| **3. Mode A: Streaming Reverse Proxy** | `src/fusetap/proxy.py` | Stdlib `ThreadingHTTPServer` intercepting `POST /v1/messages`, `POST /v1/chat/completions` (auto-injecting `stream_options.include_usage`), and `POST /v1/responses`, plus `GET /_fusetap/health` and `GET /_fusetap/status`; unbuffered real-time SSE (`text/event-stream`) line flushing with incremental `_SSEAccumulator`; pre-flight HTTP `429` JSON stop-loss interception (`X-FuseTap-Tripped: true`) without hitting upstream; custom `--upstream` & `--multiplier` support. |
| **4. Mode B: JSONL Watcher & Agent Hooks** | `src/fusetap/watcher.py` | Auto-detecting line-by-line JSONL parser for Claude Code, Codex CLI (`last_token_usage` & `total_token_usage` diffing), Antigravity/AGY, and generic logs; one-shot directory/glob scanning and live `tail -f` (`--follow`, rotation-aware); stateless `stdin` -> `stdout` `fusetap hook` engine supporting Claude Code (`PreToolUse`, `PostToolUseFailure`, `Stop`) and Codex hook payloads with incremental `transcript_path` ingestion. |
| **5. ASCII Receipt Renderer, CLI, Docs & Tests** | `src/fusetap/receipt.py`<br>`src/fusetap/cli.py`<br>`src/fusetap/__main__.py`<br>`README.md`, `tests/*` | Strictly fixed-width printable-ASCII (`0x20..0x7E`) billing receipt renderer (`render_receipt`), compact status cards, `--all` session tables, deterministic 10-turn + 2-blocked-retry `generate_demo_session`, 7-subcommand `argparse` CLI (`proxy`, `watch`, `hook`, `receipt`, `status`, `reset`, `demo`), comprehensive `README.md`, and 61-test offline `pytest` suite. |

---

## 3. Acceptance Verification Results

- **Offline Pytest Suite**: **`61 passed`** (`0` failures, `0` errors) across 5 test modules (`test_pricing_and_models.py`, `test_detector_breaker_ledger.py`, `test_proxy.py`, `test_watcher_and_hook.py`, `test_receipt_and_cli.py`) with `autouse` `FUSETAP_HOME` isolation to `tmp_path` and real ephemeral `127.0.0.1:0` mock upstream servers.
- **ASCII Receipt Alignment Audit**: `fusetap demo` produces 45 lines where **every line is strictly 60 columns wide** (`all(len(line) == 60)`) using 100% 1-column printable ASCII characters across widths `(44, 60, 80)` and Unicode/long-name edge cases.
- **Zero-Dependency & Zero-DB Audit**: AST import audit across all 11 files in `src/fusetap/` confirms 100% Python 3.11+ standard library modules only, with zero `sqlite3` or third-party runtime imports.

---

## 4. Quick Local Verification Commands

```bash
# Run the deterministic end-to-end demo & print the 60-column ASCII receipt (no disk writes)
PYTHONPATH=src python3 -m fusetap demo --no-save

# Run the full 100% offline test suite
PYTHONPATH=src /workspace/repobrain-triage/venv/bin/pytest -v
```
