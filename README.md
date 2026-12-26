# FuseTap

**Lightweight local cost circuit breaker & prompt-cache receipt monitor for Coding Agents.**

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](#30-second-quickstart)
[![Storage dependencies](https://img.shields.io/badge/storage%20dependencies-stdlib-brightgreen.svg)](#local-storage-layout)
[![Storage](https://img.shields.io/badge/storage-SQLite%20WAL-orange.svg)](#local-storage-layout)
[![License: MIT](https://img.shields.io/badge/license-MIT-lightgrey.svg)](pyproject.toml)

Coding agents (**Claude Code**, **Codex CLI**, **Antigravity / AGY**, and custom **Anthropic / OpenAI / Gemini** loops) can burn through $20+ in minutes when a bash test enters a retry spiral or a mid-session system-prompt mutation silently triggers a **Prompt Cache Avalanche** (re-billing 60k+ context tokens on every turn).

**FuseTap** sits locally between your agent and upstream APIs—or tails your agent's local JSONL transcripts and tool hooks—to trip an automatic stop-loss fuse before runaway turns hit your bill, then prints a shareable monospace ASCII receipt showing where every cent and cached token went.

### Highlights

- **Python 3.11+** — The proxy loads `httpx` and `h11` on startup. Hooks, transcript scans, reports and exports run with the standard library alone.
- **Local SQLite ledgers** — Each session commits events, budget changes and transcript cursors together. [Export JSONL](#local-storage-layout) for inspection with `jq` or `grep`.
- **Two Drop-In Modes**:
  - **Mode A (`fusetap proxy`)**: Transparent local HTTP reverse proxy with unbuffered real-time SSE (`text/event-stream`) forwarding and instant pre-flight HTTP `429` stop-loss interception.
  - **Mode B (`fusetap watch` / `fusetap hook`)**: Zero-proxy JSONL log scanner (`tail -f`) and stateless `stdin`/`stdout` hook engine for OAuth/subscription agents like Claude Code, Codex CLI, and Antigravity (AGY).
- **Prompt Cache Avalanche Detection** — Detects sudden cache hit-rate cliff drops and consecutive large cache rebuild streaks caused by unstable prefixes or mutated `CLAUDE.md` / system prompts.
- **3 Latched Stop-Loss Fuses** — **Budget Fuse** (`--max-cost`), **Sliding-Window Burn-Rate Fuse** (`--max-rate-per-min`), and **3-Dimensional Loop Fuse** (`--max-loop` across request fingerprints, tool calls, and error signatures), plus optional `--trip-on-avalanche` and `--warn-only`.
- **Shareable Monospace ASCII Receipts** — Strictly aligned 1-column printable ASCII receipts (`fusetap receipt`) built for terminal output, PR comments, and screenshots.

---

## Shareable ASCII Receipt Preview

Run `fusetap demo` (or `PYTHONPATH=src python3 -m fusetap demo --no-save`) to simulate a deterministic 10-turn multi-model coding session featuring warm prompt caching, a Turn #06 **Cache Avalanche**, a 3x `pytest` **Loop Fuse** trip on Turn #10, and 2 intercepted retries:

```text
+==========================================================+
|             FUSETAP  //  AGENT COST RECEIPT              |
|                 LOCAL ZERO-DB COST FUSE                  |
+==========================================================+
| Session   : demo-coding-agent                            |
| Date (UTC): 2026-05-14 09:30:00 UTC                      |
| Duration  : 04:18                                        |
| Requests  : 10 ok / 2 blocked                            |
+----------------------------------------------------------+
| MODEL BREAKDOWN                                          |
| MODEL                       REQ  TOKENS      COST  SHARE |
| ........................................................ |
| claude-sonnet-4-5             8  531.3k   $0.8284  97.7% |
| gpt-5-codex                   1   30.9k   $0.0172   2.0% |
| gpt-5-codex-mini              1   25.6k   $0.0026   0.3% |
+----------------------------------------------------------+
| TOKEN & COST SUMMARY                                     |
| Total Spend             :                        $0.8483 |
| Input (uncached)        :                 51,300 (51.3k) |
| Output                  :                 12,170 (12.2k) |
| Cache Read              :               410,400 (410.4k) |
| Cache Write             :               114,000 (114.0k) |
+----------------------------------------------------------+
| PROMPT CACHE DIAGNOSTICS                                 |
| Cache Hit Rate          :   [##############......] 71.3% |
| Est. Cache Savings      :                  $0.9272 saved |
| Cache Avalanche Events  :                 [!] 1 detected |
+----------------------------------------------------------+
| CIRCUIT BREAKER & STOP-LOSS                              |
| Breaker Status          :         TRIPPED: loop_detected |
| Blocked Requests        :                  2 intercepted |
| Est. Stop-Loss Saved    :                        $0.2073 |
+----------------------------------------------------------+
| TOP BURN TURNS                                           |
| TURN MODEL                       COST  CACHE         TAG |
| ........................................................ |
| #06  claude-sonnet-4-5        $0.2805   0.0% [AVALANCHE] |
| #01  claude-sonnet-4-5        $0.2019   0.0%        [OK] |
| #10  claude-sonnet-4-5        $0.0697  89.9%      [LOOP] |
| #05  claude-sonnet-4-5        $0.0587  89.2%        [OK] |
+==========================================================+
| STATUS: FUSE TRIPPED (loop_detected) -- HALTED           |
| Run 'fusetap reset --session demo-coding-agent'          |
|   to re-arm the circuit breaker.                         |
+==========================================================+
```

---

## 30-Second Quickstart

### 1. Install (or Run Zero-Install from Source)

Requires **Python 3.11+**. No third-party packages are installed at runtime.

```bash
# Editable install (exposes the `fusetap` CLI)
pip install -e .

# Or run directly without installing:
PYTHONPATH=src python3 -m fusetap --version
```

### 2. 3-Second Tryout

```bash
# Pure in-memory demo (writes nothing to ~/.fusetap)
fusetap demo --no-save

# Or persist the demo session to ~/.fusetap/sessions/ so you can inspect & reset it
fusetap demo
```

### 3. Start the Local Circuit-Breaker Proxy

```bash
fusetap proxy --session feature-auth --max-cost 5.0 --max-rate-per-min 1.0 --max-loop 3
```

Point your coding agent at `http://127.0.0.1:8787` (see [Mode A examples](#client-setup-examples) below).

### 4. Inspect Receipts, Check Status & Re-Arm

```bash
# Render the ASCII billing receipt for the latest (or named) session
fusetap receipt
fusetap receipt --session feature-auth --width 60

# Compact status card for one session, or an aligned table of all sessions
fusetap status
fusetap status --all
fusetap status feature-auth --json

# Write a checksummed JSONL journal to stdout or a new file
fusetap export feature-auth
fusetap export feature-auth -o audit.jsonl

# Re-arm a tripped fuse after fixing the root cause (preserves spend history)
fusetap reset --session feature-auth
```

---

## Mode A: Transparent Local Reverse Proxy (`fusetap proxy`)

`fusetap proxy` runs a multi-threaded HTTP/1.1 reverse proxy (`127.0.0.1:8787` by default) that routes by provider automatically while keeping SSE streams completely unbuffered—every `data:` line is flushed to the client the instant it arrives from upstream.

### Supported Endpoints

| Endpoint | Provider / Purpose | Behavior |
| :--- | :--- | :--- |
| `POST /v1/messages` | Anthropic Messages API (also `/messages`) | Pre-flight fuse check; incremental SSE `message_start` / `content_block_*` / `message_delta` usage & `tool_use` parsing. Non-generation subpaths like `/v1/messages/count_tokens` pass through transparently. |
| `POST /v1/chat/completions` | OpenAI Chat Completions (also `/chat/completions`) | Pre-flight fuse check; auto-injects `stream_options: {"include_usage": true}` on streaming requests so prompt-cache & completion tokens are metered accurately. |
| `POST /v1/responses` | OpenAI Responses API / Codex CLI (also `/responses`) | Pre-flight fuse check; incremental SSE `response.*` usage, `function_call`, and error extraction. |
| `GET /_fusetap/health` | Local health probe | Returns `{"ok": true, "session_id": "...", "tripped": false}`. |
| `GET /_fusetap/status` | Live breaker telemetry | Returns JSON snapshot of session spend, sliding-window burn rate, loop streaks, and active `FuseConfig`. |

### Client Setup Examples

**Claude Code (API key mode):**

```bash
# Terminal 1: Start FuseTap
fusetap proxy --session claude-refactor --max-cost 5.0 --max-rate-per-min 1.5 --max-loop 3

# Terminal 2: Point Claude Code at FuseTap
ANTHROPIC_BASE_URL=http://127.0.0.1:8787 claude
```

**OpenAI SDK / Codex CLI:**

```bash
# Terminal 1: Start FuseTap
fusetap proxy --session codex-run --max-cost 3.0 --max-loop 3

# Terminal 2: Point OpenAI / Codex CLI at FuseTap
OPENAI_BASE_URL=http://127.0.0.1:8787/v1 codex
```

**Custom Relay / Unified API Gateway (`--upstream` + `--multiplier`):**

If you route all models through an OpenRouter-style gateway, enterprise proxy, or discounted/marked-up relay, override `--upstream` (or provider-specific `--anthropic-upstream` / `--openai-upstream`) and apply a price multiplier:

```bash
fusetap proxy \
  --upstream https://relay.example.com \
  --multiplier 0.6 \
  --max-cost 10.0 \
  --trip-on-avalanche
```

### Pre-Flight HTTP `429` Circuit-Open Response

Once a fuse trips, subsequent LLM generation requests are intercepted **locally in <1ms without contacting the upstream API**. FuseTap increments `blocked_count`, estimates the stop-loss USD saved from recent turn averages, sets `X-FuseTap-Tripped: true` and `X-FuseTap-Reason: <reason>`, and returns an Anthropic/OpenAI-compatible `429` JSON envelope:

```json
{
  "type": "error",
  "error": {
    "type": "fusetap_circuit_open",
    "code": "fusetap_circuit_open",
    "reason": "loop_detected",
    "message": "[FuseTap] Request blocked by local circuit breaker: Loop detected: identical tool call repeated 3x in a row (threshold 3). Run `fusetap reset --session claude-refactor` to resume.",
    "session_id": "claude-refactor",
    "current_cost_usd": 0.8483,
    "max_cost_usd": 5.0,
    "max_rate_per_min": 1.5,
    "blocked_count": 1,
    "estimated_stop_loss_usd": 0.10365,
    "tripped_at": 1778751242.0,
    "warn_only": false,
    "suggested_actions": [
      "The agent is repeating the same request/tool call/error. Give it new instructions or fix the failing step before resuming.",
      "Inspect the session with `fusetap receipt --session claude-refactor`.",
      "Close the fuse with `fusetap reset --session claude-refactor` to resume."
    ]
  }
}
```

---

## Mode B: JSONL Log Watcher & Coding Agent Hooks (`fusetap watch` / `fusetap hook`)

When your coding agent authenticates via OAuth or desktop sign-in rather than `*_BASE_URL`, use **Mode B** to monitor local JSONL session transcripts and enforce real-time tool-execution circuit breaking via hooks.

### Scanning & Live-Tailing Agent Logs (`fusetap watch`)

`fusetap watch` auto-detects **Claude Code**, **Codex CLI**, **Antigravity (AGY) / Gemini (`usageMetadata`)**, OpenAI, Anthropic, and FuseTap JSONL formats line-by-line, handling file rotation and newly created `.jsonl` files automatically.

```bash
# Claude Code: one-shot scan of a project directory and print an ASCII receipt
fusetap watch ~/.claude/projects/ --receipt

# Claude Code: real-time tail -f monitoring with custom budget & avalanche fuses
fusetap watch ~/.claude/projects/ --follow --max-cost 5.0 --trip-on-avalanche

# Codex CLI: live-tail active Codex sessions
fusetap watch ~/.codex/sessions/ -f --poll-interval 0.25 --max-loop 3

# Antigravity (AGY) / Gemini transcripts: scan JSONL logs and print wide receipt
fusetap watch ~/.gemini/antigravity-cli/brain/*/.system_generated/logs/transcript.jsonl --receipt --width 72
```

### Real-Time Claude Code Hook Integration (`fusetap hook`)

Wire `fusetap hook` into `~/.claude/settings.json` (or `.claude/settings.json` in your repository). On every tool invocation, FuseTap:
1. Reads the latest session state inside a SQLite write transaction.
2. Ingests complete new lines from `transcript_path` and records the file identity and byte offset alongside usage.
3. Evaluates all fuses (Budget, Burn-Rate, Loop, and optional `--trip-on-avalanche`) and emits an allow or block JSON decision on `stdout` (exit code `0`).

**Ready-to-use `.claude/settings.json` snippet:**

```json
{
  "hooks": {
    "PreToolUse": [
      {
        "matcher": ".*",
        "hooks": [
          {
            "type": "command",
            "command": "fusetap hook --max-loop 3 --max-cost 5.0 --max-rate-per-min 1.0"
          }
        ]
      }
    ],
    "PostToolUseFailure": [
      {
        "matcher": ".*",
        "hooks": [
          {
            "type": "command",
            "command": "fusetap hook --max-loop 3 --max-cost 5.0 --max-rate-per-min 1.0"
          }
        ]
      }
    ]
  }
}
```

**Example Hook Block Decision JSON (`stdout` when a fuse trips):**

```json
{
  "decision": "block",
  "reason": "[FuseTap] Loop detected: identical tool call repeated 3x in a row (threshold 3).",
  "continue": false,
  "stopReason": "[FuseTap] Loop detected: identical tool call repeated 3x in a row (threshold 3).",
  "hookSpecificOutput": {
    "hookEventName": "PreToolUse",
    "permissionDecision": "deny",
    "permissionDecisionReason": "[FuseTap] Loop detected: identical tool call repeated 3x in a row (threshold 3)."
  },
  "fusetap": {
    "session_id": "9f8c2a1e",
    "tripped": true,
    "reason": "loop_detected",
    "total_cost_usd": 0.8483,
    "blocked_count": 1,
    "alerts": [
      {
        "kind": "loop_detected",
        "severity": "warning",
        "message": "Loop detected: identical tool call repeated 3x in a row (threshold 3).",
        "timestamp": 1778751242.0,
        "details": {
          "dimension": "tool_calls",
          "signature": "bash:e91f4d308c2a",
          "count": 3,
          "threshold": 3
        }
      }
    ]
  }
}
```

---

## The 3 Fuses & Prompt Cache Avalanche Detection

All fuses **latch** once tripped: the circuit stays open until you explicitly re-arm it with `fusetap reset`. When multiple thresholds cross simultaneously, trip precedence is **Budget > Burn-Rate > Loop > Cache Avalanche**.

### 1. Budget Fuse (`--max-cost`, default: `$5.00`)
- Emits a one-time `budget_warning` alert when cumulative session spend crosses **80%** of `--max-cost`.
- Trips with `budget_exceeded` when cumulative spend reaches `--max-cost`, or pre-flight when the estimated cost of the upcoming request (averaged over the last 5 turns for that model) would push spend past `--max-cost`.
- Pass `--max-cost 0` (or `<= 0`) to disable.

### 2. Burn-Rate Fuse (`--max-rate-per-min` / `--max-rate`, default: `$1.00/min`)
- Tracks spend across a trailing **60-second sliding window** (`rate_window_sec = 60.0`).
- Trips with `burn_rate_exceeded` when at least 2 requests occur inside the window and their combined spend exceeds the per-minute cap—catching rapid multi-subagent bursts before they drain the entire session budget.
- Pass `--max-rate-per-min 0` (or `<= 0`) to disable.

### 3. Loop Fuse (`--max-loop`, default: `3`)
- Tracks consecutive identical streaks across **three independent dimensions**:
  1. **Request Fingerprint**: SHA-256 hash of normalized model + scrubbed trailing 2 conversation messages (stripping volatile keys such as `id`, `tool_use_id`, `cache_control`, `signature`, and `timestamp`).
  2. **Tool-Call Signature**: Canonical `<tool_name>:<sorted_args_hash12>` across Anthropic `tool_use`, OpenAI `tool_calls` / `function_call`, Gemini `functionCall`, and hook `tool_input`.
  3. **Error Signature**: `<status|na>:<error_type>:<masked_hash10>` with UUIDs, API IDs, line numbers, and durations masked out so repeated failing tests or HTTP errors match reliably.
- **Pre-flight peek**: If 2 identical turns have already executed and `--max-loop 3` is set, FuseTap blocks the 3rd identical request *before* sending it upstream.
- Pass `--max-loop 0` (or `<= 0`) to disable (minimum effective threshold when enabled is `2`).

### Prompt Cache Avalanche Detection (`--trip-on-avalanche`)
- Tracked independently per normalized model on substantial prompts (`total_prompt_tokens >= 2,000`). Small side-calls (such as title generation or lightweight classification) are ignored so they neither trigger false alerts nor reset warm-cache baselines.
- Detects two distinct cache-collapse failure modes:
  1. **Hit-Rate Cliff (`hit_rate_drop`)**: The previous turn achieved a `>= 50%` cache hit ratio and the current turn drops by `>= 50%` relatively (e.g., `89.2% -> 0.0%` after injecting a dynamic timestamp into the system prompt, editing `CLAUDE.md`, or mutating tool definitions mid-session). Computes `missed_cache_tokens` and `estimated_extra_cost_usd`.
  2. **Consecutive Rebuild Streak (`rebuild_streak`)**: Fires when `>= 2` consecutive turns write `>= 2,000` `cache_creation_tokens` while `cache_read_tokens < cache_creation_tokens` (e.g., cache TTL expiry thrashing or broken cache breakpoints).
- By default, cache avalanches emit a `cache_avalanche` warning and tag the turn `[AVALANCHE]` on your receipt. Pass `--trip-on-avalanche` on `proxy`, `watch`, or `hook` to hard-trip the circuit breaker (`cache_avalanche`).

### Reading a prefix diagnosis

A `[CAUSE: ...]` tag identifies a possible reason for a drop of at least 50%
and two cached tokens. The proxy and watcher compare requests within each
session, agent, provider and normalized model. Watcher rows need request
fields at the top level or in `request`, `request.body`, `request_body` or
`body`. Usage alone can trigger a cache alert but cannot identify an edit.

The zero-based indices in `prefix_diffs` locate the first changed system block
and message. Appending messages preserves the earlier history. Each baseline
covers up to 64 system blocks, 1,024 messages and 128 tool definitions.
The first 4,096 system characters support exact character offsets within
each block. Tool lists show up to eight names per category. Baselines stay in
memory for up to 32 groups. Requests below the avalanche threshold (2,000
prompt tokens by default) leave baselines unchanged. To resume, the watcher
stores file offsets, per-turn cache reads and group identifiers, then rereads
the original request rows. Reports retain lengths and short process-keyed change hashes.
Time gaps and cold agents are low-confidence hints.

For each attributed turn, `wasted_tokens` estimates
`max(0, min(previous_reads, current_prompt_tokens) - current_reads)`.
`wasted_usd` is a lower-bound estimate using the input minus cache-read rate
and the model's price multiplier. It excludes cache write premiums, including
Anthropic's 5-minute and 1-hour premiums. JSON labels this convention with
`wasted_usd_basis: "lower_bound_excluding_cache_write_premium"`.
Unknown pricing and nonpositive discounts contribute zero USD.
Multiple changes in one turn count once. The estimate is already part of
observed spend and adds no charge to the ledger.

### Observation Mode (`--warn-only`) & Re-Arming (`fusetap reset`)
- **`--warn-only`**: Never blocks traffic (`allowed=True`), while still recording every alert and marking the session `WARN-ONLY (<reason>)` so you can audit thresholds safely on real workloads.
- **`fusetap reset [--session <id>]`**: Clears the tripped latch, resets loop/avalanche detector streaks, and empties the sliding burn-rate window while preserving cumulative `total_cost_usd`, `blocked_count`, and `estimated_stop_loss_usd`. *(Note: if cumulative spend already exceeds `--max-cost`, raise `--max-cost` when resuming.)*

---

## Pricing Engine & Custom / Relay Overrides

### Built-In Model Coverage

All built-in rates in `src/fusetap/pricing.py` are denominated in **USD per 1M tokens** across four components (`input` uncached, `output` including reasoning/thinking tokens, `cache_read`, and `cache_write`):

- **Anthropic**: `claude-opus-4-6`, `claude-opus-4-5`, `claude-opus-4-1`, `claude-opus-4`, `claude-sonnet-4-6`, `claude-sonnet-4-5`, `claude-sonnet-4`, `claude-3-7-sonnet`, `claude-3-5-sonnet`, `claude-haiku-4-5`, `claude-3-5-haiku`, `claude-3-haiku`, `claude-3-opus` *(accounts for Anthropic's 1.25x 5-minute TTL `cache_write` premium)*.
- **OpenAI**: `gpt-5`, `gpt-5-mini`, `gpt-5-nano`, `gpt-5-codex`, `gpt-5-codex-mini`, `gpt-5.1`, `gpt-5.1-codex`, `gpt-5.1-codex-mini`, `gpt-5.2`, `gpt-4.1`, `gpt-4.1-mini`, `gpt-4.1-nano`, `gpt-4o`, `gpt-4o-mini`, `o1`, `o3`, `o3-pro`, `o3-mini`, `o4-mini`, `codex-mini-latest` *(automatically subtracts `cached_tokens` from total `prompt_tokens` / `input_tokens` so cached tokens are never double-billed as uncached input)*.
- **Google**: `gemini-3-pro`, `gemini-3-flash`, `gemini-2.5-pro`, `gemini-2.5-flash`, `gemini-2.5-flash-lite`, `gemini-2.0-flash`, `gemini-2.0-flash-lite` *(subtracts `cachedContentTokenCount` from `promptTokenCount` and bills `thoughtsTokenCount` at output rates)*.

Model identifiers are normalized automatically—stripping routing prefixes (`anthropic/`, `openrouter/openai/`, Bedrock `us.anthropic.`), version/context tags (`-v1:0`, `@20250929`, `[1m]`, `ft:`), date suffixes (`-20250514`, `-2024-08-06`), and `-latest`. Unlisted variants match by longest prefix, then family keyword (`opus`, `sonnet`, `haiku`, `codex`, `gpt`, `gemini`), and finally `default` (`claude-sonnet-4-5`).

### Custom `~/.fusetap/pricing.json` Schema

Create `~/.fusetap/pricing.json` (or `$FUSETAP_HOME/pricing.json`) to add private/local models, override rates partially (merging onto built-in rates), or set global/per-model relay multipliers:

```json
{
  "multiplier": 1.2,
  "default": {
    "input": 3.0,
    "output": 15.0,
    "cache_read": 0.3,
    "cache_write": 3.75
  },
  "models": {
    "claude-sonnet-4-5": {
      "multiplier": 0.5
    },
    "my-corp-coder-v2": {
      "input": 1.5,
      "output": 6.0,
      "cache_read": 0.15,
      "cache_write": 1.5,
      "multiplier": 1.0
    }
  }
}
```

*(Flat top-level model objects without the `"models"` wrapper are also accepted.)*

### Environment Variables & Precedence

| Environment Variable | Purpose |
| :--- | :--- |
| `FUSETAP_HOME` | Base directory for session ledgers and default `pricing.json` (default: `~/.fusetap`; overridden per CLI call by `--home DIR`). |
| `FUSETAP_PRICING_FILE` | Explicit path to a custom pricing JSON file (overrides `$FUSETAP_HOME/pricing.json`). |
| `FUSETAP_PRICING_JSON` | Inline JSON string using the pricing override schema above (overrides pricing file entries). |
| `FUSETAP_PRICE_MULTIPLIER` | Global float multiplier applied to all models without a per-model `"multiplier"` (e.g. `0.5` for a 50% relay discount or `1.5` for a markup). |

**Rate resolution precedence** (lowest to highest):
`BUILTIN_PRICING` < pricing file (`$FUSETAP_PRICING_FILE` or `$FUSETAP_HOME/pricing.json`) < `FUSETAP_PRICING_JSON` < programmatic `PricingEngine(overrides=...)`.

**Global multiplier precedence** (lowest to highest):
`1.0` < pricing file `"multiplier"` < `FUSETAP_PRICING_JSON` `"multiplier"` < `fusetap proxy --multiplier` / `PricingEngine(multiplier=...)` < `FUSETAP_PRICE_MULTIPLIER` *(a per-model `"multiplier"` always wins for that specific model)*.

---

## CLI Reference & Architecture Overview

### CLI Commands (`fusetap --help`)

| Command | Description | Key Flags |
| :--- | :--- | :--- |
| `fusetap proxy` | Start local transparent HTTP reverse proxy for Anthropic & OpenAI APIs | `--host 127.0.0.1`, `--port 8787`, `--upstream URL`, `--openai-upstream URL`, `--anthropic-upstream URL`, `--session ID`, `--max-cost 5.0`, `--max-rate-per-min 1.0` (`--max-rate`), `--max-loop 3`, `--warn-only`, `--trip-on-avalanche`, `--multiplier FLOAT`, `--home DIR` |
| `fusetap watch` | Scan or live-tail local JSONL agent transcripts (Claude Code, Codex, AGY) | `PATHS...`, `-f` / `--follow`, `--poll-interval 0.25`, `--session ID`, `--receipt`, `--width 60`, `--max-cost 5.0`, `--max-rate-per-min 1.0`, `--max-loop 3`, `--warn-only`, `--trip-on-avalanche`, `--home DIR` |
| `fusetap hook` | Evaluate Claude Code / Codex hook JSON from `stdin` and write allow/block JSON to `stdout` | `--session ID`, `--max-cost 5.0`, `--max-rate-per-min 1.0`, `--max-loop 3`, `--warn-only`, `--trip-on-avalanche`, `--home DIR` |
| `fusetap receipt` | Render shareable fixed-width monospace ASCII billing receipt (or JSON summary) | `[SESSION_ID]`, `--session ID`, `--width 60`, `--json`, `--home DIR` |
| `fusetap status` | Show compact session fuse card, or list `--all` recorded sessions in a table | `[SESSION_ID]`, `--session ID`, `--all`, `--json`, `--home DIR` |
| `fusetap export` | Export checksummed events to stdout or a new JSONL file | `SESSION_ID` or `--session ID`, `-o FILE`, `--home DIR` |
| `fusetap reset` | Re-arm a tripped circuit breaker while preserving cumulative spend & stop-loss history | `[SESSION_ID]`, `--session ID`, `--home DIR` |
| `fusetap demo` | Simulate a deterministic 10-turn multi-model session & print the ASCII receipt | `--session demo-coding-agent`, `--width 60`, `--no-save`, `--json`, `--home DIR` |

### Module Architecture

```text
  Coding Agent (Claude Code / Codex CLI / AGY / SDK)
         │                                 │
   Mode A: HTTP/SSE                  Mode B: JSONL & Hooks
         ▼                                 ▼
  ┌──────────────┐                 ┌───────────────┐
  │   proxy.py   │                 │  watcher.py   │
  │ (HTTP + SSE) │                 │ (tail + hook) │
  └──────┬───────┘                 └───────┬───────┘
         └───────────────┬─────────────────┘
                         ▼
                ┌─────────────────┐
                │   breaker.py    │◄──── pricing.py (4-rate USD/1M + multipliers)
                │ (CircuitBreaker)│◄──── detector.py (LoopDetector + CacheAvalancheDetector)
                └────────┬────────┘
                         ▼
                ┌─────────────────┐
                │    ledger.py    │────► receipt.py / cli.py (ASCII receipt & status)
                │   SQLite WAL    │      models.py (dataclasses & usage extractors)
                └─────────────────┘
```

- `src/fusetap/models.py` — Pure dataclasses (`UsageRecord`, `CostBreakdown`, `RequestEvent`, `AlertEvent`, `FuseConfig`, `FuseState`, `BreakerDecision`, `SessionSummary`) and provider usage extractors.
- `src/fusetap/pricing.py` — Built-in 4-rate model pricing table, model identifier normalization, net `cache_savings` calculation, and file/env/relay multiplier overrides.
- `src/fusetap/detector.py` — Pure in-memory `CacheAvalancheDetector` (hit-rate cliff & consecutive rebuild streak) and 3D `LoopDetector` (request fingerprint, tool-call signature, masked error signature).
- `src/fusetap/breaker.py` — Thread-safe `CircuitBreaker` orchestrating Budget, Burn-Rate, Loop, and Cache Avalanche fuses, stop-loss estimation, ledger rehydration (`from_ledger`), and HTTP `429` payload construction.
- `src/fusetap/storage.py` and `ledger.py` — SQLite event storage, JSONL migration and export, and `SessionSummary` aggregation.
- `src/fusetap/proxy.py` — Stdlib `ThreadingHTTPServer` reverse proxy with incremental `_SSEAccumulator` streaming relay.
- `src/fusetap/watcher.py` — Multi-format JSONL parser, `tail -f` watcher, and stateless Claude Code / Codex hook engine with incremental transcript cursor tracking.
- `src/fusetap/receipt.py` — Fixed-width printable-ASCII receipt renderer, session tables, and deterministic demo generator.
- `src/fusetap/cli.py` — Stdlib `argparse` entry point for all 7 subcommands.

### Local Storage Layout

```text
~/.fusetap/                                  # or $FUSETAP_HOME / --home DIR
├── pricing.json                             # Optional custom model rates & relay multipliers
└── sessions/
    └── <sha256-of-session-id>/
        ├── state.db                         # Events, projected state and transcript cursors
        ├── state.db-wal, state.db-shm       # SQLite-managed files while in use
        └── runtime.json                     # Private control endpoint while the proxy runs
```

Use a local filesystem. Each writer takes `BEGIN IMMEDIATE` before evaluating
admission. SQLite waits up to 10 seconds for a busy writer and uses
`synchronous=FULL` to sync the WAL on commit. Readers see a consistent committed
snapshot. Leave the database and its WAL together. After migration, both
`events_path()` and `fuse_state_path()` point to the **same database**.
Deleting either path deletes the ledger.

Stop older writers before upgrading. On first access, FuseTap imports the
session directory's checksummed `events.jsonl` once, preserving the original
files. It warns about malformed rows and unfinished tails. A nonempty log
with no valid events, a sequence gap or evidence of lost checkpointed events
stops migration before the database is published. Repair the source and
retry. Once `state.db` exists, FuseTap never reimports the legacy log, even
if the database is truncated. Restore a damaged database from a current backup.

The `storage` object in `status --json` and `receipt --json` reports the SQLite
journal mode, committed event count and health from the same snapshot.
Reports run SQLite `quick_check` and verify journal sequences and checksums.
CLI export requires an explicit session ID. Choose a new file outside the
sessions directory. Treat exports as private because they include identifiers,
tool names, ledger projections and transcript cursors.

To inspect or export a session in Python, replace `my-session` with its original ID.

```python
from fusetap.ledger import get_fusetap_dir
from fusetap.storage import SessionStore

store = SessionStore(get_fusetap_dir(), "my-session")
store.export_jsonl("audit.jsonl")
for event in store.iter_events():
    print(event["sequence"], event["kind"], event["amount"])
```

The export contains one checksummed event per line in sequence order. Amounts
are integer nanodollars. To import into a fresh home, place the export at
`store.path / "events.jsonl"` under the same session ID before the first read
or write. The higher-level `fusetap.ledger.iter_events()` continues to yield
`RequestEvent` observations for receipts.

---

## Development & Testing

FuseTap's test suite is **100% offline and deterministic**—spinning up ephemeral `127.0.0.1:0` mock upstream HTTP/SSE servers and isolating all ledger writes inside temporary directories (`tmp_path`) so `~/.fusetap` is never touched.

```bash
# Install with dev dependencies (pytest >= 8.0)
pip install -e ".[dev]"

# Run the offline test suite
pytest -v

# Or run directly without editable install
PYTHONPATH=src pytest -v
```
