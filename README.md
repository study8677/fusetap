# FuseTap 2.0

FuseTap tracks coding-agent spend locally. It can stop a repeated request before it reaches the model, show why a warm prompt lost its cache discount, and report how much spend is still uncertain after a broken stream.

[CLI reference](docs/CLI_REFERENCE.md) · [Architecture](docs/ARCHITECTURE_V2.md) · [Migrating from v1](docs/MIGRATION_V1_TO_V2.md)

## Try it offline

Use Python 3.11 or newer on a POSIX host. From this checkout, install the standard-library CLI and run a simulated session. The demo makes no provider calls.

```sh
python -m pip install .
fusetap --version
fusetap demo --session walkthrough
fusetap receipt walkthrough
fusetap status walkthrough --json
fusetap export walkthrough -o walkthrough.jsonl
```

The demo shows ten successful turns and two blocked retries. Look for `[CAUSE: system_prompt_mutated]` on turn six and the loop trip after repeated test failures. Use `fusetap demo --no-save` for an in-memory run.

## Protect a command

Install the proxy extra once. Replace `my-agent` with an executable that honors provider base URLs.

```sh
python -m pip install '.[proxy]'
fusetap run --max-cost 3 -- my-agent
```

`run` starts a private loopback proxy on an automatically assigned port. It sets `OPENAI_BASE_URL` to the local URL plus `/v1` and `ANTHROPIC_BASE_URL`, `GOOGLE_GEMINI_BASE_URL` and `GEMINI_API_BASE_URL` to the local origin. The child inherits credentials and standard streams. FuseTap prints its session ID, diagnostics and final receipt to stderr and propagates the child's exit status. A warning about unconfirmed traffic means the proxy saw no protected model request. Clients with hardcoded endpoints can bypass it.

For a long-running proxy, start this in one terminal.

```sh
fusetap proxy --session refactor --max-cost 5 --max-rate 1 --max-loop 3
```

Point the client at the proxy in a second terminal. Keep the listener on loopback because model forwarding has no local authentication.

```sh
export OPENAI_BASE_URL=http://127.0.0.1:8787/v1
export ANTHROPIC_BASE_URL=http://127.0.0.1:8787
export GOOGLE_GEMINI_BASE_URL=http://127.0.0.1:8787
export GEMINI_API_BASE_URL=http://127.0.0.1:8787
```

The asyncio HTTP/1.1 proxy loads `httpx` and `h11` at startup. It forwards JSON and server-sent events (SSE) and meters these generation POSTs.

| API | Example endpoint | Usage handling |
| --- | --- | --- |
| OpenAI Chat Completions | `/v1/chat/completions` | Requests streamed usage unless the client already set the option |
| OpenAI Responses | `/v1/responses` | Reads input, cached input, output and reasoning counters |
| Anthropic Messages | `/v1/messages` | Combines message start and delta usage, including cache creation |
| Native Gemini | `/v1beta/models/gemini-2.5-flash:generateContent` | Splits cached prompt tokens and counts thought tokens as output |
| Gemini streaming | `/v1beta/models/gemini-2.5-flash:streamGenerateContent?alt=sse` | Merges cumulative counters from SSE or a JSON array |

Other operations such as listing models and cancelling responses can still reach the upstream after a trip. The default request limit is 16 MiB. A local block returns HTTP 429 with `x-should-retry: false` and `x-fusetap-reason`. Upstream throttling and server errors retain their status.

## Observe transcripts or gate tools

Hooks, watching, reports, export and CLI imports use only the standard library. For clients that write JSONL logs, scan a file or follow a directory.

```sh
fusetap watch ./session.jsonl --receipt
fusetap watch ~/.claude/projects --follow --poll-interval 0.5
```

Watching observes calls already made. To gate tools, configure the host to run `fusetap hook` on pre-tool and post-tool events and honor its JSON decision. To try a single callback, run the following command.

```sh
echo '{"session_id":"hooks","hook_event_name":"PreToolUse","tool_name":"Bash","tool_input":{"command":"pytest"}}' | fusetap hook --max-loop 3
```

Use separate sessions for independent sources that report the same model spend. Transcript cursors deduplicate rereads of the same file, but a proxy call and a separate transcript observation can both be counted.

## Read the ledger

```sh
fusetap status --all
fusetap receipt refactor --width 80
fusetap reset refactor
```

- **Budget** includes confirmed spend, reservations for in-flight calls and unsettled risk. An estimate that exceeds the remaining budget can block one call without latching the fuse. Estimates cannot guarantee a final invoice amount.
- **Loops** include repeated requests, tool calls, errors and A-B-A-B cycles. Changing failure counts and successful tool-result pairs help distinguish progress from retries.
- **Prefix Diff** groups substantial turns by session, agent, provider and model. Causes include `system_prompt_mutated`, `tools_mutated`, `prefix_mutated`, `ttl_expired` and `new_subagent_cold_start`. Estimated wasted USD excludes cache-write premiums and is already part of observed spend.
- **Recovery** preserves partial usage and flags uncertain requests as `METERING DEGRADED`. Reset clears detector history and the latch while retaining spend and unsettled risk. A budget already exhausted will trip again.

Each session has a SQLite WAL ledger at `$FUSETAP_HOME/sessions/<sha256-of-session-id>/state.db`. The default home is `~/.fusetap`. Export produces checksummed JSONL in sequence order. Repeating an export of an unchanged ledger yields identical bytes. File output requires a new destination outside the sessions directory.

### Custom prices

The [built-in price table](src/fusetap/pricing.py) uses USD per million tokens. Override rates in `~/.fusetap/pricing.json` or set `FUSETAP_PRICING_FILE`. For example, a private model can use these rates.

```json
{
  "models": {
    "my-coder": {"input": 1.5, "output": 6, "cache_read": 0.15, "cache_write": 1.5}
  }
}
```

`FUSETAP_PRICING_JSON` overlays the file. A proxy multiplier overrides the global JSON multiplier, and `FUSETAP_PRICE_MULTIPLIER` takes priority over both. Per-model multipliers take highest priority. Check fallback pricing before relying on a budget.

## Command index

Use `-h` or `--help` at the top level or after any command. `fusetap --version` prints the installed version. See the [CLI reference](docs/CLI_REFERENCE.md) for defaults and arguments.

| Command | Purpose | Options |
| --- | --- | --- |
| `fusetap run` | Wrap a command | `--home` `--port` `--upstream` `--max-request-bytes` `--max-cost` `--max-rate-per-min` `--max-rate` `--max-loop` `--warn-only` `--trip-on-avalanche` |
| `fusetap proxy` | Listen for model traffic | `--home` `--session` `--host` `--port` `--upstream` `--openai-upstream` `--anthropic-upstream` `--google-upstream` `--max-request-bytes` `--multiplier` `--max-cost` `--max-rate-per-min` `--max-rate` `--max-loop` `--warn-only` `--trip-on-avalanche` |
| `fusetap watch` | Scan or follow paths | `--home` `--session` `-f` `--follow` `--from-start` `--poll-interval` `--receipt` `--width` `--max-cost` `--max-rate-per-min` `--max-rate` `--max-loop` `--warn-only` `--trip-on-avalanche` |
| `fusetap hook` | Process one JSON callback | `--home` `--session` `--max-cost` `--max-rate-per-min` `--max-rate` `--max-loop` `--warn-only` `--trip-on-avalanche` |
| `fusetap receipt` | Render costs and cache diagnostics | `--home` `--session` `--json` `--width` |
| `fusetap status` | Inspect one or all sessions | `--home` `--session` `--json` `--all` |
| `fusetap export` | Write a verified journal | `--home` `--session` `-o` `--output` |
| `fusetap reset` | Re-arm a fuse | `--home` `--session` |
| `fusetap demo` | Simulate an agent session | `--home` `--session` `--json` `--width` `--no-save` |

## Development

Install `.[dev]` in the repository virtual environment to include pytest and both proxy dependencies. Run `.venv/bin/pytest -q`. The integration suite uses local sockets and temporary ledgers. No provider credentials are needed.
