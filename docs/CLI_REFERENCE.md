# FuseTap 2.0 CLI reference

Use `fusetap --version` to print the version. `-h` and `--help` display help at the top level and on every subcommand. Place command options after the subcommand. With no command, FuseTap prints help. Argument parsing errors exit 2. Operational errors normally exit 1.

## Common arguments

- `--home DIR` overrides `FUSETAP_HOME` and the default `~/.fusetap`. A specified home also selects its `pricing.json` for live pricing.
- `--session ID` accepts 1–128 printable characters. Empty, dot and parent path components are invalid. Session directories use a hash of the exact ID.
- `--width N` requests a receipt width in columns, default 60. The CLI accepts 1 through 4096.
- `--json` selects a JSON session summary, or a list of summaries for all sessions.
- `--max-cost USD` defaults to 5. Zero disables the budget except for `run`, which requires a positive value.
- `--max-rate-per-min USD` and `--max-rate USD` set the same 60-second spend limit, default 1. Zero disables it. At least two billed requests are needed to trip it. Cost and rate must be finite and nonnegative.
- `--max-loop N` defaults to 3. Nonpositive values disable the loop detector. The minimum active repetition threshold is 2. Alternating cycles require at least four steps.
- `--warn-only` records trips while allowing requests. `--trip-on-avalanche` turns a cache avalanche warning into a trip.
- `--max-request-bytes N` sets a positive limit, default 16777216 bytes (16 MiB). The listener checks wire bytes and decoded generation bodies. A violation returns HTTP 413.
- `--port N` accepts 0 through 65535. Zero asks the OS for a free port. `--upstream URL` overrides all provider routes.

For receipt, status, reset and export, use either the positional ID or the session option. Supplying both is an error. Receipt, status and reset default to the most recently modified session. Export requires an explicit ID.

## `fusetap run`

```sh
fusetap run --max-cost 2.50 -- my-agent review
```

Place the child executable and its arguments after `--`. Every run creates a fresh `run-` session. The listener uses `127.0.0.1` and an automatic port by default. Options are `--home`, `--port`, `--upstream`, `--max-request-bytes`, `--max-cost`, `--max-rate-per-min` (alias `--max-rate`), `--max-loop`, `--warn-only` and `--trip-on-avalanche`.

The wrapper preserves existing provider base URLs as upstreams unless overridden. For Gemini, `GOOGLE_GEMINI_BASE_URL` takes precedence over `GEMINI_API_BASE_URL`. It sets both Gemini variables and `ANTHROPIC_BASE_URL` to the local origin and appends `/v1` for `OPENAI_BASE_URL`. It adds loopback to `NO_PROXY` and `no_proxy`. The child inherits standard streams. FuseTap writes a receipt to stderr, forwards termination signals and propagates child exit status, including POSIX signal termination.

With terminal input, the child handles Ctrl+C directly. With redirected input, FuseTap starts a separate process group and forwards shutdown signals to the group. On shutdown it kills any remaining group members after the child exits or the two-second grace period expires.

## `fusetap proxy`

```sh
fusetap proxy --session sprint --port 8788 --max-cost 8 --max-rate 2
```

Start a foreground HTTP/1.1 listener. SIGINT, SIGTERM and SIGHUP stop acceptance, allow a brief drain and cancel outstanding work. The proxy preserves inherited ignored signals, including SIGHUP under `nohup`.

| Argument | Behavior and default |
| --- | --- |
| `--host HOST` | Listen on `127.0.0.1`. Non-loopback binds expose unauthenticated forwarding. |
| `--port N` | Listen on 8787. |
| `--home DIR`, `--session ID` | Use the selected ledger. The default session name is `proxy-YYYYMMDD-HHMMSS` in local time. |
| `--upstream URL` | Route all requests to one base URL. By default use the individual routes below. |
| `--openai-upstream URL` | `https://api.openai.com` |
| `--anthropic-upstream URL` | `https://api.anthropic.com` |
| `--google-upstream URL` | `https://generativelanguage.googleapis.com` |
| `--multiplier FLOAT` | Positive finite global price multiplier. Defaults to configured pricing or 1. |
| `--max-request-bytes N` | Request size limit as described above. |
| `--max-cost`, `--max-rate-per-min`, `--max-rate`, `--max-loop`, `--warn-only`, `--trip-on-avalanche` | Apply the common fuse settings. |

## `fusetap watch`

```sh
fusetap watch ./logs './archive/*.jsonl' --follow --from-start --receipt
```

Supply one or more file, directory or glob paths. Directories are scanned recursively for JSONL files. By default the command scans once. `-f` or `--follow` polls every `--poll-interval SECONDS` (default 0.25, finite and positive). With a directory argument, follow mode skips the existing records on its initial scan unless `--from-start` is set. Previously committed cursors still prevent duplicate charges. Interrupt following with Ctrl+C.

`--session ID` combines inputs under one ID. Otherwise FuseTap discovers session IDs from the logs or uses the file stem. `--home DIR` selects storage. `--receipt` prints a final receipt using `--width N`. Status lines go to stderr. The common `--max-cost`, `--max-rate-per-min`, `--max-rate`, `--max-loop`, `--warn-only` and `--trip-on-avalanche` settings affect recorded state. A watcher cannot intercept traffic.

## `fusetap hook`

```sh
fusetap hook --session review < hook.json
```

Read one JSON object from stdin and write a JSON decision to stdout. The hook can ingest a `transcript_path`, check a pre-tool request and record post-tool results. Stop callbacks omit the block decision to avoid restarting the agent. A processed decision returns exit 0 even when blocking. The host must act on the JSON.

`--session ID` overrides the payload ID (fallback `hook`). `--home DIR` selects storage. Common settings are `--max-cost`, `--max-rate-per-min`, `--max-rate`, `--max-loop`, `--warn-only` and `--trip-on-avalanche`.

## `fusetap receipt`

```sh
fusetap receipt sprint --width 80
```

Render spend, model totals, cache diagnostics, fuse state and high-cost turns for an optional ID. Supports `--session ID`, `--home DIR`, `--width N` and `--json`.

## `fusetap status`

```sh
fusetap status --all --json
```

Show a compact status for an optional ID or `--session ID`. `--all` lists all sessions and excludes either ID form. `--home DIR` selects the ledger root. `--json` emits the same full summary schema as receipt.

## `fusetap export`

```sh
fusetap export sprint --output sprint.jsonl
```

Specify an ID or `--session ID`. Select the ledger with `--home DIR`. `-o FILE` or `--output FILE` creates a new file outside the sessions directory. Omit it or use `-` for stdout. The exporter verifies every event before publishing and refuses to overwrite an existing destination.

## `fusetap reset`

```sh
fusetap reset --session sprint
```

Re-arm an optional ID or `--session ID` in `--home DIR`. An active session receives a local authenticated reset. An offline reset writes directly to SQLite. Spend, block counts and unsettled exposure survive.

## `fusetap demo`

```sh
fusetap demo --no-save --json
```

Simulate a ten-turn session and two blocked retries using built-in prices. `--session ID` defaults to `demo-coding-agent`. `--home DIR` selects storage. `--no-save` keeps the demo in memory. An existing session directory also forces an in-memory demo to protect its data. Choose `--width N` for the receipt or `--json` for the summary.
