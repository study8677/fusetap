# FuseTap 2.0 architecture

## Data flow

```text
Agent ── HTTP ──► h11 listener ── admission ──► httpx ──► provider
  ▲                    │                          │
  └── JSON or SSE ─────┴──── raw response bytes ◄─┘
                       │ bounded metering copy
                       ▼
JSONL watcher ──► normalized usage and tool evidence ◄── stdin hook
                       │
              pricing, Prefix Diff, breaker
                       │
               session SQLite WAL
                       │
          status, receipt, JSONL export
```

## D1 · Standard-library hot path

The console script and `python -m fusetap` share `cli.main`. Reports, hook processing, transcript ingestion, pricing, control and SQLite use Python's standard library. Even importing `proxy.py` leaves the transport libraries unloaded. Only `FuseTapProxyServer.start()` imports `httpx` and `h11`. The `proxy` and `dev` extras provide them. Local session ownership uses POSIX `flock`.

## D2 · Atomic storage and replay

Each exact UTF-8 session ID maps to a SHA-256 directory under `sessions/`. A new database is built privately and linked into place without replacing an existing ledger. A checksummed legacy journal is imported only during creation. SQLite uses WAL, `synchronous=FULL` for writes, a default ten-second busy timeout and `user_version=1`.

| Table | Fields and invariants |
| --- | --- |
| `events` | `sequence INTEGER PRIMARY KEY`, unique `event_id TEXT`, unique nullable `settled TEXT`, `amount INTEGER` and `payload BLOB`. Only completed requests populate `settled` with the request ID. |
| `session` | One row with `id=1`, `session_id TEXT`, `sequence INTEGER` and a checksummed `projection BLOB` containing totals, open reservations, unsettled amounts, fuse and detector state, transcript cursors and logical-turn bookkeeping. |

Amounts use integer nanodollars. An interruption amount represents exposure. Summing all event amounts would count reservations as spend. Confirmed totals incorporate completed and observed usage.

A writer takes `BEGIN IMMEDIATE` before refreshing state. Nested breaker operations reuse the transaction. Events, cursors and the derived projection commit together. A per-breaker reentrant lock serializes threads using the same object. SQLite serializes independent writers to the same session and allows readers to take consistent snapshots. Connections close at the end of each transaction, including on rollback. An invalid or missing projection can be rebuilt from verified events. Sequence loss fails closed.

Reports run `quick_check` and verify ordered event checksums and index fields. Export reads one snapshot and writes one schema-version-1 JSON object per line, with a SHA-256 checksum of the sorted-key JSON excluding `checksum`. The CLI stages stdout and publishes files only after successful verification. Re-exporting unchanged data produces the same bytes. Checksums detect damage and do not authenticate the writer.

## D3 · Admission, settlement and ownership

1. A proxy acquires the session owner lock, recovers orphaned reservations as interrupted requests and publishes a private `runtime.json` with a loopback host, port and random bearer token. A specific non-loopback bind gets a separate loopback listener for control requests. A second owner cannot serve that session.
2. The server reads one HTTP request per connection. It checks declared length before acknowledging `100 Continue`, counts chunked data and bounds gzip/deflate decoding. Invalid requests receive 400 or 413 before admission.
3. For a generation POST, the breaker checks prior trips, rate, loop evidence and estimated exposure. Exposure includes confirmed, reserved, unsettled and proposed amounts. A prediction alone can deny admission without latching a trip. The admitted request ID and estimate commit before network I/O.
4. The proxy forwards only client-advertised `gzip`, `deflate` and `identity` response codings, defaulting to `identity`. The event loop relays raw bytes with downstream backpressure and inspects a bounded copy on completion or interruption. A socket reset cancels a stalled relay. A client can close its write side and still read the response. No SQLite transaction spans an upstream await.
5. Complete usage replaces the reservation with confirmed cost. Known unsent calls and recognized complete, unmetered rejections such as 429 release it at zero cost. Missing or partial evidence moves the reservation to unsettled risk, preserving observed counters and a conservative cost floor. A later complete settlement for that ID replaces the risk once. Reset preserves exposure.

SQLite contention that exceeds the busy timeout during admission or control returns 503. Status reads use a WAL snapshot. Reset and its returned state share one write transaction. If settlement hits a busy database, the proxy logs the error, finishes the HTTP response and retries pending settlements in completion order before admitting more requests. The reservations remain in SQLite until settlement or owner recovery.

Upstream timeouts before downstream headers produce 504. Other transport failures there produce 502. Provider status codes pass through. After headers are sent a transport break closes the stream without a second HTTP response. A syntactically damaged SSE body may arrive intact over HTTP and still produce degraded metering. The metering copy is limited to 16 MiB independently of the request setting.

One background thread hosts the asyncio loop, one shared async client and up to 128 handlers. Prefix comparison and breaker settlement run synchronously in completion order on that loop. Shutdown closes the listener, allows a short drain, cancels remaining handlers, waits for cleanup, removes owner/control files and closes the HTTP client. SIGKILL cannot perform this cleanup. The next owner recovers persisted reservations.

## D4 · Native provider adapters

| Endpoint | Normalization |
| --- | --- |
| `/v1/chat/completions` | Inject `stream_options.include_usage` when absent for streams. Collect tool deltas, usage and the final `[DONE]` marker. |
| `/v1/responses` | Merge Responses events, final usage and function-call arguments. |
| `/v1/messages` | Merge Anthropic start and delta counters and assemble tool input fragments. |
| `/v1beta/models/{model}:generateContent` and `:streamGenerateContent` | Infer the model from the path, retain query parameters and merge native Gemini JSON, arrays or SSE. The same suffixes work under `v1` and `v1alpha`. |

The OpenAI and Anthropic routes also accept the unversioned paths. Uncached input, cache reads and cache creation are disjoint. Reasoning tokens are a subset of billed output. Gemini late cache and thought counters adjust the split without adding cumulative snapshots together.

## D5 · Prefix Diff

The monitor compares completed successful turns with at least 2,000 prompt tokens by default. It keeps up to 32 groups keyed by session, provider, normalized model and agent. Short calls leave warm baselines untouched. The proxy hashes `X-FuseTap-Agent` locally and strips it upstream. The watcher can reconstruct baselines from prior transcript offsets.

A read drop of at least half and at least two tokens triggers comparison. System, tool and message changes take priority in that order. The resulting labels are `system_prompt_mutated`, `tools_mutated` and `prefix_mutated`. Timing and sibling evidence can instead produce `ttl_expired` or `new_subagent_cold_start`. Evidence includes bounded names, indices, lengths and keyed hashes. Estimated waste uses missed reads times the input/read price difference, excluding write premiums. Fallback rates contribute zero attributed USD.

## D6 · Loop evidence and regression gates

Preflight peeks at normalized fingerprints and error signatures. Observations update persisted streaks and alternating histories. A-B-A-B cycles require at least `max(4, max_loop)` steps when enabled. Action/result evidence helps separate repeated failures from successful alternation and changing results. Reset clears loop and cache history.

The golden suite checks provider bytes, usage splits, prices, tool signatures and cache attribution. Separate gates cover cold imports, CLI documentation, WAL crash points, concurrent admission and large-session reports.
