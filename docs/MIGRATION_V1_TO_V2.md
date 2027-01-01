# Migrating FuseTap v1 sessions to 2.0

## Identify the input first

Automatic migration accepts **checksummed schema-version-1 journals** named `events.jsonl` under `sessions/<sha256-of-session-id>/`. Each line needs a stable event ID, the original session ID, a contiguous sequence starting at 1, an event kind and the remaining journal fields. A legacy `state.json` checkpoint is optional.

Raw agent transcripts and older flat observation logs have different formats. Preserve those separately. Use `fusetap watch` on supported original agent transcripts to build a new session. The watcher skips FuseTap journal and observation rows to avoid double counting. There is no general converter for arbitrary flat billing logs.

## Rehearse the upgrade on a copy

1. Stop all v1 proxy, hook and watcher writers. Keep a backup of the entire home, including pricing and checkpoints. Use a fresh destination for the copy.
2. Install 2.0 in a Python 3.11+ POSIX environment. The example assumes a source checkout and the default old home.
3. Inspect the copied sessions. The first report, export or write that opens a legacy session can create its database. Replace `review` with an existing ID.

```sh
cp -a "$HOME/.fusetap" "$HOME/fusetap-v2-trial"
export FUSETAP_HOME="$HOME/fusetap-v2-trial"
python -m pip install '.[proxy]'
fusetap --version
fusetap status --all
fusetap status review --json
fusetap receipt review
fusetap export review -o review-v2.jsonl
```

4. Check `storage.backend` for `sqlite`, `journal_mode` for `wal` and `health` for `ok`. Compare confirmed spend, blocked counts, reset state and last event sequence against the source. Check warnings before resuming traffic. Repeated event IDs are skipped. A truncated final line is ignored with a warning. A missing sequence or a checkpoint ahead of the journal prevents publication.
5. Point every v2 writer and report at the verified home. Keep the original backup. Once `state.db` exists, v2 treats it as authoritative. The original JSONL and checkpoint remain unchanged and will become stale.

For a standalone checksummed export, create a **new** home and put a copy in the expected directory. The ID must exactly match the journal. This example refuses to reuse a destination session directory.

```sh
export FUSETAP_HOME="$HOME/fusetap-replay"
python - <<'PY'
import os
from pathlib import Path
from hashlib import sha256
from shutil import copyfile

sid = "review"
directory = Path(os.environ["FUSETAP_HOME"]) / "sessions" / sha256(sid.encode()).hexdigest()
directory.mkdir(mode=0o700, parents=True, exist_ok=False)
copyfile("review-v2.jsonl", directory / "events.jsonl")
PY
fusetap status review --json
```

## Behavior changes

- Base installation runs hooks, watcher, reports and export with the standard library. Install the `proxy` extra for `proxy` and `run`. The `dev` extra includes transports and pytest.
- Use `fusetap export ID` for a fresh checksummed snapshot. Tools that tail the legacy session journal will see no new rows. A file destination must be new and outside the sessions directory.
- Concurrent calls reserve budget before sending. An estimate can return 429 without tripping the latch. A lost response can leave unsettled risk. Reset does not erase confirmed spend or that risk.
- The default 16 MiB request limit applies to wire bytes and decoded model requests. Use `--max-request-bytes` on proxy or run for larger workloads. Upstream timeouts before headers return 504.
- Alternating retries can trip the loop fuse. Prefix Diff attribution depends on request evidence. A usage-only transcript cannot reconstruct edits. Review fallback prices and cache diagnostics before comparing estimates.

## Troubleshooting and rollback

| Symptom | Action |
| --- | --- |
| No sessions found | Check the selected home, original ID, hashed directory and input format. |
| Database busy | Check for a long-running writer. Keep the ledger on a local filesystem with SQLite WAL support. Retry after the writer finishes. |
| Corrupt journal, checksum or sequence error | Preserve the files and restore a complete verified backup in a separate directory. An existing damaged database blocks fallback to stale JSONL. |
| Address already in use | Choose a different `--port` or use port 0. For an active owner error, stop the other proxy or choose a different session. |
| Unconfirmed wrapper traffic | Check whether the client uses the injected provider base URL. Inspect the session before assuming enforcement. |
| Metering degraded | Review partial events and compare against the provider's usage records before resuming. A new proxy owner records orphaned admissions as interrupted. |

For rollback, stop v2 writers, save a current export where possible and retain the entire v2 home, including any WAL sidecars. Switch the old installation back to the untouched v1 backup. Spending after the cutover is absent from that backup. Reconcile it separately before using the old budget. Never delete a live database or its WAL to force re-import.
