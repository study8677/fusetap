"""Local JSONL ledger for FuseTap (no database).

Layout::

    $FUSETAP_HOME (default ~/.fusetap)        <- get_fusetap_dir()
    └── sessions/                             <- get_sessions_dir()
        ├── <session_id>.jsonl                <- one RequestEvent per line
        └── <session_id>.fuse.json            <- FuseState

Every function accepts ``base_dir``: an explicit FuseTap home directory that
takes precedence over ``$FUSETAP_HOME``. Session IDs are sanitized with
``sanitize_session_id`` before touching the filesystem.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import threading
import time
from pathlib import Path
from typing import Iterable

from .models import (
    ALERT_CACHE_AVALANCHE,
    FuseState,
    RequestEvent,
    SessionSummary,
)

EVENTS_SUFFIX = ".jsonl"
FUSE_SUFFIX = ".fuse.json"
DEFAULT_SESSION_ID = "default"
_MAX_ID_LEN = 128
_UNSAFE_RE = re.compile(r"[^A-Za-z0-9._-]+")

_write_lock = threading.Lock()


def sanitize_session_id(session_id: str | None) -> str:
    """Make ``session_id`` safe as a filename (idempotent).

    Keeps ``[A-Za-z0-9._-]``, replaces other runs with ``_``, strips leading
    dots/underscores/dashes (no hidden files, no ``..``), caps length at 128,
    and falls back to ``"default"`` when empty.
    """
    sid = _UNSAFE_RE.sub("_", str(session_id or "")).lstrip("._-")
    sid = sid[:_MAX_ID_LEN].rstrip(".")
    return sid or DEFAULT_SESSION_ID


def get_fusetap_dir(base_dir: str | Path | None = None) -> Path:
    """FuseTap home: ``base_dir`` > ``$FUSETAP_HOME`` > ``~/.fusetap`` (not created)."""
    if base_dir is not None:
        return Path(base_dir).expanduser()
    env = os.environ.get("FUSETAP_HOME")
    if env:
        return Path(env).expanduser()
    return Path.home() / ".fusetap"


def get_sessions_dir(base_dir: str | Path | None = None, *, create: bool = False) -> Path:
    """``<fusetap_dir>/sessions``; created only when ``create`` is True."""
    path = get_fusetap_dir(base_dir) / "sessions"
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def events_path(session_id: str, base_dir: str | Path | None = None) -> Path:
    """Path of the session's JSONL event log."""
    return get_sessions_dir(base_dir) / f"{sanitize_session_id(session_id)}{EVENTS_SUFFIX}"


def fuse_state_path(session_id: str, base_dir: str | Path | None = None) -> Path:
    """Path of the session's fuse state JSON."""
    return get_sessions_dir(base_dir) / f"{sanitize_session_id(session_id)}{FUSE_SUFFIX}"


# --------------------------------------------------------------------------- #
# Events
# --------------------------------------------------------------------------- #


def append_event(event: RequestEvent, base_dir: str | Path | None = None) -> Path:
    """Append ``event`` as one JSON line. Sanitizes/fills ``event.session_id``.

    Uses a single ``write()`` on an ``O_APPEND`` handle so concurrent writers
    (proxy threads, watcher process) do not interleave lines.
    """
    event.session_id = sanitize_session_id(event.session_id)
    get_sessions_dir(base_dir, create=True)
    path = events_path(event.session_id, base_dir)
    line = json.dumps(event.to_dict(), ensure_ascii=False, separators=(",", ":")) + "\n"
    with _write_lock:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(line)
            fh.flush()
    return path


def iter_events(session_id: str, base_dir: str | Path | None = None) -> Iterable[RequestEvent]:
    """Yield events from the session log, silently skipping malformed lines."""
    path = events_path(session_id, base_dir)
    if not path.is_file():
        return
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            raw = raw.strip()
            if not raw:
                continue
            try:
                data = json.loads(raw)
            except ValueError:
                continue
            if not isinstance(data, dict):
                continue
            try:
                yield RequestEvent.from_dict(data)
            except (TypeError, ValueError):
                continue


def load_events(session_id: str, base_dir: str | Path | None = None) -> list[RequestEvent]:
    """All events of a session in file (chronological append) order; [] if none."""
    return list(iter_events(session_id, base_dir))


def list_sessions(base_dir: str | Path | None = None) -> list[str]:
    """Session IDs that have an event log or fuse state, newest (mtime) first."""
    sdir = get_sessions_dir(base_dir)
    if not sdir.is_dir():
        return []
    latest: dict[str, float] = {}
    for p in sdir.iterdir():
        name = p.name
        if name.endswith(FUSE_SUFFIX):
            sid = name[: -len(FUSE_SUFFIX)]
        elif name.endswith(EVENTS_SUFFIX):
            sid = name[: -len(EVENTS_SUFFIX)]
        else:
            continue
        if not sid or not p.is_file():
            continue
        try:
            mtime = p.stat().st_mtime
        except OSError:
            continue
        latest[sid] = max(latest.get(sid, 0.0), mtime)
    return [sid for sid, _ in sorted(latest.items(), key=lambda kv: (kv[1], kv[0]), reverse=True)]


def get_latest_session_id(base_dir: str | Path | None = None) -> str | None:
    """Most recently modified session ID, or None if there are no sessions."""
    sessions = list_sessions(base_dir)
    return sessions[0] if sessions else None


# --------------------------------------------------------------------------- #
# Fuse state
# --------------------------------------------------------------------------- #


def load_fuse_state(session_id: str, base_dir: str | Path | None = None) -> FuseState | None:
    """Load the session's ``FuseState``; None if missing or unreadable."""
    path = fuse_state_path(session_id, base_dir)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    state = FuseState.from_dict(data)
    state.session_id = sanitize_session_id(state.session_id or session_id)
    return state


def save_fuse_state(state: FuseState, base_dir: str | Path | None = None) -> Path:
    """Atomically write ``state`` (tmp file + ``os.replace``)."""
    state.session_id = sanitize_session_id(state.session_id)
    sdir = get_sessions_dir(base_dir, create=True)
    path = fuse_state_path(state.session_id, base_dir)
    payload = json.dumps(state.to_dict(), ensure_ascii=False, indent=2)
    with _write_lock:
        fd, tmp = tempfile.mkstemp(prefix=f".{state.session_id}.", suffix=".tmp", dir=sdir)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
            os.replace(tmp, path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
    return path


def reset_fuse_state(
    session_id: str, base_dir: str | Path | None = None, now: float | None = None
) -> FuseState:
    """Close the fuse: clear trip fields, bump ``reset_count``, set ``last_reset_at``.

    Cumulative counters (cost, blocked count, stop-loss) are preserved.
    Creates the state file if it did not exist.
    """
    ts = time.time() if now is None else now
    state = load_fuse_state(session_id, base_dir) or FuseState(
        session_id=sanitize_session_id(session_id)
    )
    state.tripped = False
    state.reason = None
    state.message = None
    state.tripped_at = None
    state.reset_count += 1
    state.last_reset_at = ts
    state.updated_at = ts
    save_fuse_state(state, base_dir)
    return state


# --------------------------------------------------------------------------- #
# Summary
# --------------------------------------------------------------------------- #

TOP_TURNS_LIMIT = 5


def summarize_events(
    session_id: str, events: list[RequestEvent], fuse_state: FuseState | None = None
) -> SessionSummary:
    """Pure aggregation of ``events`` (+ optional fuse state) into a ``SessionSummary``."""
    sid = sanitize_session_id(session_id)
    summary = SessionSummary(session_id=sid, fuse_state=fuse_state)
    if events:
        stamps = [e.timestamp for e in events if e.timestamp]
        if stamps:
            summary.started_at = min(stamps)
            summary.ended_at = max(stamps)
            summary.duration_sec = max(0.0, summary.ended_at - summary.started_at)

    stop_loss_events = 0.0
    turns: list[dict] = []
    for idx, ev in enumerate(events):
        summary.alerts.extend(ev.alerts)
        if ev.blocked:
            summary.blocked_count += 1
            stop_loss_events += ev.estimated_saved_usd
            continue
        summary.request_count += 1
        u, c = ev.usage, ev.cost
        summary.total_cost_usd += c.total_cost
        summary.total_input_tokens += u.input_tokens
        summary.total_output_tokens += u.output_tokens
        summary.total_cache_read_tokens += u.cache_read_tokens
        summary.total_cache_creation_tokens += u.cache_creation_tokens
        summary.cache_savings_usd += c.cache_savings
        if any(a.kind == ALERT_CACHE_AVALANCHE for a in ev.alerts):
            summary.cache_avalanche_count += 1

        model = ev.model or "unknown"
        mb = summary.model_breakdown.setdefault(
            model,
            {
                "requests": 0,
                "cost_usd": 0.0,
                "input_tokens": 0,
                "output_tokens": 0,
                "cache_read_tokens": 0,
                "cache_creation_tokens": 0,
                "cache_savings_usd": 0.0,
            },
        )
        mb["requests"] += 1
        mb["cost_usd"] += c.total_cost
        mb["input_tokens"] += u.input_tokens
        mb["output_tokens"] += u.output_tokens
        mb["cache_read_tokens"] += u.cache_read_tokens
        mb["cache_creation_tokens"] += u.cache_creation_tokens
        mb["cache_savings_usd"] += c.cache_savings

        turns.append(
            {
                "index": idx,
                "timestamp": ev.timestamp,
                "model": model,
                "cost_usd": c.total_cost,
                "input_tokens": u.input_tokens,
                "output_tokens": u.output_tokens,
                "cache_read_tokens": u.cache_read_tokens,
                "cache_creation_tokens": u.cache_creation_tokens,
                "cache_hit_rate": u.cache_hit_ratio,
                "alerts": [a.kind for a in ev.alerts],
            }
        )

    prompt_total = (
        summary.total_input_tokens
        + summary.total_cache_read_tokens
        + summary.total_cache_creation_tokens
    )
    summary.cache_hit_rate = (
        summary.total_cache_read_tokens / prompt_total if prompt_total > 0 else 0.0
    )
    turns.sort(key=lambda t: t["cost_usd"], reverse=True)
    summary.top_turns = turns[:TOP_TURNS_LIMIT]

    summary.estimated_stop_loss_usd = stop_loss_events
    if fuse_state is not None:
        summary.blocked_count = max(summary.blocked_count, fuse_state.blocked_count)
        summary.estimated_stop_loss_usd = max(
            stop_loss_events, fuse_state.estimated_stop_loss_usd
        )
    return summary


def summarize_session(session_id: str, base_dir: str | Path | None = None) -> SessionSummary:
    """Load a session's events + fuse state and aggregate them."""
    return summarize_events(
        session_id,
        load_events(session_id, base_dir),
        load_fuse_state(session_id, base_dir),
    )


__all__ = [
    "sanitize_session_id",
    "get_fusetap_dir",
    "get_sessions_dir",
    "events_path",
    "fuse_state_path",
    "append_event",
    "iter_events",
    "load_events",
    "list_sessions",
    "get_latest_session_id",
    "load_fuse_state",
    "save_fuse_state",
    "reset_fuse_state",
    "summarize_events",
    "summarize_session",
]
