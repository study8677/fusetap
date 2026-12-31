"""Ledger views over the session journal."""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import uuid
import warnings
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from typing import Iterable

from .storage import SessionStore
from .models import (
    ALERT_CACHE_AVALANCHE,
    FuseState,
    RequestEvent,
    SessionSummary,
)

DEFAULT_SESSION_ID = "default"
_MAX_ID_LEN = 128
_UNSAFE_RE = re.compile(r"[^A-Za-z0-9._-]+")

NANO = 10**9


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


def events_path(session_id, base_dir=None):
    internal = hashlib.sha256(session_id.encode()).hexdigest()
    db = get_sessions_dir(base_dir) / internal / "state.db"
    legacy = db.with_name("events.jsonl")
    return legacy if not db.is_file() and legacy.is_file() else db


def fuse_state_path(session_id, base_dir=None):
    """The live projection shares the event database. Never unlink it to rebuild."""
    path = events_path(session_id, base_dir)
    return path if path.suffix == ".db" else path.with_name("state.json")


def append_event(event: RequestEvent, base_dir=None):
    event.session_id = event.session_id or DEFAULT_SESSION_ID
    store = SessionStore(get_fusetap_dir(base_dir), event.session_id)
    with store._locked() as (db, state):
        kind = "request_blocked" if event.blocked else "usage_observed"
        store._commit(db, state, kind, uuid.uuid4().hex, round(event.cost.total_cost * NANO),
                      observation=event.to_dict())
    return events_path(event.session_id, base_dir)


def iter_events(session_id, base_dir=None) -> Iterable[RequestEvent]:
    if events_path(session_id, base_dir).is_file():
        store = SessionStore(get_fusetap_dir(base_dir), session_id)
        for data in store.view()[1]:
            yield RequestEvent.from_dict(data)


def load_events(session_id, base_dir=None):
    return list(iter_events(session_id, base_dir))


def _session_id(directory, strict=False):
    db_path = directory / "state.db"
    if db_path.is_file():
        with closing(sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True)) as db:
            if db.execute("PRAGMA user_version").fetchone()[0]:
                row = db.execute("SELECT session_id FROM session WHERE sequence > 0").fetchone()
                return row[0] if row else None
            if strict:
                raise ValueError(f"Invalid or uninitialized session database: {db_path}")
            return None
    legacy = directory / "events.jsonl"
    if legacy.is_file():
        with legacy.open("rb") as log:
            for line in log:
                try:
                    return json.loads(line)["session_id"]
                except (ValueError, TypeError, KeyError):
                    continue


def list_sessions(base_dir=None, *, strict=False):
    latest = {}
    root = get_sessions_dir(base_dir).absolute()
    if not root.exists():
        return []
    for directory in root.iterdir():
        if not directory.is_dir():
            continue
        try:
            sid = _session_id(directory, strict)
            if isinstance(sid, str) and directory.name == hashlib.sha256(sid.encode()).hexdigest():
                latest[sid] = events_path(sid, base_dir).stat().st_mtime_ns
                # Active sessions may have committed frames awaiting checkpoint.
                try:
                    wal = (directory / "state.db-wal").stat()
                except FileNotFoundError:
                    continue
                if wal.st_size:
                    latest[sid] = max(latest[sid], wal.st_mtime_ns)
        except (OSError, sqlite3.DatabaseError) as exc:
            if strict:
                raise RuntimeError(f"Cannot read session {directory}: {exc}") from exc
            warnings.warn(f"cannot read session {directory}: {exc}")
    return sorted(latest, key=latest.get, reverse=True)


def get_latest_session_id(base_dir: str | Path | None = None) -> str | None:
    """Most recently modified session ID, or None if there are no sessions."""
    sessions = list_sessions(base_dir)
    return sessions[0] if sessions else None


# --------------------------------------------------------------------------- #
# Fuse state
# --------------------------------------------------------------------------- #


def projected_state(data):
    state = FuseState.from_dict(data.get("projection", {}).get("fuse", {}))
    state.session_id = data["session_id"]
    state.total_cost_usd = data["confirmed"] / NANO
    state.in_flight_usd = sum(data["reserved"].values()) / NANO
    state.unsettled_risk_usd = sum(data["unsettled"].values()) / NANO
    state.tripped = data["tripped"]
    state.blocked_count = data["blocks"]
    state.reset_count = data["resets"]
    return state


def load_fuse_state(session_id, base_dir=None):
    if events_path(session_id, base_dir).exists():
        return projected_state(SessionStore(get_fusetap_dir(base_dir), session_id).read())


def save_fuse_state(state, base_dir=None):
    """Persist a fuse update in the session event stream."""
    store = SessionStore(get_fusetap_dir(base_dir), state.session_id)
    with store._locked() as (db, data):
        if not data["tripped"] or state.tripped:
            projection = dict(data.get("projection", {}), fuse=state.to_dict())
            store._commit(db, data, "state", uuid.uuid4().hex, 0, projection=projection)
    return store.db_path


def reset_fuse_state(session_id, base_dir=None, now=None):
    from .breaker import CircuitBreaker
    if not events_path(session_id, base_dir).is_file():
        raise FileNotFoundError(session_id)
    return CircuitBreaker(session_id, base_dir=base_dir).reset(now)


TOP_TURNS_LIMIT = 5


def _logical_turns(events):
    """Fold billed deltas without mutating ledger observations or repricing."""
    turns = []
    positions = {}
    for ev in events:
        if not ev.logical_id or ev.metering_status != "COMPLETE":
            turns.append(ev)
            continue
        if ev.logical_id not in positions:
            positions[ev.logical_id] = len(turns)
            turns.append(ev)
            continue
        index = positions[ev.logical_id]
        prior = turns[index]
        nanos = round(prior.cost.total_cost * NANO) + round(ev.cost.total_cost * NANO)
        cost = replace(prior.cost, total_cost=nanos / NANO,
                       cache_savings=prior.cost.cache_savings + ev.cost.cache_savings)
        turns[index] = replace(prior, cost=cost, usage=prior.usage + ev.usage,
                               prefix_diff=prior.prefix_diff or ev.prefix_diff,
                               alerts=prior.alerts + ev.alerts)
    return turns


def summarize_events(
    session_id: str, events: list[RequestEvent], fuse_state: FuseState | None = None
) -> SessionSummary:
    """Pure aggregation of ``events`` (+ optional fuse state) into a ``SessionSummary``."""
    sid = session_id
    summary = SessionSummary(session_id=sid, fuse_state=fuse_state)
    if events:
        stamps = [e.timestamp for e in events if e.timestamp]
        if stamps:
            summary.started_at = min(stamps)
            summary.ended_at = max(stamps)
            summary.duration_sec = max(0.0, summary.ended_at - summary.started_at)

    confirmed = 0
    stop_loss_events = 0.0
    counts = summary.counts
    def count(key):
        counts[key] = counts.get(key, 0) + 1
    turns: list[dict] = []
    for idx, ev in enumerate(_logical_turns(events)):
        summary.alerts.extend(ev.alerts)
        if ev.blocked:
            summary.blocked_count += 1
            stop_loss_events += ev.estimated_saved_usd
            continue
        if ev.metering_status == "NOT_APPLICABLE":
            if ev.status_code >= 400:
                count("model_error")
            elif ev.tool_phase == "finish":
                count("tool_failed" if ev.error_signature else "tool_succeeded")
            else:
                count("tool_started")
            continue
        if ev.metering_status != "COMPLETE":
            count("model_partial")
            continue
        count("model_error" if ev.status_code >= 400 else "model_complete")
        if ev.cost.fallback:
            count("fallback_price")
        if ev.status_code < 400 and ev.metering_status == "COMPLETE":
            summary.request_count += 1
        if ev.prefix_diff:
            summary.prefix_diffs.append(dict(ev.prefix_diff, turn=idx + 1, model=ev.model))
            summary.wasted_tokens += ev.prefix_diff["wasted_tokens"]
            summary.wasted_usd += ev.prefix_diff["wasted_usd"]
        u, c = ev.usage, ev.cost
        confirmed += round(c.total_cost * NANO)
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

    summary.total_cost_usd = confirmed / NANO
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
    if not events_path(session_id, base_dir).is_file():
        return SessionSummary(session_id=session_id)
    state, rows = SessionStore(get_fusetap_dir(base_dir), session_id).view(diagnostics=True)
    events = [RequestEvent.from_dict(row) for row in rows]
    summary = summarize_events(session_id, events, projected_state(state))
    # Monetary events can be committed without a model observation.
    summary.total_cost_usd = state["confirmed"] / NANO
    summary.storage = state["storage"]
    return summary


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
