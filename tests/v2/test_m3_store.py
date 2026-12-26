import json

import pytest

from fusetap.breaker import CircuitBreaker
from fusetap.ledger import fuse_state_path, load_events, summarize_session
from fusetap.models import RequestEvent
from fusetap.storage import SessionStore
from fusetap.watcher import watch_paths


def test_unreserved(tmp_path):
    store = SessionStore(tmp_path, "session")
    store.record("request_interrupted", "e", 10, request_id="unknown")
    assert store.read()["unsettled"] == {"unknown": 10}


def test_missing_event():
    br = CircuitBreaker("sample")
    br.record_event(RequestEvent(request_id="never", metering_status="MISSING"))
    assert len(load_events("sample")) == 1


def test_lost_journal_unchanged(tmp_path):
    store = SessionStore(tmp_path, "session")
    store.record("usage_observed", "e", 10)
    path = store.path / "events.jsonl"
    fragment = path.read_bytes()[:35]
    path.write_bytes(fragment)
    with pytest.warns(UserWarning), pytest.raises(ValueError, match="journal lost"):
        store.read()
    assert path.read_bytes() == fragment


def test_claude_increment(tmp_path, golden):
    path = tmp_path / "claude.jsonl"
    rows = [json.loads(line) for line in (golden / "claude.jsonl").read_text().splitlines()]
    for index, n in enumerate([5, 500, 10, 500]):
        row = rows[index % 2]
        row["message"]["usage"]["output_tokens"] = n
        with path.open("a") as log:
            log.write(json.dumps(row) + "\n")
        watch_paths(path, session_id="sample")
        fuse_state_path("sample").unlink()
    summary = summarize_session("sample")
    assert (summary.total_input_tokens, summary.total_output_tokens) == (10000, 500)
    assert sum(len(e.tool_calls) for e in load_events("sample")) == 1


def test_watch_error(tmp_path):
    path = tmp_path / "error.jsonl"
    path.write_text('{"type":"event_msg","payload":{"type":"error","message":"bad"}}\n')
    watch_paths(path, session_id="sample")
    assert load_events("sample")[0].endpoint == "codex:error"
    assert summarize_session("sample").counts == {"model_error": 1}


def test_claude_increment_is_one_request(tmp_path, golden):
    path = tmp_path / "claude.jsonl"
    row = json.loads((golden / "claude.jsonl").read_text().splitlines()[0])
    with path.open("w") as log:
        for n in [5, 10, 15, 500]:
            row["message"]["usage"]["output_tokens"] = n
            log.write(json.dumps(row) + "\n")
    watch_paths(path, session_id="sample")
    summary = summarize_session("sample")
    assert not summary.fuse_state.tripped
    assert summary.request_count == summary.counts["model_complete"] == 1
    assert summary.total_output_tokens == 500


def test_claude_legacy_checkpoint(tmp_path, golden):
    from fusetap.storage import _pack, _unpack

    path = tmp_path / "claude.jsonl"
    row = json.loads((golden / "claude.jsonl").read_text().splitlines()[0])
    row["message"]["usage"]["output_tokens"] = 5
    path.write_text(json.dumps(row) + "\n")
    watch_paths(path, session_id="sample")
    snapshot = fuse_state_path("sample")
    journal = snapshot.with_name("events.jsonl")
    entry = _unpack(journal.read_bytes())
    entry["blocks"] = {"charged": True, "tools": []}
    entry["observation"].pop("logical_id")
    journal.write_bytes(_pack(entry) + b"\n")
    state = _unpack(snapshot.read_bytes())
    state.pop("logical_version", None)
    state["logical"][entry["logical"]] = entry["blocks"]
    state.update(offset=journal.stat().st_size, mtime=journal.stat().st_mtime_ns)
    snapshot.write_bytes(_pack(state))

    row["message"]["usage"]["output_tokens"] = 500
    with path.open("a") as log:
        log.write(json.dumps(row) + "\n")
    watch_paths(path, session_id="sample")
    summary = summarize_session("sample")
    assert (summary.request_count, summary.total_output_tokens) == (1, 500)
