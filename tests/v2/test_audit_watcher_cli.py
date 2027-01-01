"""Wave 2 regressions, using physical transcripts, SQLite replay and real children."""

import io
import itertools
import json
import os
import signal
import sqlite3
import sys
import time
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from fusetap.breaker import CircuitBreaker
from fusetap.cli import main
from fusetap.ledger import NANO, get_fusetap_dir, load_events, summarize_events, summarize_session
from fusetap.models import FuseConfig, Provider, RequestEvent
from fusetap.pricing import PricingEngine
from fusetap.storage import SessionStore
from fusetap.watcher import (
    LogStreamParser, _format_status_line, _ingest, handle_hook_payload, parse_log_line,
    run_hook_stdin, scan_jsonl_file, watch_paths,
)


def append(path, *rows):
    with path.open("a") as log:
        for row in rows:
            print(json.dumps(row), file=log)


def usage(n, **extra):
    return dict(usage=dict(input_tokens=n), **extra)


def store(sid="s"):
    return SessionStore(get_fusetap_dir(), sid)


def hook(**kwargs):
    return handle_hook_payload(dict(session_id="s", **kwargs))


def totals(summary):
    return (summary.request_count, summary.total_input_tokens, summary.total_output_tokens,
            summary.total_cache_read_tokens, summary.total_cache_creation_tokens,
            round(summary.total_cost_usd * NANO))


def frames(path):
    for frame in path.read_text().split("\n\n"):
        data = " ".join(line[5:] for line in frame.splitlines() if line.startswith("data:"))
        if data and data.strip() != "[DONE]":
            yield json.loads(data)


# A19, A21, A22, A24/B21
@pytest.mark.parametrize("sample,expected", [
    ("anthropic_messages", (1, 1024, 40, 8192, 1024, 9969600)),
    ("gemini_stream", (1, 2048, 40, 8192, 0, 960160)),
    ("openai_responses", (1, 2048, 40, 8192, 0, 3984000)),
])
def test_golden_stream_at_every_poll_boundary(sample, expected, golden, tmp_path, drop_projection):
    from fusetap.proxy import _meter

    path = golden / f"{sample}.sse"
    provider = {"anthropic_messages": Provider.ANTHROPIC, "gemini_stream": Provider.GOOGLE,
                "openai_responses": Provider.OPENAI}[sample]
    # The proxy obtains the Gemini model from the request URL.
    event = RequestEvent(provider=provider, model="gemini-2.5-flash" if provider == Provider.GOOGLE else "")
    _meter(event, path.read_bytes() + b"\n", "", True, True, PricingEngine(load_env=False))
    assert totals(summarize_events("s", [event])) == expected
    rows = [dict(r, requestId="stream") for r in frames(path)]
    for split in range(1, len(rows) + 1):
        sid = str(split)
        path = tmp_path / f"{sid}.jsonl"
        append(path, *rows[:split])
        pairs = _ingest(path, CircuitBreaker(sid), "watch")
        drop_projection(sid)
        append(path, *rows[split:])
        pairs += _ingest(path, CircuitBreaker(sid), "watch")
        drop_projection(sid)
        assert totals(summarize_session(sid)) == expected
        assert totals(summarize_events(sid, [e for e, _ in pairs])) == expected
        assert totals(scan_jsonl_file(path, persist=False)[0]) == expected


@pytest.mark.parametrize("nested", [False, True])
def test_response_identity_survives_polling(tmp_path, drop_projection, nested):
    path = tmp_path / "poll.jsonl"
    for i, (status, n) in enumerate([("queued", 0), ("in_progress", 10), ("completed", 500),
                                     ("completed", 500), ("completed", 500)]):
        for rid in ("resp_a", "resp_b"):
            row = usage(n, id=rid, model="gpt-5", object="response", status=status)
            if nested != (i % 2 == 0):
                row = dict(type=f"response.{status}", response=row)
            append(path, dict(row, requestId=f"poll-{i}"))
        _ingest(path, CircuitBreaker("s"), "watch")
        drop_projection("s")
    assert totals(summarize_session("s")) == (2, 1000, 0, 0, 0, 1250000)


def claude(u, **extra):
    return dict(type="assistant", requestId="r", **extra,
                message=dict(id="m", model="claude-sonnet-4-5", usage=u))


@pytest.mark.parametrize("hour", [1, 3999, 10000])
def test_cache_write_premium_even_without_new_tokens(tmp_path, hour, drop_projection):
    path = tmp_path / "cache.jsonl"
    rows = [claude(dict(cache_creation_input_tokens=10000)),
            claude(dict(cache_creation_input_tokens=10000,
                        cache_creation=dict(ephemeral_1h_input_tokens=hour))),
            claude(dict(output_tokens=2))]
    for i, order in enumerate(itertools.permutations(rows)):
        sid = str(i)
        path.write_text("")
        for row in (*order, *order):
            append(path, row)
            _ingest(path, CircuitBreaker(sid), "watch")
            drop_projection(sid)
        expected = (1, 0, 2, 0, 10000, 37500000 + 2250 * hour + 30000)
        assert totals(summarize_session(sid)) == expected
        assert totals(scan_jsonl_file(path, persist=False)[0]) == expected


def test_claude_split_turns_match_in_memory(golden, tmp_path):
    path = tmp_path / "split.jsonl"
    rows = [json.loads(line) for line in (golden / "claude.jsonl").read_text().splitlines()]
    for i in range(3):
        rows[-1]["message"]["content"][0]["id"] = str(i)
        append(path, *(dict(row, requestId=str(i)) for row in rows * 2))
    for persist in (False, True):
        summary, events = scan_jsonl_file(path, persist=persist)
        assert totals(summary) == (3, 30000, 0, 0, 0, 90000000)
        assert sum(len(e.tool_calls) for e in events) == 3
        assert summary.fuse_state.tripped


# A20/B19, A26
def codex(n, sid="s", last=None, **fields):
    info = dict(total_token_usage=dict(input_tokens=n, **fields))
    if last is not None:
        info["last_token_usage"] = dict(input_tokens=last)
    return dict(type="event_msg", model="gpt-5", session_id=sid,
                payload=dict(type="token_count", info=info))


@pytest.mark.parametrize("last", [None, 10, 1000])
def test_codex_high_water_across_rotation(tmp_path, last, drop_projection):
    path = tmp_path / "codex.jsonl"
    parser = LogStreamParser()
    seen = high_water = 0
    for i, n in enumerate((10, 10, 8, 20, 5, 30, 30)):
        if i in (3, 6):
            path.rename(tmp_path / f"old-{i}")
        row = codex(n, last=last)
        if event := parser.parse_line(json.dumps(row)):
            seen += event.usage.input_tokens
        append(path, row)
        _ingest(path, CircuitBreaker("s"), "watch")
        drop_projection("s")
        high_water = max(high_water, n)
        assert seen == summarize_session("s").total_input_tokens == high_water
    assert len(load_events("s")) == 3


def test_codex_interleavings_and_pending_tools():
    for order in itertools.combinations(range(6), 3):
        parser = LogStreamParser(default_session_id="a")
        sessions = {s: iter([dict(type="function_call", name=s, session_id=s),
                              codex(n, s), codex(n + 100, s)]) for s, n in (("a", 1000), ("b", 100))}
        results = {"a": [], "b": []}
        for i in range(6):
            sid = "a" if i in order else "b"
            if e := parser.parse_line(json.dumps(next(sessions[sid]))):
                results[e.session_id].append((e.usage.input_tokens, [t.split(":")[0] for t in e.tool_calls]))
        assert results == {"a": [(1000, ["a"]), (100, [])], "b": [(100, ["b"]), (100, [])]}


def test_codex_partial_counters():
    parser = LogStreamParser()
    rows = [codex(10, output_tokens=5), codex(20), codex(20, output_tokens=8)]
    events = [e for r in rows if (e := parser.parse_line(json.dumps(r)))]
    assert [e.usage.output_tokens for e in events] == [5, 0, 3]


# A25/B26, A23, B22, B5
def test_status_is_independent_of_batch(golden, tmp_path):
    path = tmp_path / "status.jsonl"
    out = io.StringIO()
    watch_paths(golden / "codex.jsonl", session_id="batch", status_stream=out)
    lines = []
    for line in (golden / "codex.jsonl").read_text().splitlines():
        append(path, json.loads(line))
        br = CircuitBreaker("s")
        (ev, d), = _ingest(path, br, "watch")
        lines.append(_format_status_line(ev, d, br))
    for output in (lines, out.getvalue().splitlines()):
        assert [line.split("total $")[1].split(")")[0] for line in output] == ["0.0300", "0.0600", "0.0900"]


@pytest.mark.parametrize("bad", [10**80, 10**400, 10**16], ids=["tokens", "float", "ledger"])
@pytest.mark.parametrize("position", range(3))
def test_invalid_amount_isolated(tmp_path, bad, position):
    path = tmp_path / "bad.jsonl"
    rows = [usage(500, model="gpt-5")] * 2
    rows.insert(position, usage(bad, model="gpt-5"))
    append(path, *rows)
    for persist in (False, True):
        with pytest.warns(UserWarning, match="transcript"):
            summary, _ = scan_jsonl_file(path, session_id="s", persist=persist)
        assert totals(summary) == (2, 1000, 0, 0, 0, 1250000)
    assert not _ingest(path, CircuitBreaker("s"), "watch")
    assert next(iter(store().read()["cursors"].values()))["offset"] == path.stat().st_size


@pytest.mark.parametrize("status", ["unknown", {}, [1], float("inf"), -1, True])
def test_claude_metadata_does_not_stall(tmp_path, status):
    path = tmp_path / "meta.jsonl"
    append(path, usage(10), claude(dict(input_tokens=7), status_code=status), usage(20))
    for _ in range(2):
        summary, _ = scan_jsonl_file(path, session_id="s")
        assert summary.total_input_tokens == 37
    assert load_events("s")[1].status_code == 200


@pytest.mark.parametrize("value", ["NaN", "-inf", float("inf"), float("nan"), "1e999", 10**400])
def test_strict_export(tmp_path, cli, value):
    path = tmp_path / "metadata.jsonl"
    append(path, usage(1, timestamp=value, latency_ms=value), usage(2, duration_ms=value))
    watch_paths(path, session_id="s")
    result = cli("export", "s")
    assert result.returncode == 0, result.stderr
    rows = [json.loads(line, parse_constant=pytest.fail) for line in result.stdout.splitlines()]
    assert [r["observation"]["latency_ms"] for r in rows] == [0, 0]


def test_invalid_floats_rejected_at_storage_boundary():
    br = CircuitBreaker("s")
    for invalid in (float("inf"), float("-inf"), float("nan")):
        with pytest.raises(ValueError):
            br.record_event(RequestEvent(latency_ms=invalid))
        assert store().read()["sequence"] == 0


# B12–B17
@pytest.mark.parametrize("limit,mode", [(3, "mixed"), (6, "mixed"), (0, "mixed"),
                                         (3, "success"), (3, "progress")])
def test_hook_action_result_pairs(limit, mode, drop_projection):
    config = FuseConfig(max_loop=limit)
    for i, action in enumerate("ABABABAB", 1):
        fields = dict(session_id="s", tool_use_id=str(i))
        pre = dict(fields, hook_event_name="PreToolUse", tool_name=action)
        assert handle_hook_payload(pre, config=config)["continue"]
        drop_projection("s")
        post = dict(fields, hook_event_name="PostToolUse", tool_response={"output": "ok"})
        if action == "B" and mode != "success":
            failures = 20-i if mode == "progress" else 12
            post.update(hook_event_name="PostToolUseFailure", error=f"{failures} failed")
        tripped = mode == "mixed" and limit and i == max(4, limit)
        for _ in range(2):
            result = handle_hook_payload(post, config=config)
            assert result["continue"] == (not tripped)
        if tripped:
            assert result["fusetap"]["reason"] == "loop_detected"
            break


@pytest.mark.parametrize("field", ["stderr", "content", "output", "failures"])
def test_failure_evidence(field):
    for i, n in enumerate([12, 6, 1, 1, 1]):
        result = hook(hook_event_name="PostToolUseFailure", tool_name="Bash",
                      tool_use_id=str(i), tool_response={field: f"{n} failed"})
        assert result["continue"] == (i < 4)


@pytest.mark.parametrize("key", ["contents", "input", "messages", "prompt"])
def test_wrapped_fingerprints(key):
    body = {"model": "gemini-2.5-flash", key: [{"role": "user", "parts": [{"text": "hi"}]}]}
    br = CircuitBreaker("s")
    signatures = set()
    for i, row in enumerate([body, dict(request=body), dict(request_body=body),
                             dict(request=dict(body=body)), dict(body=body)]):
        ev = parse_log_line(json.dumps(dict(row, usageMetadata=dict(promptTokenCount=10))))
        signatures.add(ev.request_fingerprint)
        br.record_event(ev, persist=False)
        assert br.tripped == (i >= 2)
    assert len(signatures) == 1


@pytest.mark.parametrize("key", ["sessionId", "session_id", "conversation_id", "conversationId"])
def test_exact_ids_across_hook_watch_and_export(tmp_path, cli, key):
    path = tmp_path / "sessions.jsonl"
    ids = ["s", " s ", " 项目/分支 "]
    for n, sid in enumerate(ids, 1):
        result = handle_hook_payload({key: sid, "tool_name": "Read"}, config=FuseConfig(max_loop=2))
        assert result["continue"] and result["fusetap"]["session_id"] == sid
        append(path, usage(n, **{key: sid}))
    watch_paths(path)
    for n, sid in enumerate(ids, 1):
        assert summarize_session(sid).total_input_tokens == n
        result = cli("export", sid)
        assert result.returncode == 0
        assert {json.loads(line)["session_id"] for line in result.stdout.splitlines()} == {sid}


@pytest.mark.parametrize("override", [False, True])
def test_hook_session_filter(tmp_path, override):
    path = tmp_path / "mixed.jsonl"
    for n, sid in enumerate(("a", " b "), 1):
        append(path, dict(type="session_meta", payload=dict(id=sid)),
               dict(type="function_call", name=str(n)), usage(n * 10, error=str(n)))
    for n, sid in enumerate(("a", " b "), 1):
        for _ in range(2):
            dest = "ledger-" + sid if override else None
            handle_hook_payload(dict(session_id=sid, transcript_path=str(path), hook_event_name="Stop"),
                                session_id=dest)
        ev, = load_events(dest or sid)
        assert ev.usage.input_tokens == n * 10 and ev.tool_calls[0].startswith(f"{n}:")
        assert ev.error_signature


@pytest.mark.parametrize("order", ["together", "watch_first", "hook_first"])
@pytest.mark.parametrize("with_usage", [True, False])
def test_hook_transcript_correlation(order, with_usage, golden, tmp_path, drop_projection):
    path = tmp_path / "session.jsonl"
    payload = dict(session_id="sample", tool_name="Read", tool_input={}, tool_use_id="t",
                   transcript_path=str(path), model="claude-sonnet-4-5")
    if with_usage:
        payload.update(usage(10000))
    config = FuseConfig(max_loop=2, max_cost=.05)

    def attempt():
        result = handle_hook_payload(payload, config=config)
        assert result["continue"], result
        drop_projection("sample")

    if order == "hook_first":
        attempt()
    path.write_bytes((golden / "claude.jsonl").read_bytes())
    if order == "watch_first":
        watch_paths(path, config=config)
    attempt()
    attempt()
    summary = summarize_session("sample")
    assert totals(summary) == (1, 10000, 0, 0, 0, 30000000)
    assert sum(len(e.tool_calls) for e in load_events("sample")) == 1
    # A different call ID is a real attempt even with identical arguments.
    assert not handle_hook_payload(dict(payload, tool_use_id="new"), config=config)["continue"]


# A27/B20, B18, B28
@pytest.mark.parametrize("rebuild", [False, True])
def test_reset_discards_only_detector_evidence(tmp_path, rebuild, drop_projection):
    path = tmp_path / "reset.jsonl"
    br = CircuitBreaker("s", FuseConfig(max_loop=2))
    warm = dict(model="gpt-5", system="old", usage=dict(input_tokens=5000, cached_input_tokens=4096))
    call = dict(type="function_call", name="read", arguments="{}")
    error = dict(type="function_call_output", is_error=True, output="bad")
    append(path, codex(1000), warm, call, error)
    _ingest(path, br, "watch")
    br.reset()
    if rebuild:
        drop_projection("s")
    append(path, usage(5000, model="gpt-5", system="new"), call, codex(1010))
    events = [e for e, _ in _ingest(path, br, "watch")]
    assert len(events) == 2 and events[-1].usage.input_tokens == 10
    assert not events[0].error_signature and not events[0].tool_calls
    assert br.loop_detector.streaks["tool_calls"] == 1 and not br.tripped
    assert not br.state.cache_cause and not summarize_session("s").wasted_tokens


@pytest.mark.parametrize("between", [b"", b'{"u', None])
@pytest.mark.parametrize("new", [20, 2000])
def test_truncation_and_regrowth(tmp_path, between, new, drop_projection):
    path = tmp_path / "rewrite.jsonl"
    append(path, usage(10))
    watch_paths(path, session_id="s")
    if between is not None:
        path.write_bytes(between)
        watch_paths(path, session_id="s")
        drop_projection("s")
    path.write_text(json.dumps(usage(new)) + "\n")
    for _ in range(2):
        assert watch_paths(path, session_id="s").total_input_tokens == 10 + new


@pytest.mark.parametrize("stage", ["stat", "open", "ingest"])
def test_follow_rotation(tmp_path, monkeypatch, stage):
    from fusetap import watcher

    paths = [tmp_path / f"{sid}.jsonl" for sid in ("a", "b")]
    for p in paths:
        append(p, usage(10, session_id=p.stem))
    monkeypatch.setattr(watcher, "_discover_jsonl_files", lambda _: paths)
    owner, name = (watcher, "_ingest") if stage == "ingest" else (Path, stage)
    original = getattr(owner, name)
    missed = []

    def rotate(p, *args, **kwargs):
        if p == paths[0] and not missed:
            missed.append(p)
            raise FileNotFoundError(p)
        return original(p, *args, **kwargs)

    monkeypatch.setattr(owner, name, rotate)
    stop = Mock()
    stop.wait.side_effect = [False, True]
    order = []
    summary = watch_paths(paths, follow=True, stop_event=stop, on_event=lambda e, _: order.append(e.session_id))
    assert stop.wait.call_count == 2 and order == ["b", "a"] and summary.total_input_tokens == 20


# B23, B25, B30
@pytest.mark.parametrize("raw", [b"", b"{", b"[]", b"null", b"false", b"\xff",
                                 b"[" * 10000 + b"]" * 10000])
def test_hook_stdin_contract(monkeypatch, capsys, raw):
    stream = io.TextIOWrapper(io.BytesIO(raw), encoding="utf8", errors="strict")
    monkeypatch.setattr(sys, "stdin", stream)
    assert main(["hook"]) == 0
    assert json.loads(capsys.readouterr().out)["decision"] == "allow"


@pytest.mark.parametrize("code", [0, 17, -signal.SIGTERM])
@pytest.mark.parametrize("failure", ["report", "receipt", "log"])
def test_run_preserves_child_outcome(code, failure, capsys):
    child = f"raise SystemExit({code})" if code >= 0 else f"import os; os.kill(os.getpid(), {-code})"
    with patch("fusetap.proxy.FuseTapProxyServer") as server, patch("os.kill") as kill, \
            patch("signal.signal"), patch("fusetap.cli.summarize_session") as report, \
            patch("fusetap.cli.render_receipt") as receipt:
        proxy = server.return_value.__enter__.return_value
        proxy.url = "http://127.0.0.1"
        if failure == "log":
            proxy.log.side_effect = [None, OSError("report failed")]
        else:
            (report if failure == "report" else receipt).side_effect = sqlite3.DatabaseError("report failed")
        assert main(["run", "--", sys.executable, "-c", child]) == code
        if code < 0:
            kill.assert_called_once_with(os.getpid(), -code)
        assert "report failed" in capsys.readouterr().err


@pytest.mark.parametrize("code", [0, 17, -signal.SIGTERM])
def test_run_cleans_private_group(code, tmp_path, cli):
    marker = tmp_path / "orphan"
    child = f"""
import os, signal, time
if os.fork() == 0:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    time.sleep(.35)
    open({str(marker)!r}, 'w').close()
    os._exit(0)
if {code} < 0:
    os.kill(os.getpid(), {-code})
os._exit({code})
"""
    result = cli("run", "--", sys.executable, "-c", child)
    assert result.returncode == code, result.stderr
    time.sleep(.4)
    assert not marker.exists()


def test_late_cache_split_after_billed_hook(tmp_path, drop_projection):
    path = tmp_path / "calls.jsonl"
    args = dict(tool_name="read", tool_input={}, tool_use_id="t", model="gpt-5",
                transcript_path=str(path), usage=dict(input_tokens=10000))
    assert hook(**args)["continue"]
    call = dict(type="function_call", name="read", arguments="{}", call_id="t")
    row = dict(id="resp_1", object="response", model="gpt-5", status="completed",
               output=[call], usage=dict(input_tokens=10000, input_tokens_details=dict(cached_tokens=9000)))
    append(path, row)
    for _ in range(2):
        drop_projection("s")
        assert hook(**args)["continue"]
        assert totals(summarize_session("s")) == (1, 1000, 0, 9000, 0, 2375000)
        assert store().read()["confirmed"] == 2375000
    with pytest.raises(ValueError):
        store().record("usage_observed", "unbacked", -1)


def test_correlated_hooks_match_by_id_across_turns(tmp_path, drop_projection):
    path = tmp_path / "calls.jsonl"
    row = claude(dict(input_tokens=123))
    row["message"]["content"] = [dict(type="tool_use", name="read", id=cid, input={})
                                 for cid in ("x", "y")]
    append(path, row, usage(30))
    for cid in ("y", "x", "y"):
        args = dict(tool_name="read", tool_input={}, tool_use_id=cid, transcript_path=str(path),
                    model="claude-sonnet-4-5", usage=dict(input_tokens=123))
        for phase in ("PreToolUse", "PostToolUse"):
            assert hook(**args, hook_event_name=phase)["continue"]
            drop_projection("s")
    assert summarize_session("s").total_input_tokens == 153


@pytest.mark.parametrize("sample,budget", [("gemini_stream", .002), ("openai_responses", .006)])
def test_incomplete_usage_does_not_latch_a_false_trip(sample, budget, golden, tmp_path):
    path = tmp_path / "stream.jsonl"
    rows = list(frames(golden / f"{sample}.sse"))
    if sample == "openai_responses":
        rows[0]["response"]["usage"] = dict(input_tokens=10240)
    for row in rows:
        append(path, dict(row, request_id="stream"))
        br = CircuitBreaker("s", FuseConfig(max_cost=budget))
        _ingest(path, br, "watch")
        assert not br.tripped
    assert 0 < br.total_cost < budget


def test_native_anthropic_without_outer_request_id(golden, tmp_path, drop_projection):
    path = tmp_path / "anthropic.jsonl"
    for row in frames(golden / "anthropic_messages.sse"):
        append(path, row)
        _ingest(path, CircuitBreaker("s"), "watch")
        drop_projection("s")
    assert totals(summarize_session("s")) == (1, 1024, 40, 8192, 1024, 9969600)


def test_response_cache_only_update(tmp_path):
    path = tmp_path / "response.jsonl"
    row = dict(id="resp_1", object="response", model="gpt-5")
    append(path, usage(1000, **row),
           dict(row, usage=dict(input_tokens_details=dict(cached_tokens=600))))
    assert totals(watch_paths(path, session_id="s")) == (1, 400, 0, 600, 0, 575000)


def test_independent_provider_turns_interleaved(tmp_path):
    path = tmp_path / "cross.jsonl"
    rows = [
        dict(type="message_start", message=dict(id="m", model="claude-sonnet-4-5",
                                                usage=dict(input_tokens=500, output_tokens=1))),
        dict(modelVersion="gemini-2.5-flash", usageMetadata=dict(promptTokenCount=500)),
        dict(type="message_delta", usage=dict(output_tokens=10, cache_creation_input_tokens=5)),
        dict(usageMetadata=dict(promptTokenCount=500, cachedContentTokenCount=300)),
    ]
    append(path, *(dict(row, requestId="shared") for row in rows))
    expected = (2, 700, 10, 300, 5, 1737750)
    assert totals(watch_paths(path, session_id="s")) == expected


def test_codex_explicit_new_generation_and_reset(tmp_path, drop_projection):
    path = tmp_path / "generations.jsonl"
    for i, (generation, n) in enumerate([("a", 10), ("a", 8), ("b", 3), ("a", 10), ("b", 5)]):
        row = codex(n)
        row["payload"]["info"]["counter_generation"] = generation
        append(path, row)
        _ingest(path, CircuitBreaker("s"), "watch")
        if i == 2:
            path.rename(tmp_path / "old")
        drop_projection("s")
    assert summarize_session("s").total_input_tokens == 15
    parser = LogStreamParser()
    for _ in range(2):
        assert parser.parse_line(json.dumps(codex(10))).usage.input_tokens == 10
        parser.reset()


def test_oversized_codex_does_not_poison_baseline(tmp_path):
    path = tmp_path / "codex.jsonl"
    append(path, codex(10), codex(10**80), codex(12))
    with pytest.warns(UserWarning, match="transcript"):
        watch_paths(path)
    assert [e.usage.input_tokens for e in load_events("s")] == [10, 2]


@pytest.mark.parametrize("extra", [-1, 0, 1])
def test_hook_bounded_utf8_read(monkeypatch, extra):
    limit = 256
    monkeypatch.setattr("fusetap.watcher._MAX_HOOK_BYTES", limit)
    payload = json.dumps(dict(session_id="项目", tool_name="Read"), ensure_ascii=False).encode()
    stream = io.BytesIO(payload.ljust(limit + extra))
    out = io.StringIO()
    assert run_hook_stdin(stdin=stream, stdout=out) == 0
    result = json.loads(out.getvalue())
    assert result["decision"] == "allow"
    assert result["fusetap"]["session_id"] == ("项目" if extra <= 0 else "hook")


def test_hook_read_failure():
    stream = io.StringIO()
    stream.close()
    out = io.StringIO()
    assert run_hook_stdin(stdin=stream, stdout=out) == 0
    assert json.loads(out.getvalue())["decision"] == "allow"


@pytest.mark.parametrize("sample,expected", [
    ("anthropic_messages", (1, 1024, 40, 8192, 1024, 9969600)),
    ("gemini_stream", (1, 2048, 40, 8192, 0, 960160)),
])
def test_stateful_parser_stream_equivalence(golden, sample, expected):
    parser = LogStreamParser()
    rows = [dict(r, requestId="r") for r in frames(golden / f"{sample}.sse")]
    for _ in range(2):
        events = [e for row in rows if (e := parser.parse_line(json.dumps(row)))]
        assert totals(summarize_events("s", events)) == expected
        parser.reset()


def test_hook_matches_split_codex_call(tmp_path, drop_projection):
    path = tmp_path / "codex.jsonl"
    append(path, dict(type="response_item", payload=dict(
        type="function_call", name="read", arguments="{}", call_id="call")))
    watch_paths(path, session_id="s")
    drop_projection("s")
    append(path, codex(500))
    for _ in range(2):
        result = handle_hook_payload(dict(session_id="s", model="gpt-5", tool_name="read",
            tool_input={}, call_id="call", transcript_path=str(path), usage=dict(input_tokens=500)),
            config=FuseConfig(max_loop=2))
        assert result["continue"]
    assert summarize_session("s").total_input_tokens == 500


def test_regrowth_with_common_tail(tmp_path):
    path = tmp_path / "replace.jsonl"
    for n in (10, 20):
        path.write_text(json.dumps(usage(n, padding="x" * 5000)) + "\n")
        watch_paths(path, session_id="s")
    assert summarize_session("s").total_input_tokens == 30


def test_correlated_action_result_cycle(tmp_path):
    path = tmp_path / "tools.jsonl"
    for i, name in enumerate("ABAB"):
        row = claude(dict(input_tokens=50))
        row["requestId"] = str(i)
        row["message"]["content"] = [dict(type="tool_use", id=str(i), name=name, input={})]
        append(path, row)
        args = dict(tool_name=name, tool_input={}, tool_use_id=str(i), transcript_path=str(path))
        assert hook(**args)["continue"]
        result = hook(**args, hook_event_name="PostToolUseFailure" if name == "B" else "PostToolUse",
                      error="12 failed" if name == "B" else "")
        assert result["continue"] == (i < 3)


def test_follow_rediscovers_session_after_in_place_rewrite(tmp_path):
    path = tmp_path / "sessions.jsonl"
    append(path, usage(10, session_id="first"))

    def replace(_):
        if stop.wait.call_count == 1:
            path.write_text(json.dumps(usage(2000, session_id="second")) + "\n")
            return False
        return True

    stop = Mock()
    stop.wait.side_effect = replace
    watch_paths(path, follow=True, stop_event=stop)
    assert summarize_session("first").total_input_tokens == 10
    assert summarize_session("second").total_input_tokens == 2000


def test_follow_does_not_suppress_callback_failures(tmp_path):
    path = tmp_path / "a.jsonl"
    append(path, usage(1))
    with pytest.raises(FileNotFoundError, match="callback"):
        watch_paths(path, follow=True, stop_event=Mock(),
                    on_event=Mock(side_effect=FileNotFoundError("callback")))


def test_equal_cost_cache_transfer(tmp_path):
    path = tmp_path / "transfer.jsonl"
    engine = PricingEngine(load_env=False, overrides={"gpt-5": dict(input=1, cache_read=1)})
    row = dict(id="resp_test", object="response", model="gpt-5")
    append(path, usage(100, **row),
           dict(row, usage=dict(input_tokens=100, input_tokens_details=dict(cached_tokens=80))))
    summary, _ = scan_jsonl_file(path, breaker=CircuitBreaker("s", engine=engine))
    assert totals(summary) == (1, 20, 0, 80, 0, 100000)


@pytest.mark.parametrize("new_output", [0, 5])
def test_from_end_never_refunds_skipped_usage(tmp_path, drop_projection, new_output):
    path = tmp_path / "existing.jsonl"
    br = CircuitBreaker("s")
    row = dict(id="resp_old", object="response", model="gpt-5")
    append(path, usage(1000, **row))
    assert not _ingest(path, br, "watch", baseline=True)
    drop_projection("s")
    update = dict(row, usage=dict(input_tokens=1000, cached_input_tokens=900, output_tokens=new_output))
    append(path, update, usage(20, model="gpt-5"))
    _ingest(path, br, "watch")
    append(path, update)
    assert not _ingest(path, br, "watch")
    assert totals(summarize_session("s")) == (1 + bool(new_output), 20, new_output, 0, 0,
                                              25000 + 10000 * new_output)


def test_hook_without_id_keeps_same_poll_matching(golden):
    payload = dict(session_id="sample", tool_name="Read", tool_input={},
                   transcript_path=str(golden / "claude.jsonl"))
    assert handle_hook_payload(payload, config=FuseConfig(max_loop=2))["continue"]
    assert sum(len(e.tool_calls) for e in load_events("sample")) == 1


def test_late_correction_after_reset_is_billing_only(tmp_path, drop_projection):
    path = tmp_path / "late.jsonl"
    row = dict(id="resp_test", object="response", model="gpt-5")
    append(path, usage(1000, **row))
    br = CircuitBreaker("s")
    _ingest(path, br, "watch")
    br.reset()
    append(path, dict(row, usage=dict(input_tokens=1000, cached_input_tokens=800)))
    _ingest(path, br, "watch")
    drop_projection("s")
    restored = CircuitBreaker.from_ledger("s")
    assert totals(summarize_session("s")) == (1, 200, 0, 800, 0, 350000)
    assert restored.window_cost() == (0, 0)
    assert restored.estimate_next_cost() == 0
