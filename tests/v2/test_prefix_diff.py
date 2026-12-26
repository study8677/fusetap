import json

import pytest

from fusetap.ledger import events_path, load_events, summarize_session
from fusetap.models import Provider, RequestEvent, SessionSummary, UsageRecord
from fusetap.prefix import MAX_BASELINES, PrefixMonitor
from fusetap.pricing import PricingEngine
from fusetap.receipt import render_receipt, render_status
from fusetap.watcher import LogStreamParser, watch_paths


def turn(read, model="gpt-5", **kwargs):
    return RequestEvent(model=model, usage=UsageRecord(input_tokens=3000, cache_read_tokens=read),
                        **kwargs)


def test_combined_changes_attributed_once(tmp_path, drop_projection):
    path = tmp_path / "requests.jsonl"
    history = [{"role": "user", "content": "PRIVATE"}, {"role": "assistant", "content": "one"}]
    body = {"model": "gpt-5", "messages": history,
            "tools": [{"function": {"name": "read", "parameters": {"id": "PRIVATE"}}},
                      {"function": {"name": "write"}}],
            "instructions": [{"text": "stable"}, {"text": "x" * 80 + "PRIVATE"}]}

    def ingest(read, total):
        data = {"session_id": "s", "request": {"body": body}, "response": {
            "usage": {"input_tokens": total, "input_tokens_details": {"cached_tokens": read}}}}
        with path.open("a") as log:
            log.write(json.dumps(data) + "\n")
        watch_paths(path)
        drop_projection("s")

    ingest(9000, 10000)
    body["instructions"][1]["text"] = "x" * 80 + "changed"
    history[1]["role"] = "tool"
    body["tools"][0]["function"]["parameters"]["id"] = "updated"
    body["tools"][1]["function"]["name"] = "edit"
    ingest(1000, 4000)
    ingest(8000, 10000)
    history.pop()
    ingest(0, 14000)
    watch_paths(path)
    summary = summarize_session("s")
    assert summary.wasted_tokens == 11000
    assert summary.wasted_usd == pytest.approx(11000 * 1.125e-6)
    assert summary.request_count == 4
    first, second = summary.prefix_diffs
    assert first["cause"] == "system_prompt_mutated"
    block = first["system_prompt"]
    assert block["block_index"] == 1 and block["offset"] == 80
    assert block["old_hash"] != block["new_hash"]
    assert first["tools"] == {"added": ["edit"], "removed": ["write"], "changed": ["read"]}
    assert first["messages"]["index"] == 1 and first["messages"]["new_role"] == "tool"
    assert first["wasted_tokens"] == 3000
    assert second["messages"]["index"] == 1 and second["messages"]["new_role"] == "-"
    assert second["cause"] == "prefix_mutated"
    assert load_events("s")[1].alerts[0].details["missed_cache_tokens"] == 3000
    assert SessionSummary.from_dict(summary.to_dict()) == summary
    assert "PRIVATE" not in json.dumps(summary.to_dict())
    assert b"PRIVATE" not in events_path("s").read_bytes()
    for width in (44, 60, 80):
        receipt = render_receipt(summary, width=width)
        assert all(len(line) == width for line in receipt.splitlines())
        for part in ("[CAUSE: system_prompt_mutated]", "messages[1]", "tools added: edit",
                     "block[1]", "11,000", "$0.012375"):
            assert part in receipt and part in render_status(summary)


@pytest.mark.parametrize("field", ["messages", "contents", "input"])
def test_history_append_and_deep_rewrite(field):
    parser = LogStreamParser()
    history = [{"role": role, "content": str(i)}
               for i, role in enumerate(["system", "user", "assistant", "user"])]

    def observe(read):
        event = parser.parse_line(json.dumps({"model": "gpt-5", field: history, "usage": {
            "input_tokens": 12000, "cached_input_tokens": read}}))
        return event.prefix_diff

    assert not observe(9000)
    history.append({"role": "assistant", "content": "new"})
    assert not observe(1000)
    assert not observe(9000)
    history[3]["content"] = "edited"
    history[4]["content"] = "edited too"
    diff = observe(1000)
    assert diff["messages"]["index"] == 3
    assert diff["messages"]["old_role"] == diff["messages"]["new_role"] == "user"
    assert diff["messages"]["old_hash"] != diff["messages"]["new_hash"]


def test_bounds_and_agent_isolation():
    monitor = PrefixMonitor()
    body = {"system": "PRIVATE" * 30000}
    monitor.observe(turn(9000), body)
    for changes in (dict(session_id="other"), dict(provider=Provider.GOOGLE),
                    dict(metering_status="PARTIAL"), dict(status_code=500)):
        assert not monitor.observe(turn(0, **changes), {})
    assert monitor.observe(turn(0, agent_key="child"), {}) == "new_subagent_cold_start"
    assert "PRIVATE" not in repr(monitor.history)
    event = turn(0)
    tools = [{"name": "a" * 50 + str(i)} for i in range(500)]
    monitor.observe(event, dict(body, tools=tools))
    assert event.prefix_diff["tools"]["truncated"]
    assert len(json.dumps(event.prefix_diff)) < 2048
    for i in range(100):
        monitor.observe(turn(1, session_id=str(i)), {})
    assert len(monitor.history) <= MAX_BASELINES


@pytest.mark.parametrize("model,usd", [("unknown", 0), ("equal", 0), ("premium", 0),
                                       ("gpt-5", .00675)])
def test_price_fallback(model, usd):
    engine = PricingEngine(load_env=False, multiplier=2, overrides={
        "equal": {"input": 1, "cache_read": 1}, "premium": {"input": 1, "cache_read": 2}})
    monitor = PrefixMonitor(engine)
    monitor.observe(turn(9000, model), {"system": "a"})
    ev = turn(0, model)
    monitor.observe(ev, {"system": "b"})
    assert ev.prefix_diff["wasted_tokens"] == 3000
    assert ev.prefix_diff["wasted_usd"] == pytest.approx(usd)
    json.dumps(ev.to_dict(), allow_nan=False)


def test_missing_body_breaks_comparison(tmp_path):
    parser = LogStreamParser()
    path = tmp_path / "gaps.jsonl"
    for reads, body in [(9000, {"system": "a"}), (100, {}), (0, {"system": "b"})]:
        row = json.dumps(dict(body, model="gpt-5", usage={
            "input_tokens": 10000, "cached_input_tokens": reads}))
        assert not parser.parse_line(row).prefix_diff
        with path.open("a") as out:
            out.write(row + "\n")
        summary = watch_paths(path)
    assert summary.cache_avalanche_count == 1
    assert summary.wasted_tokens == 0 and not summary.prefix_diffs


def test_system_unicode_offset_and_long_block_limit():
    monitor = PrefixMonitor()
    for position in (3, 5000):
        base = "甲" * position
        monitor.observe(turn(9000), {"system": base + "a"})
        event = turn(0)
        monitor.observe(event, {"system": base + "b"})
        block = event.prefix_diff["system_prompt"]
        assert block["block_index"] == 0
        assert block.get("offset") == (position if position == 3 else None)


def append_row(path, **row):
    with path.open("a") as log:
        log.write(json.dumps(dict(session_id="s", model="gpt-5", **row)) + "\n")


@pytest.mark.parametrize("short_body", [{"system": "title"}, {}])
def test_watch_short_call_preserves_hot_prefix(tmp_path, short_body):
    path = tmp_path / "requests.jsonl"
    for total, reads, body in [(60000, 55000, {"system": "original"}), (100, 0, short_body),
                               (60000, 0, {"system": "updated"})]:
        append_row(path, usage=dict(input_tokens=total, cached_input_tokens=reads), **body)
        summary = watch_paths(path)
    _, short, cold = load_events("s")
    assert not short.prefix_diff
    assert cold.prefix_diff["cause"] == "system_prompt_mutated"
    assert summary.cache_avalanche_count == 1 and summary.wasted_tokens == 55000


def test_codex_across_polls_uses_single_turn_reads(tmp_path, drop_projection):
    path = tmp_path / "codex.jsonl"
    for i, (total, reads) in enumerate([(100000, 90000), (110000, 99000), (120000, 108000)]):
        usage = dict(input_tokens=total, cached_input_tokens=reads)
        append_row(path, type="event_msg", system="PRIVATE" if i < 2 else "new",
                   payload=dict(type="token_count", info=dict(total_token_usage=usage)))
        if i == 1:
            watch_paths(path)
            drop_projection("s")
    summary = watch_paths(path)
    assert [e.usage.cache_read_tokens for e in load_events("s")] == [90000, 9000, 9000]
    assert summary.prefix_diffs == [] and summary.wasted_tokens == 0
    assert b"PRIVATE" not in events_path("s").read_bytes()


@pytest.mark.parametrize("source", ["watch", "hook"])
def test_subagent_cold_start_across_polls(tmp_path, source, cli):
    path = tmp_path / "requests.jsonl"
    for agent, reads in [("parent", 9000), ("child", 0), ("child", 0)]:
        append_row(path, system="PRIVATE", agent_id=agent,
                   usage=dict(input_tokens=10000, cached_input_tokens=reads))
        if source == "watch":
            watch_paths(path)
        else:
            data = dict(session_id="s", hook_event_name="Stop", transcript_path=str(path))
            result = cli("hook", stdin=json.dumps(data))
            assert result.returncode == 0, result.stderr
    diff, = summarize_session("s").prefix_diffs
    assert diff["cause"] == "new_subagent_cold_start" and diff["turn"] == 2
    assert not diff["wasted_tokens"] and b"PRIVATE" not in events_path("s").read_bytes()


@pytest.mark.parametrize("first,second,changed,added", [
    ({"type": "web_search_preview"}, {"type": "code_interpreter"}, "web_search_preview", "code_interpreter"),
    ({"googleSearch": {}}, {"codeExecution": {}}, "googleSearch", "codeExecution"),
    ({"type": "custom"}, {"type": "custom"}, "custom", "custom#2"),
])
def test_builtin_tools(first, second, changed, added):
    monitor = PrefixMonitor()
    monitor.observe(turn(9000), {"tools": [first]})
    cold = turn(0)
    monitor.observe(cold, {"tools": [first, second]})
    assert cold.prefix_diff["tools"]["added"] == [added]
    monitor.observe(turn(9000), {"tools": [first, second]})
    updated = dict(first, options={}) if "type" in first else {changed: {"enabled": True}}
    cold = turn(0)
    monitor.observe(cold, {"tools": [updated, second]})
    assert cold.prefix_diff["tools"]["changed"] == [changed]


def test_tool_limit_before_deduplication():
    from fusetap.prefix import MAX_TOOLS

    monitor = PrefixMonitor()
    monitor.observe(turn(9000), {"tools": [{"type": "search"}] * (MAX_TOOLS + 1)})
    cold = turn(0)
    monitor.observe(cold, {"tools": []})
    assert cold.prefix_diff["tools"] == {"truncated": True}


def test_late_logical_fragment_preserves_prefix_diff():
    from fusetap.ledger import summarize_events

    monitor = PrefixMonitor()
    monitor.observe(turn(9000), {"system": "a"})
    first = RequestEvent(model="gpt-5", usage=UsageRecord(output_tokens=1), logical_id="m")
    second = turn(0, logical_id="m")
    monitor.observe(second, {"system": "b"})
    summary = summarize_events("s", [first, second])
    assert summary.request_count == 1 and summary.wasted_tokens == 3000
    assert summary.wasted_usd == pytest.approx(.003375)
    assert summary.prefix_diffs == [dict(second.prefix_diff, turn=1, model="gpt-5")]


@pytest.mark.parametrize("long", [0, 60000], ids=["5m", "1h"])
def test_anthropic_waste_is_lower_bound(long):
    from fusetap.ledger import summarize_events

    monitor = PrefixMonitor()
    model = "claude-sonnet-4-5"
    monitor.observe(turn(60000, model), {"system": "a"})
    cold = RequestEvent(model=model, usage=UsageRecord(cache_creation_tokens=60000, cache_write_1h_tokens=long))
    monitor.observe(cold, {"system": "b"})
    summary = summarize_events("s", [cold])
    assert summary.wasted_usd == pytest.approx(.162)
    basis = "lower_bound_excluding_cache_write_premium"
    assert summary.to_dict()["wasted_usd_basis"] == cold.prefix_diff["wasted_usd_basis"] == basis
    for report in (render_receipt(summary), render_status(summary)):
        assert "lower bound" in report and "write premium" in report


def test_warm_sibling_in_another_transcript(tmp_path):
    parent = tmp_path / "parent.jsonl"
    child = tmp_path / "child.jsonl"
    append_row(parent, agent_id="parent", system="a", usage=dict(input_tokens=10000, cached_input_tokens=9000))
    watch_paths(parent)
    append_row(child, agent_id="child", system="b", usage=dict(input_tokens=10000))
    diff, = watch_paths(child).prefix_diffs
    assert diff["cause"] == "new_subagent_cold_start" and diff["turn"] == 2


def test_watch_custom_threshold_and_legacy_offset(tmp_path):
    from fusetap.models import FuseConfig
    from fusetap.ledger import get_fusetap_dir
    from fusetap.storage import SessionStore

    path = tmp_path / "input.jsonl"
    config = FuseConfig(cache_avalanche_min_tokens=5000)
    append_row(path, system="a", usage=dict(input_tokens=5000, cached_input_tokens=4000))
    watch_paths(path, config=config)
    store = SessionStore(get_fusetap_dir(), "s")
    source, = store.read()["cursors"]
    with store._locked() as (db, state):
        cursor = state["cursors"][source]
        offsets = cursor["prefix_offsets"]
        bucket, = offsets
        offsets[bucket] = offsets[bucket]["offset"]
        store._commit(db, state, "cursor", "legacy", 0, source=source, cursor=cursor)
    append_row(path, system="ignored", usage=dict(input_tokens=4999))
    assert not watch_paths(path, config=config).prefix_diffs
    append_row(path, system="b", usage=dict(input_tokens=5000))
    diff, = watch_paths(path, config=config).prefix_diffs
    assert diff["turn"] == 3 and diff["wasted_tokens"] == 4000
