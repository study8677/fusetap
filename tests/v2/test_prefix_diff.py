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
