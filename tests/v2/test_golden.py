import json

import pytest

from fusetap.detector import normalize_tool_calls
from fusetap.ledger import load_events, summarize_session
from fusetap.models import Provider, UsageRecord, extract_usage_from_google
from fusetap.watcher import LogStreamParser
from test_proxy_contract import breaker, post, serve, upstream


def test_protocol_samples(golden):
    parser = LogStreamParser(default_session_id="sample")
    events = [parser.parse_line(line) for line in (golden / "codex.jsonl").read_text().splitlines()]
    assert [e.usage.input_tokens for e in events] == [10000] * 3
    first, second = (golden / "claude.jsonl").read_text().splitlines()
    for line in first, second:
        row = json.loads(line)
        assert (row["message"]["id"], row["requestId"]) == ("m", "r")
        assert LogStreamParser(default_session_id="sample").parse_line(line).usage.input_tokens == 10000
    assert json.loads(second)["message"]["content"][0]["type"] == "tool_use"
    usage = extract_usage_from_google(json.loads((golden / "gemini.json").read_text()))
    assert (usage.input_tokens, usage.cache_read_tokens, usage.output_tokens) == (60, 40, 10)


def test_lazy_imports_and_hook_capture(cli, golden):
    probe = """
import sys
import fusetap.cli
assert not {'httpx', 'h11'}.intersection(sys.modules)
import fusetap.receipt, fusetap.watcher
assert fusetap.cli.main(['hook']) == 0
assert not {'httpx', 'h11'}.intersection(sys.modules)
"""
    result = cli("-c", probe, module=False, stdin=(golden / "hook.json").read_text())
    assert result.returncode == 0, result.stderr
    output = json.loads(result.stdout)
    expected = json.loads((golden / "allow.json").read_text())
    assert expected["decision"] == "allow" and expected["continue"] is True
    assert output["decision"] == expected["decision"] and output["continue"] is True
    assert output["fusetap"]["total_cost_usd"] == expected["fusetap"]["total_cost_usd"] == 0


def _chunks(handler, data, step):
    handler.send_response(200)
    handler.send_header("Content-Type", "text/event-stream; charset=utf-8")
    handler.send_header("Transfer-Encoding", "chunked")
    handler.end_headers()
    for start in range(0, len(data), step):
        part = data[start:start + step]
        handler.wfile.write(b"%x\r\n" % len(part) + part + b"\r\n")
    handler.wfile.write(b"0\r\n\r\n")
    return True


@pytest.mark.parametrize("sample,path,provider,model,cost,delta,reasoning", [
    ("openai_chat", "/v1/chat/completions", Provider.OPENAI, "gpt-4o", .01576, 1.25, 0),
    ("openai_responses", "/v1/responses", Provider.OPENAI, "gpt-5", .003984, 1.125, 9),
    ("anthropic_messages", "/v1/messages", Provider.ANTHROPIC, "claude-sonnet-4-5", .0099696, 2.7, 0),
    ("gemini_stream", "/v1beta/models/gemini-2.5-flash:streamGenerateContent?alt=sse",
     Provider.GOOGLE, "gemini-2.5-flash", .00096016, .27, 9),
])
def test_native_sse(golden, upstream, breaker, sample, path, provider, model, cost, delta, reasoning):
    wire = (golden / f"{sample}.sse").read_text().encode() + b"\n"
    messages = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"},
                {"role": "user", "content": "check"}]
    body = dict(model=model, stream=True)
    calls = [{"name": "lookup", "input": {"city": "上海"}}]
    if sample == "openai_chat":
        wire = wire.replace(b"\n", b"\r\n")
        calls.append({"name": "count", "input": {"n": 2}})
        body["messages"] = messages
    elif sample == "openai_responses":
        body.update(input=messages, instructions="stable")
    elif sample == "anthropic_messages":
        body.update(messages=messages, max_tokens=512, tools=[
            {"name": "lookup", "input_schema": {"type": "object"}}])
    else:
        body = {"contents": [{"role": "user", "parts": [{"text": "check"}]}],
                "tools": [{"functionDeclarations": [{"name": "lookup"}]}]}

    second = wire.replace(b":8192", b":1024")
    if provider == Provider.ANTHROPIC:
        second = second.replace(b'"input_tokens":1024', b'"input_tokens":8192')
    with serve(upstream, breaker) as proxy:
        for data, step in ((wire, 1), (second, 17)):
            upstream.custom_handler = lambda handler, req: _chunks(handler, data, step)
            assert post(proxy, path, body) == data
            if sample == "openai_chat":
                messages[2]["content"] = "revised"
            elif sample == "openai_responses":
                body["instructions"] = "updated"
            elif sample == "anthropic_messages":
                body["tools"][0]["input_schema"]["required"] = ["city"]
            else:
                body["tools"][0]["functionDeclarations"].append({"name": "count"})

    warm, cold = load_events("live")
    writes = 1024 if provider == Provider.ANTHROPIC else 0
    for event, reads in ((warm, 8192), (cold, 1024)):
        assert event.provider == provider and event.model == model
        assert event.streaming and event.metering_status == "COMPLETE"
        assert event.usage == UsageRecord(input_tokens=10240 - reads - writes, cache_read_tokens=reads,
                                         output_tokens=40, reasoning_tokens=reasoning,
                                         cache_creation_tokens=writes)
        assert event.tool_calls == normalize_tool_calls(calls)
    assert warm.cost.total_cost == pytest.approx(cost)
    extra = 7168 * delta / 1e6
    assert cold.cost.total_cost == pytest.approx(cost + extra)
    summary = summarize_session("live")
    assert summary.total_cost_usd == pytest.approx(2 * cost + extra)
    assert summary.wasted_tokens == 7168
    assert summary.wasted_usd == pytest.approx(extra)
    diff, = summary.prefix_diffs
    if sample == "openai_chat":
        assert diff["messages"]["index"] == 2
    elif sample == "openai_responses":
        assert diff["system_prompt"]["block_index"] == 0
    elif sample == "anthropic_messages":
        assert diff["tools"]["changed"] == ["lookup"]
    else:
        assert diff["tools"]["added"] == ["count"]


def test_responses_arguments_before_final_snapshot(golden):
    from fusetap.proxy import _SSEAccumulator

    stream = _SSEAccumulator(Provider.OPENAI)
    for line in (golden / "openai_responses.sse").read_bytes().splitlines():
        if line == b"event: response.function_call_arguments.done":
            break
        stream.feed_line(line)
    assert stream.model == "gpt-5" and not stream.final_usage
    assert stream.tool_calls() == normalize_tool_calls({"name": "lookup", "args": {"city": "上海"}})


def test_gemini_json_array_late_cache_split(upstream, breaker):
    frames = [
        {"usageMetadata": {"promptTokenCount": 10240, "candidatesTokenCount": 2}},
        {"usageMetadata": {"promptTokenCount": 10240, "cachedContentTokenCount": 8192,
                           "candidatesTokenCount": 31, "thoughtsTokenCount": 9}},
    ]

    def respond(handler, req):
        handler._send_json(200, frames)
        return True

    upstream.custom_handler = respond
    path = "/v1beta/models/gemini-2.5-flash:streamGenerateContent"
    with serve(upstream, breaker) as proxy:
        assert json.loads(post(proxy, path, {"contents": []})) == frames
    event, = load_events("live")
    assert event.metering_status == "COMPLETE"
    assert event.usage == UsageRecord(input_tokens=2048, cache_read_tokens=8192,
                                      output_tokens=40, reasoning_tokens=9)
    assert event.cost.total_cost == pytest.approx(.00096016)


def test_gemini_error_after_usage_is_partial(upstream, breaker):
    wire = (b'data: {"usageMetadata":{"promptTokenCount":10240}}\n\n'
            b'data: {"error":{"code":500,"message":"boom"}}\n\n')
    upstream.custom_handler = lambda handler, req: _chunks(handler, wire, 17)
    path = "/v1beta/models/gemini-2.5-flash:streamGenerateContent?alt=sse"
    with serve(upstream, breaker) as proxy:
        assert post(proxy, path, {"contents": []}) == wire
    event, = load_events("live")
    assert event.error_signature and event.metering_status == "PARTIAL"
    assert event.usage.input_tokens == 10240 and breaker.state.unsettled_risk_usd > 0


def test_proxy_short_call_preserves_hot_prefix(upstream, breaker):
    def respond(handler, req):
        total, cached = [(60000, 55000), (100, 0), (60000, 0)][upstream.hit_count - 1]
        handler._send_json(200, {"usage": {"input_tokens": total, "cached_input_tokens": cached}})
        return True

    upstream.custom_handler = respond
    with serve(upstream, breaker) as proxy:
        for instructions in ("original", "title", "updated"):
            post(proxy, "/v1/responses", dict(model="gpt-5", instructions=instructions, input="hello"))
    _, short, cold = load_events("live")
    assert not short.prefix_diff
    assert cold.prefix_diff["cause"] == "system_prompt_mutated"
    assert cold.prefix_diff["wasted_tokens"] == 55000
    assert summarize_session("live").cache_avalanche_count == 1
