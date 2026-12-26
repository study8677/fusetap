from concurrent.futures import ThreadPoolExecutor
import json
import threading

import pytest

from fusetap.breaker import CircuitBreaker
from fusetap.detector import compute_error_signature
from fusetap.ledger import fuse_state_path, load_events, summarize_session
from fusetap.models import FuseConfig
from fusetap.proxy import _extract_request_error_signature
from fusetap.watcher import watch_paths
from test_m3_hooks import hook
from test_proxy_contract import BODY, GENERATE, _http_json, breaker, serve, upstream


@pytest.mark.parametrize("status", [408, 499, 409])
def test_ambiguous_rejection(upstream, breaker, status):
    def respond(handler, req):
        handler._send_json(status, {"error": {"message": "timeout"}})
        return True

    upstream.custom_handler = respond
    with serve(upstream, breaker) as proxy:
        assert _http_json(proxy.url, "POST", GENERATE, BODY)[0] == status
    assert breaker.state.unsettled_risk_usd > 0
    breaker.reset()
    assert breaker.state.unsettled_risk_usd > 0


@pytest.mark.parametrize("clock", ["2026-12-26T11:14:0{}Z", "11:14:0{}.321",
                                   "2026-12-26T11:14:0{}.124+08:00"])
def test_timestamp_retry(clock):
    assert len({compute_error_signature(error=f"{n} failed") for n in (12, 6, 1)}) == 3
    assert [hook(i, "PostToolUseFailure", error=clock.format(i) + " AssertionError: boom")
            for i in range(3)] == [True, True, False]


def test_watch_split_tool_loop(tmp_path, golden):
    path = tmp_path / "claude.jsonl"
    for i in range(3):
        for line in (golden / "claude.jsonl").read_text().splitlines():
            row = json.loads(line)
            row["requestId"] = f"r{i}"
            msg = row["message"]
            msg["id"] = f"m{i}"
            block = msg["content"][0]
            if block["type"] == "text":
                block["text"] = f"Trying attempt {i}"
            else:
                block.update(id=f"t{i}", name="Bash", input={"command": "pytest"})
            with path.open("a") as log:
                log.write(json.dumps(row) + "\n")
            watch_paths(path, config=FuseConfig(max_loop=3), session_id="sample")
            fuse_state_path("sample").unlink()
        summary = summarize_session("sample")
        assert summary.request_count == i + 1
        assert summary.fuse_state.tripped == (i == 2)


def turn(protocol, i, result):
    text = f"Attempt {i}"
    name = "apply_patch" if protocol == "patch" else "run"
    args = {"cmd": ["git status", "pytest"][i % 2] if protocol == "success" else str(i % 2)}
    if protocol == "gemini":
        parts = [{"functionResponse": {"name": name, "response": {"error": result}}}]
        call = {"functionCall": {"name": name, "args": args}}
        return ("/v1beta/models/gemini-2.5-flash:generateContent",
                {"contents": [{"role": "model", "parts": [{"text": text}]}, {"parts": parts}]},
                {"candidates": [{"content": {"parts": [call]}}], "usageMetadata": {"promptTokenCount": 5}})
    response = {"usage": {"output_tokens": 5}}
    if protocol == "patch":
        messages = [{"role": "assistant", "content": [{"type": "text", "text": text},
                    {"type": "tool_use", "name": name, "input": args}]},
                    {"role": "user", "content": [{"type": "tool_result", "content": result}]}]
        response["content"] = [{"type": "tool_use", "name": name, "input": args}]
        return "/v1/messages", dict(model="claude-sonnet-4-5", messages=messages), response
    call = {"type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
    messages = [{"role": "assistant", "content": text, "tool_calls": [call]},
                {"role": "tool", "content": result}]
    response["choices"] = [{"message": {"tool_calls": [call]}}]
    return "/v1/chat/completions", dict(model="gpt-5", messages=messages), response


@pytest.mark.parametrize("protocol", ["chat", "patch", "gemini", "success", "progress"])
def test_proxy_period(upstream, protocol):
    br = CircuitBreaker("live", FuseConfig(max_loop=3, max_rate_per_min=0))

    def respond(handler, req):
        handler._send_json(200, response)
        return True

    upstream.custom_handler = respond
    with serve(upstream, br) as proxy:
        for i in range(12):
            result = {"chat": "FAILED 12 tests" if i % 2 else "ok",
                      "gemini": f"same fail {i % 2}", "patch": "done",
                      "success": "12 passed" if i % 2 else "working tree clean",
                      "progress": f"{13-i} failed" if i else "ok"}[protocol]
            path, body, response = turn(protocol, i, f"{result} in 0.{i+10}s")
            if protocol == "patch":
                # Require action/result evidence even with unrelated prose changes.
                body["messages"][0]["content"][0]["text"] += f" on branch {i}"
            code = _http_json(proxy.url, "POST", path, body)[0]
            if code == 429:
                break
            assert code == 200
    if protocol in ("success", "progress"):
        assert not br.tripped and upstream.hit_count == 12
    else:
        assert br.tripped and code == 429 and 3 <= upstream.hit_count < 12
        if protocol == "patch":
            assert upstream.hit_count == 4
        else:
            assert any(e.error_signature for e in load_events("live") if not e.blocked)


@pytest.mark.parametrize("protocol", ["chat", "patch"])
@pytest.mark.parametrize("failure", ["FAILED 12 tests", "12 failed", "exit code 2", "foo.c:3: error: bad",
                                     "bash: xyz: command not found"])
def test_unmarked_failure(protocol, failure):
    assert _extract_request_error_signature(turn(protocol, 0, failure)[1])
    assert not _extract_request_error_signature(turn(protocol, 0, "0 failed, exit code 0")[1])


@pytest.mark.parametrize("model,budget,size", [("claude-opus-4-20250514", 5, 300),
    ("claude-opus-4-20250514", 5, 300000), ("claude-sonnet-4-5", 1, 300000)])
def test_estimated_session(upstream, model, budget, size):
    br = CircuitBreaker("live", FuseConfig(max_loop=0, max_rate_per_min=0, max_cost=budget))
    estimates = []

    def respond(handler, req):
        estimates.append(br.state.in_flight_usd)
        usage = {"input_tokens": 1000 if size == 300 else 10, "output_tokens": 100,
                 "cache_read_input_tokens": 100000 if size > 300 else 0}
        handler._send_json(200, {"usage": usage})
        return True

    upstream.custom_handler = respond
    with serve(upstream, br) as proxy:
        for i in range(12):
            body = dict(model=model, max_tokens=64000, messages=[dict(role="user", content="x"*size)])
            status = _http_json(proxy.url, "POST", "/v1/messages", body)[0]
            assert status == 200, (i, estimates, br.total_cost)
    print(model, size, estimates[:2], br.total_cost)
    assert estimates[1] < estimates[0]


def test_unknown_burst(upstream, breaker):
    gate = threading.Event()
    decisions = threading.Semaphore(0)

    def respond(handler, req):
        decisions.release()
        gate.wait(10)
        handler._send_json(200, {"usage": {"output_tokens": 25000}})
        return True

    def send(i):
        status = _http_json(proxy.url, "POST", GENERATE, dict(model="gpt-5", input=str(i)))[0]
        if status == 429:
            decisions.release()
        return status

    upstream.custom_handler = respond
    upstream._server.socket.listen(64)
    with serve(upstream, breaker) as proxy, ThreadPoolExecutor(10) as pool:
        jobs = [pool.submit(send, i) for i in range(10)]
        try:
            for _ in jobs:
                assert decisions.acquire(timeout=4)
        finally:
            gate.set()
        codes = [job.result() for job in jobs]
    print(codes.count(200), breaker.total_cost)
    assert 2 <= codes.count(200) <= 4 and breaker.total_cost <= 1 and not breaker.tripped


def test_volatile_tool_tail():
    from fusetap.detector import compute_request_fingerprint

    def digest(i, failed):
        body = turn("patch", i, f"{failed} failed in {i}.2s")[1]
        return compute_request_fingerprint("model", body)

    assert digest(1, 12) == digest(3, 12)
    assert digest(1, 12) != digest(3, 6)
    assert digest(1, 12) != digest(2, 12)
    assert compute_request_fingerprint("model", "Attempt 1") != compute_request_fingerprint("model", "Attempt 2")


def test_gemini_structured_error():
    def signature(i, failed):
        body = turn("gemini", i, f"{failed} failed")[1]
        response = body["contents"][-1]["parts"][0]["functionResponse"]["response"]
        response.update(duration_ms=i, attempt=i)
        return _extract_request_error_signature(body)

    assert signature(1, 12) == signature(2, 12) != signature(3, 6)


def test_watch_text_gap():
    from fusetap.detector import LoopDetector

    detector = LoopDetector(3)
    for turn_id in ["a", "b", "text-only", "c"]:
        assert detector.observe(logical_id=turn_id) is None
        if turn_id != "text-only":
            assert detector.observe(tool_calls=["pytest"], logical_id=turn_id) is None
    assert detector.streaks["tool_calls"] == 1


def test_history_tracks_input_growth_and_limits(breaker):
    from fusetap.models import RequestEvent, UsageRecord

    model = "gpt-5"
    breaker.record_event(RequestEvent(model=model, usage=UsageRecord(output_tokens=10000, cache_read_tokens=10000)))
    fuse_state_path("live").unlink()
    assert breaker.reserve_estimated("small", model, 20000, 500).allowed
    expected = UsageRecord(input_tokens=10000, cache_read_tokens=10000, output_tokens=500)
    assert breaker.state.in_flight_usd == pytest.approx(breaker.engine.calculate(model, expected).total_cost)
    assert not breaker.reserve_estimated("large", model, 1000000, 500).allowed
    assert not breaker.tripped
