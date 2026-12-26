import io
import json

import pytest

from fusetap.breaker import CircuitBreaker
from fusetap.ledger import load_events, summarize_session
from fusetap.models import FuseConfig
from fusetap.watcher import handle_hook_payload, run_hook_stdin
from test_proxy_contract import BODY, GENERATE, upstream, serve, _http_json


def hook(i, name, command="pytest", error="", limit=3):
    return handle_hook_payload(dict(session_id="hooks", hook_event_name=name,
        tool_use_id=str(i), tool_name="Bash", tool_input={"command": command},
        tool_response={"exit_code": int(bool(error))}, error=error),
        config=FuseConfig(max_loop=limit))["continue"]


@pytest.mark.parametrize("name", ["tool_error", "tool_failure", "after_tool_call"])
def test_finish_alias(name):
    for i in range(3):
        allowed = hook(i, name, error="same")
    assert not allowed


def test_alias_pair():
    for name in ["before_tool_call", "after_tool_call"] * 2:
        hook(1, name, error="boom" if name.startswith("after") else "")
    assert len(load_events("hooks")) == 2
    assert summarize_session("hooks").counts == {"tool_started": 1, "tool_failed": 1}


@pytest.mark.parametrize("limit", [3, 10])
def test_success_cycle(limit):
    for i, cmd in enumerate(["git status", "pytest"] * 6):
        assert hook(i, "PreToolUse", cmd, limit=limit)
        assert hook(i, "PostToolUse", cmd, limit=limit)


def test_success_then_progress():
    for i, error in enumerate(["", "12 failed", "6 failed", "1 failed"]):
        assert hook(i, "PreToolUse")
        assert hook(i, "PostToolUseFailure" if error else "PostToolUse", error=error)


@pytest.mark.parametrize("limit", [0, 10])
def test_blind_cycle_threshold(limit):
    for i, cmd in enumerate(["make", "pytest"] * 5):
        assert hook(i, "PreToolUse", cmd, limit=limit) == (not limit or i < 9)


def test_failed_cycle():
    for i, cmd in enumerate(["make", "pytest"] * 2):
        if not hook(i, "PreToolUse", cmd) or not hook(i, "PostToolUseFailure", cmd, cmd + " failed"):
            assert i == 3
            return
    pytest.fail("oscillating errors allowed")


@pytest.mark.parametrize("limit", [3, 10])
def test_proxy_success_cycle(upstream, limit):
    br = CircuitBreaker("live", config=FuseConfig(max_loop=limit))
    def respond(handler, req):
        cmd = ["pytest", "git status"][upstream.hit_count % 2]
        handler._send_json(200, {"usage": {"output_tokens": 5}, "output": [
            {"type": "function_call", "name": "shell", "arguments": json.dumps({"cmd": cmd})}]})
        return True

    upstream.custom_handler = respond
    with serve(upstream, br) as proxy:
        for i in range(5):
            assert _http_json(proxy.url, "POST", GENERATE, dict(BODY, input=str(i)))[0] == 200
    assert not br.tripped


@pytest.mark.parametrize("field", ["event", "hook_event", "hookEventName", "hook_event_name"])
def test_stop_fields(field):
    for i in range(3):
        hook(i, "PreToolUse")
    out = io.StringIO()
    run_hook_stdin(stdin=io.StringIO(json.dumps({"session_id": "hooks", field: "Stop"})), stdout=out)
    result = json.loads(out.getvalue())
    assert not result["continue"]
    assert "decision" not in result and "hookSpecificOutput" not in result


def test_proxy_repeating_inputs(upstream):
    br = CircuitBreaker("live", config=FuseConfig(max_loop=3))
    with serve(upstream, br) as proxy:
        codes = [_http_json(proxy.url, "POST", GENERATE, dict(BODY, input=cmd))[0]
                 for cmd in ["make", "pytest"] * 2]
    assert codes == [200, 200, 200, 429]
    assert upstream.hit_count == 3


def test_proxy_convergence(upstream):
    br = CircuitBreaker("live", config=FuseConfig(max_loop=3))

    def respond(handler, req):
        handler._send_json(200, {"usage": {"output_tokens": 5}, "output": [
            {"type": "function_call", "name": "pytest", "arguments": "{}"}]})
        return True

    upstream.custom_handler = respond
    with serve(upstream, br) as proxy:
        for result in ["ok", "12 failed", "6 failed", "1 failed"]:
            item = dict(type="function_call_output", output=result, is_error=result != "ok")
            assert _http_json(proxy.url, "POST", GENERATE, dict(BODY, input=[item]))[0] == 200
    assert not br.tripped
