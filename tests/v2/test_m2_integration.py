"""Product-level regression checks using only synthetic inputs and loopback."""
import gzip
import json
import os
import signal
import subprocess
import sys
import zlib
from pathlib import Path

import pytest

from fusetap.breaker import CircuitBreaker
from fusetap.ledger import events_path, fuse_state_path, load_events, summarize_session
from fusetap.models import FuseConfig, RequestEvent, UsageRecord
from fusetap.pricing import PricingEngine
from fusetap.proxy import FuseTapProxyServer, ProxyConfig
from fusetap.receipt import render_receipt, render_status
from fusetap.watcher import handle_hook_payload, watch_paths
from test_proxy import MockUpstream, _http_json


@pytest.fixture
def upstream():
    up = MockUpstream()
    try:
        yield up
    finally:
        up.close()


def test_admission_rebuild_and_reconcile():
    config = FuseConfig(max_cost=1)
    br = CircuitBreaker("甲/乙", config)
    assert not br.reserve("too-big", 1.01).allowed
    assert not br.tripped
    assert br.reserve("first", .75).allowed
    assert br.reserve("second", .25).allowed
    br.record_event(RequestEvent(request_id="first", metering_status="MISSING"))
    br.reset()
    fuse_state_path("甲/乙").unlink()
    br = CircuitBreaker.from_ledger("甲/乙", config)
    assert br.state.in_flight_usd == .25
    assert br.state.unsettled_risk_usd == .75
    assert not br.reserve("third", .01).allowed
    br.recover_owner()
    assert br.state.in_flight_usd == 0 and br.state.unsettled_risk_usd == 1
    for _ in range(2):
        br.record_event(RequestEvent(request_id="first", model="gpt-5",
                                     usage=UsageRecord(output_tokens=10000)))
    assert br.total_cost == .1 and br.state.unsettled_risk_usd == .25
    assert summarize_session("甲/乙").request_count == 1
    assert not events_path("甲_乙").exists()
    assert "METERING DEGRADED" in render_receipt(summarize_session("甲/乙"))


def test_control_owner_and_config(upstream):
    br = CircuitBreaker("ctrl", FuseConfig(max_cost=.001))
    cfg = ProxyConfig(port=0, upstream=upstream.url)
    with FuseTapProxyServer(cfg, br) as proxy:
        path = events_path("ctrl").with_name("runtime.json")
        assert path.stat().st_mode & 0o777 == 0o600
        token = json.loads(path.read_bytes())["token"]
        headers = {"Authorization": "Bearer " + token}
        with pytest.raises(RuntimeError):
            with FuseTapProxyServer(cfg, CircuitBreaker("ctrl")):
                pytest.fail("second proxy acquired ownership")
        for op in ("config", "reset"):
            assert _http_json(proxy.url, "POST", "/_fusetap/" + op, {})[0] == 403
        payload = {"model": "gpt-5", "max_output_tokens": 500}
        assert _http_json(proxy.url, "POST", "/v1/responses", payload)[0] == 429
        assert not br.tripped
        assert _http_json(proxy.url, "POST", "/_fusetap/config", {"max_cost": 2}, headers)[0] == 200
        assert _http_json(proxy.url, "POST", "/v1/responses", payload)[0] == 200
    assert not path.exists()
    assert token not in events_path("ctrl").read_text()


@pytest.mark.parametrize("encoding", ["identity", "gzip", "deflate", "other"])
def test_encoded_sse(upstream, encoding):
    obj = {"type": "response.completed", "response": {
        "usage": {"input_tokens": 100, "output_tokens": 10},
        "output": [{"type": "custom_tool_call", "name": "apply", "input": "PRIVATE"}]}}
    data = ("data: " + json.dumps(obj).replace(', "response"', ',\r\ndata: "response"')
            + "\r\n\r\n").encode()
    wire = {"gzip": gzip.compress, "deflate": zlib.compress}.get(encoding, bytes)(data)

    def respond(handler, req):
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.send_header("Content-Encoding", encoding)
        handler.send_header("Content-Length", str(len(wire)))
        handler.end_headers()
        handler.wfile.write(wire)
        return True

    from test_proxy_contract import post
    from fusetap.detector import normalize_tool_calls
    upstream.custom_handler = respond
    with FuseTapProxyServer(ProxyConfig(port=0, upstream=upstream.url), CircuitBreaker("s")) as proxy:
        assert post(proxy, "/v1/responses", {"model": "gpt-5", "stream": True}) == wire
    event, = load_events("s")
    assert b"PRIVATE" not in events_path("s").read_bytes()
    if encoding == "other":
        assert event.metering_status == "MISSING"
    else:
        assert event.usage.input_tokens == 100
        assert event.tool_calls == normalize_tool_calls(obj["response"]["output"])


def test_mixed_codex_and_self_exclusion(tmp_path, golden):
    rows = (golden / "codex.jsonl").read_text().splitlines()
    log = tmp_path / "log.jsonl"
    with log.open("w") as fh:
        for row in rows:
            for sid in ("first", "second"):
                print(json.dumps(dict(json.loads(row), session_id=sid)), file=fh)
    for _ in range(2):
        assert watch_paths(tmp_path).total_input_tokens == 60000
    assert summarize_session("first").total_input_tokens == 30000
    assert summarize_session("second").total_input_tokens == 30000


def test_paired_progress():
    for n in (12, 6, 1):
        args = dict(session_id="progress", tool_use_id=str(n), tool_name="Bash",
                    tool_input={"command": "pytest"})
        assert handle_hook_payload(dict(args, hookEventName="PreToolUse"))["continue"]
        assert handle_hook_payload(dict(args, hookEventName="PostToolUseFailure",
                                        error=f"{n} failed"))["continue"]
    assert "TOOL-GATED" in render_status(summarize_session("progress"))


@pytest.mark.parametrize("variant", ["flash", "nano", "pro", "mini"])
def test_no_parent_absorption(variant):
    key, _, fallback = PricingEngine().resolve("gpt-5-unknown-" + variant)
    assert key != "gpt-5" and fallback


def test_run_relay_and_receipt(cli, upstream, monkeypatch):
    def reply(handler, req):
        handler._send_json(200, {"usage": {"input_tokens": 1000, "output_tokens": 100}})
        return True
    upstream.custom_handler = reply
    monkeypatch.setenv("OPENAI_BASE_URL", upstream.url + "/v1")
    child = """
import os, urllib.request, json
url = os.environ['OPENAI_BASE_URL'] + '/responses'
data = json.dumps(dict(model='gpt-5', input='PRIVATE', max_output_tokens=100)).encode()
print(urllib.request.urlopen(url, data).status)
"""
    result = cli("run", "--max-cost", "1", "--", sys.executable, "-c", child)
    assert result.returncode == 0 and result.stdout == "200\n", result.stderr
    assert upstream.hit_count == 1 and upstream.requests[0]["path"] == "/v1/responses"
    assert "未确认" not in result.stderr and "ENFORCING" in result.stderr
    assert "Confirmed       $0.00225" in result.stderr
    assert "PRIVATE" not in result.stderr


def test_run_signal():
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).parents[2] / "src"))
    child = "import time; print('ready', flush=True); time.sleep(15)"
    with subprocess.Popen([sys.executable, "-m", "fusetap", "run", "--",
                           sys.executable, "-c", child], env=env,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as proc:
        assert proc.stdout.readline().strip() == "ready"
        proc.terminate()
        _, stderr = proc.communicate(timeout=6)
        assert proc.returncode == -signal.SIGTERM and "Confirmed" in stderr


def test_duplicate_hook_callback():
    payload = dict(session_id="duplicate", tool_use_id="call_1", tool_name="Bash",
                   tool_input={"command": "pytest"})
    for _ in range(4):
        for phase in ("PreToolUse", "PostToolUseFailure"):
            assert handle_hook_payload(dict(payload, hook_event_name=phase))["continue"]
    assert len(load_events("duplicate")) == 2


def test_invalid_or_truncated_request(upstream):
    import socket
    with FuseTapProxyServer(ProxyConfig(port=0, upstream=upstream.url), CircuitBreaker("raw")) as proxy:
        for data in (b"Content-Length: 20\r\n\r\n{}", b"Transfer-Encoding: chunked\r\n\r\nZ\r\n",
                     b"Content-Length: 1\r\n\r\n{"):
            with socket.create_connection(proxy.server_address, timeout=3) as sock:
                sock.sendall(b"POST /v1/messages HTTP/1.1\r\nHost: localhost\r\n" + data)
                sock.shutdown(socket.SHUT_WR)
                assert b"400" in sock.recv(4096)
    assert upstream.hit_count == 0


def test_configuration_rejected(cli):
    assert cli("run", "--max-cost", "NaN", "--", sys.executable, "-V").returncode != 0
    assert cli("proxy", "--multiplier", "-1", "--port", "0").returncode != 0


def test_partial_usage_and_no_prefix_persistence(upstream):
    from test_proxy_contract import post, reply
    data = b'data: {"type":"message_start","message":{"usage":{"input_tokens":3000}}}\n\n'
    upstream.custom_handler = lambda handler, req: reply(handler, data)
    with FuseTapProxyServer(ProxyConfig(port=0, upstream=upstream.url), CircuitBreaker("partial")) as proxy:
        post(proxy, "/v1/messages", {"model": "claude-sonnet-4-5", "stream": True,
                                    "system": "PRIVATE", "messages": []})
    assert load_events("partial")[0].metering_status == "PARTIAL"
    assert summarize_session("partial").fuse_state.unsettled_risk_usd >= .009
    for path in (events_path("partial"), fuse_state_path("partial")):
        assert b"PRIVATE" not in path.read_bytes()
    assert "METERING DEGRADED" in render_status(summarize_session("partial"))
