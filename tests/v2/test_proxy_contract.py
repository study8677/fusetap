from concurrent.futures import ThreadPoolExecutor
import http.client
import io
import json
import threading
import time

import pytest

from fusetap.breaker import CircuitBreaker
from fusetap.ledger import load_events, load_fuse_state
from fusetap.models import FuseConfig, Provider, RequestEvent, UsageRecord
from fusetap.proxy import FuseTapProxyServer, ProxyConfig
from test_proxy import MockUpstream, _http_json

pytestmark = pytest.mark.v2_tdd
GENERATE = "/v1/responses"
BODY = {"model": "gpt-5", "input": "sample", "max_output_tokens": 25000}


@pytest.fixture
def upstream():
    server = MockUpstream()
    try:
        yield server
    finally:
        server.close()


@pytest.fixture
def breaker():
    return CircuitBreaker("live", config=FuseConfig(max_cost=1, max_rate_per_min=0, max_loop=0))


def serve(upstream, breaker, output=None):
    return FuseTapProxyServer(ProxyConfig(port=0, upstream=upstream.url), breaker,
                              status_stream=output or io.StringIO())


def trip(proxy, breaker):
    # A prediction trips v1 even without actual spend. Use a real loop trip
    # instead so the fixture can also run after predictive latching is removed.
    for _ in range(3):
        breaker.record_event(RequestEvent(tool_calls=["same"], model="gpt-5"))
    assert breaker.tripped
    result = _http_json(proxy.url, "POST", GENERATE, BODY)
    assert result[0] == 429
    return result[1]


@pytest.fixture
def looping():
    return CircuitBreaker("live", config=FuseConfig(max_cost=1, max_rate_per_min=0, max_loop=3))


def test_cancel_after_trip(upstream, looping):
    def cancel(handler, req):
        handler._send_json(200, {"status": "cancelled"})
        return True
    upstream.custom_handler = cancel
    with serve(upstream, looping) as proxy:
        trip(proxy, looping)
        path = GENERATE + "/resp_1/cancel"
        status, _, _ = _http_json(proxy.url, "POST", path, {})
        assert (status, upstream.hit_count) == (200, 1)
        assert upstream.requests[0]["path"] == path


def test_no_retry(upstream, looping):
    with serve(upstream, looping) as proxy:
        assert trip(proxy, looping).get("x-should-retry") == "false"


def test_active_reset(upstream, looping, cli):
    with serve(upstream, looping) as proxy:
        trip(proxy, looping)
        result = cli("reset", "live")
        assert result.returncode == 0, result.stderr
        code, _, _ = _http_json(proxy.url, "POST", GENERATE, BODY)
    state = load_fuse_state("live")
    assert (code, upstream.hit_count, state.tripped, state.reset_count) == (200, 1, False, 1)


def test_gate_b(upstream, breaker, monkeypatch):
    breaker.record_event(RequestEvent(model="gpt-5", usage=UsageRecord(output_tokens=20000)))
    assert breaker.total_cost == pytest.approx(.20)
    monkeypatch.setattr(breaker, "estimate_next_cost", lambda model="": .25)
    barrier = threading.Barrier(20)
    decisions = threading.Condition()
    released = threading.Event()
    outcomes = []

    def decided(result):
        with decisions:
            outcomes.append(result)
            decisions.notify_all()

    def hold(handler, req):
        decided("sent")
        released.wait(10)
        handler._send_json(200, {"usage": {"output_tokens": 25000}})
        return True

    def send(i):
        barrier.wait(10)
        code, _, _ = _http_json(proxy.url, "POST", GENERATE, dict(BODY, input=str(i)))
        if code == 429:
            decided("denied")
        return code

    upstream.custom_handler = hold
    upstream._server.socket.listen(64)
    with serve(upstream, breaker) as proxy, ThreadPoolExecutor(20) as pool:
        futures = [pool.submit(send, i) for i in range(20)]
        try:
            with decisions:
                assert decisions.wait_for(lambda: len(outcomes) == 20, timeout=4)
        finally:
            released.set()
        codes = [f.result() for f in futures]
    assert (upstream.hit_count, codes.count(200), codes.count(429)) == (3, 3, 17)
    assert breaker.total_cost == pytest.approx(.95)


def post(proxy, path, body):
    conn = http.client.HTTPConnection(*proxy.server_address, timeout=5)
    try:
        conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
        response = conn.getresponse()
        assert response.status == 200
        return response.read()
    finally:
        conn.close()


def reply(handler, data, *, truncated=False):
    handler.send_response(200)
    handler.send_header("Content-Type", "text/event-stream")
    handler.send_header("Content-Length", str(len(data) + (50 if truncated else 0)))
    handler.send_header("Connection", "close")
    handler.end_headers()
    handler.wfile.write(data)
    handler.close_connection = True
    return True


@pytest.mark.parametrize("truncated", [True, False])
def test_missing_usage(upstream, breaker, truncated, monkeypatch):
    def missing(handler, req):
        data = b'data: {"type":"response.output_text.delta","delta":"x"}\n\n'
        if not truncated:
            data += b'data: {"type":"response.completed","response":{}}\n\n'
        return reply(handler, data, truncated=truncated)

    monkeypatch.setattr(breaker, "estimate_next_cost", lambda model="": .25)
    upstream.custom_handler = missing
    with serve(upstream, breaker) as proxy:
        if truncated:
            with pytest.raises(http.client.IncompleteRead):
                post(proxy, GENERATE, dict(BODY, stream=True))
        else:
            post(proxy, GENERATE, dict(BODY, stream=True))
    event = load_events("live")[-1]
    restored = CircuitBreaker.from_ledger("live", config=breaker.config)
    status = event.to_dict().get("metering_status")
    risk = restored.status()["state"].get("unsettled_risk_usd", 0)
    assert status in ("MISSING", "PARTIAL", "ESTIMATED") and risk > 0, (status, risk)
    assert not restored.check_before_request(estimated_cost=1).allowed


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("routing", [True, False], ids=["route", "usage"])
def test_gemini(upstream, breaker, golden, stream, routing):
    model = "gemini-2.5-flash"
    method = "streamGenerateContent?alt=sse" if stream else "generateContent"
    path = f"/v1beta/models/{model}:{method}"
    data = json.loads((golden / "gemini.json").read_text())

    def respond(handler, req):
        if stream:
            return reply(handler, b"data: " + json.dumps(data).encode() + b"\n\n")
        handler._send_json(200, data)
        return True

    wrong = MockUpstream()
    try:
        upstream.custom_handler = wrong.custom_handler = respond
        cfg = ProxyConfig(port=0, openai_upstream=wrong.url, anthropic_upstream=wrong.url)
        cfg.google_upstream = upstream.url
        if not routing:
            cfg.upstream = upstream.url  # Isolate metering even on a broken router.
        with FuseTapProxyServer(cfg, breaker) as proxy:
            assert b"usageMetadata" in post(proxy, path, {"contents": []})
        if routing:
            assert (wrong.hit_count, upstream.hit_count) == (0, 1)
            assert upstream.requests[0]["path"] == path
        else:
            events = load_events("live")
            assert len(events) == 1
            ev = events[0]
            assert (ev.model, ev.provider) == (model, Provider.GOOGLE)
            assert (ev.usage.input_tokens, ev.usage.cache_read_tokens, ev.usage.output_tokens) == (60, 40, 10)
    finally:
        wrong.close()


@pytest.mark.parametrize("cause", ["system_prompt_mutated", "ttl_expired", "new_subagent_cold_start"])
def test_cache_cause(upstream, breaker, cause, monkeypatch):
    def respond(handler, req):
        warm = upstream.hit_count == 1
        usage = dict(input_tokens=1000, cache_read_input_tokens=9000 if warm else 0,
                     cache_creation_input_tokens=0 if warm else 9000, output_tokens=10)
        handler._send_json(200, {"id": str(upstream.hit_count), "usage": usage})
        return True

    upstream.custom_handler = respond
    output = io.StringIO()
    now = time.time()
    monkeypatch.setattr(time, "time", lambda: now)
    with serve(upstream, breaker, output) as proxy:
        for i in range(2):
            system = "changed" if i and cause == "system_prompt_mutated" else "stable"
            agent = "child" if i and cause == "new_subagent_cold_start" else "parent"
            block = dict(type="text", text=system, cache_control={"type": "ephemeral", "ttl": "5m"})
            body = dict(model="claude-sonnet-4-5", system=[block], max_tokens=50,
                        messages=[{"role": "user", "content": "sample"}])
            assert _http_json(proxy.url, "POST", "/v1/messages", body, {"X-FuseTap-Agent": agent})[0] == 200
            now += 310 if cause == "ttl_expired" else 1
    assert f"[CAUSE: {cause}]" in output.getvalue()
