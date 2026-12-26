from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import socket
import threading
import time
import zlib

import pytest

from fusetap.breaker import CircuitBreaker
from fusetap.ledger import load_events, summarize_session
from fusetap.models import FuseConfig
from fusetap.proxy import FuseTapProxyServer, ProxyConfig
from test_proxy_contract import BODY, GENERATE, breaker, upstream, serve, post, reply, _http_json


@pytest.mark.parametrize("status", [400, 401, 403, 404, 405, 413, 422, 429, "connect"])
def test_unbilled_retry(upstream, status):
    br = CircuitBreaker("live", config=FuseConfig(max_cost=.4, max_loop=0))
    def reject(handler, req):
        handler._send_json(status, {"error": {"message": "bad"}})
        return True

    with socket.socket() as unused:
        unused.bind(("127.0.0.1", 0))
        upstream.custom_handler = reject
        cfg = serve(upstream, br)
        if status == "connect":
            cfg.config.upstream = "http://127.0.0.1:%s" % unused.getsockname()[1]
        with cfg as proxy:
            code = _http_json(proxy.url, "POST", GENERATE, BODY)[0]
    assert code == (502 if status == "connect" else status)
    upstream.custom_handler = None
    with serve(upstream, br) as proxy:
        assert _http_json(proxy.url, "POST", GENERATE, BODY)[0] == 200
    assert br.state.in_flight_usd == br.state.unsettled_risk_usd == 0
    assert summarize_session("live").counts["model_error"] == 1


@pytest.mark.parametrize("status", [500, 502, "timeout", 400])
def test_ambiguous_or_metered(upstream, breaker, status):
    def respond(handler, req):
        if status == "timeout":
            time.sleep(.2)
            return True
        handler._send_json(status, {"usage": {"output_tokens": 100}} if status == 400 else {})
        return True

    upstream.custom_handler = respond
    server = serve(upstream, breaker)
    server.config.timeout = .08
    with server as proxy:
        assert _http_json(proxy.url, "POST", GENERATE, BODY)[0] == (502 if status == "timeout" else status)
    assert breaker.state.in_flight_usd == 0
    if status == 400:
        assert breaker.total_cost == pytest.approx(.001)
    else:
        assert breaker.state.unsettled_risk_usd >= .25


def test_live_estimate_burst(upstream, breaker):
    barrier = threading.Barrier(10)
    gate = threading.Event()
    decisions = threading.Semaphore(0)

    def respond(handler, req):
        warm = upstream.hit_count == 1
        if not warm:
            decisions.release()
            gate.wait(10)
        handler._send_json(200, {"usage": {"output_tokens": 110 if warm else 25000}})
        return True

    def send(i):
        barrier.wait(10)
        status = _http_json(proxy.url, "POST", GENERATE, dict(BODY, input=str(i)))[0]
        if status == 429:
            decisions.release()
        return status

    upstream.custom_handler = respond
    upstream._server.socket.listen(64)
    with serve(upstream, breaker) as proxy, ThreadPoolExecutor(10) as pool:
        post(proxy, GENERATE, dict(BODY, max_output_tokens=110))
        jobs = [pool.submit(send, i) for i in range(10)]
        try:
            for _ in jobs:
                assert decisions.acquire(timeout=4)
        finally:
            gate.set()
        codes = [job.result() for job in jobs]
    assert (codes.count(200), codes.count(429), breaker.total_cost) == (3, 7, .7511)


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("version", ["v1", "v1beta", "v1alpha"])
def test_google_native(upstream, breaker, stream, version):
    method = "streamGenerateContent?alt=sse" if stream else "generateContent"
    path = f"/{version}/models/gemini-2.5-flash:{method}"
    call = {"functionCall": {"name": "lookup", "args": {"x": "secret"}}}
    data = {"candidates": [{"content": {"parts": [call]}}], "usageMetadata": {"promptTokenCount": 12}}

    def respond(handler, req):
        if stream:
            return reply(handler, b"data: " + json.dumps(data).encode() + b"\n\n")
        handler._send_json(200, data)
        return True

    upstream.custom_handler = respond
    cfg = ProxyConfig(port=0, upstream=upstream.url + "/" + version)
    with FuseTapProxyServer(cfg, breaker) as proxy:
        post(proxy, path, {"contents": []})
    event = load_events("live")[0]
    assert (upstream.requests[0]["path"], len(event.tool_calls)) == (path, 1)
    assert "secret" not in str(event.tool_calls)


@pytest.mark.parametrize("encoding", ["GZIP", "deflate"])
def test_encoded_usage(upstream, breaker, encoding):
    data = b'{"usage":{"input_tokens":42}}'
    raw = gzip.compress(data) if encoding == "GZIP" else zlib.compress(data, wbits=-15)

    def respond(handler, req):
        handler.send_response(200)
        handler.send_header("Content-Encoding", encoding)
        handler.send_header("Content-Length", str(len(raw)))
        handler.end_headers()
        handler.wfile.write(raw)
        return True

    upstream.custom_handler = respond
    with serve(upstream, breaker) as proxy:
        assert post(proxy, GENERATE, BODY) == raw
    assert load_events("live")[0].usage.input_tokens == 42
