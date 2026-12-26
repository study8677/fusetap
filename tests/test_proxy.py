"""End-to-end offline HTTP & SSE streaming tests for FuseTapProxyServer."""

from __future__ import annotations

import http.client
import http.server
import io
import json
import socket
import threading
import time
from pathlib import Path
from typing import Any, Callable
import urllib.parse

import pytest

from fusetap.breaker import CircuitBreaker
from fusetap.ledger import load_events, summarize_session
from fusetap.models import (
    ALERT_CACHE_AVALANCHE,
    FuseConfig,
    FuseReason,
    Provider,
    UsageRecord,
)
from fusetap.pricing import PricingEngine
from fusetap.proxy import FuseTapProxyServer, ProxyConfig


# --------------------------------------------------------------------------- #
# Local Mock Upstream HTTP Server (127.0.0.1:0, zero external network)
# --------------------------------------------------------------------------- #


class _MockUpstreamHTTPServer(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    block_on_close = False


class MockUpstream:
    """Controllable local ThreadingHTTPServer recording every upstream hit."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.hit_count: int = 0
        self.requests: list[dict[str, Any]] = []
        self.custom_handler: Callable[[http.server.BaseHTTPRequestHandler, dict[str, Any]], bool] | None = None
        self.first_chunk_received_by_client = threading.Event()
        self.upstream_saw_first_chunk_ack: bool = False

        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:
                self._dispatch()

            def do_POST(self) -> None:
                self._dispatch()

            def _dispatch(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length > 0 else b""
                parsed = json.loads(raw.decode("utf-8")) if raw else None
                rec = {
                    "method": self.command,
                    "path": self.path,
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                    "json": parsed,
                }
                with outer.lock:
                    outer.hit_count += 1
                    outer.requests.append(rec)
                    handler_fn = outer.custom_handler

                if handler_fn is not None and handler_fn(self, rec):
                    return

                path = urllib.parse.urlsplit(self.path).path
                if self.command == "GET" and path == "/v1/models":
                    self._send_json(200, {"object": "list", "data": [{"id": "gpt-5"}]})
                    return

                is_stream = isinstance(parsed, dict) and bool(parsed.get("stream"))
                if path == "/v1/messages":
                    if is_stream:
                        self._stream_anthropic(parsed)
                    else:
                        self._json_anthropic(parsed)
                elif path == "/v1/chat/completions":
                    if is_stream:
                        self._stream_openai_chat(parsed)
                    else:
                        self._json_openai_chat(parsed)
                elif path == "/v1/responses":
                    if is_stream:
                        self._stream_openai_responses(parsed)
                    else:
                        self._json_openai_responses(parsed)
                else:
                    self._send_json(404, {"error": {"message": "not found"}})

            def _send_json(self, status: int, body_obj: dict[str, Any]) -> None:
                raw_out = json.dumps(body_obj).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw_out)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(raw_out)
                self.wfile.flush()

            def _json_anthropic(self, req: dict[str, Any] | None) -> None:
                model = (req or {}).get("model") or "claude-sonnet-4-5"
                self._send_json(
                    200,
                    {
                        "id": "msg_mock_01",
                        "type": "message",
                        "role": "assistant",
                        "model": model,
                        "content": [
                            {"type": "text", "text": "Checking files."},
                            {
                                "type": "tool_use",
                                "id": "toolu_01",
                                "name": "read_file",
                                "input": {"path": "src/app.py"},
                            },
                        ],
                        "usage": {
                            "input_tokens": 2_000,
                            "cache_read_input_tokens": 18_000,
                            "cache_creation_input_tokens": 0,
                            "output_tokens": 400,
                        },
                    },
                )

            def _stream_anthropic(self, req: dict[str, Any] | None) -> None:
                model = (req or {}).get("model") or "claude-sonnet-4-5"
                self.close_connection = True
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()

                ev_start = {
                    "type": "message_start",
                    "message": {
                        "id": "msg_sse_01",
                        "model": model,
                        "usage": {
                            "input_tokens": 1_500,
                            "cache_read_input_tokens": 25_000,
                            "cache_creation_input_tokens": 0,
                            "output_tokens": 1,
                        },
                    },
                }
                ev_cb_start = {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {
                        "type": "tool_use",
                        "id": "toolu_sse_1",
                        "name": "bash",
                        "input": {},
                    },
                }
                first_batch = (
                    f"event: message_start\ndata: {json.dumps(ev_start)}\n\n"
                    f"event: content_block_start\ndata: {json.dumps(ev_cb_start)}\n\n"
                ).encode("utf-8")
                self.wfile.write(first_batch)
                self.wfile.flush()

                # Wait until client confirms receiving the first chunk (proves unbuffered proxy flush!)
                outer.upstream_saw_first_chunk_ack = outer.first_chunk_received_by_client.wait(
                    timeout=1.5
                )
                time.sleep(0.05)

                ev_cb_delta = {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {
                        "type": "input_json_delta",
                        "partial_json": '{"command": "pytest -q"}',
                    },
                }
                ev_msg_delta = {
                    "type": "message_delta",
                    "delta": {"stop_reason": "tool_use"},
                    "usage": {"output_tokens": 350},
                }
                tail_batch = (
                    f"event: content_block_delta\ndata: {json.dumps(ev_cb_delta)}\n\n"
                    f"event: message_delta\ndata: {json.dumps(ev_msg_delta)}\n\n"
                    "event: message_stop\ndata: {\"type\": \"message_stop\"}\n\n"
                ).encode("utf-8")
                self.wfile.write(tail_batch)
                self.wfile.flush()

            def _json_openai_chat(self, req: dict[str, Any] | None) -> None:
                model = (req or {}).get("model") or "gpt-5"
                self._send_json(
                    200,
                    {
                        "id": "chatcmpl_01",
                        "object": "chat.completion",
                        "model": model,
                        "choices": [
                            {
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "content": None,
                                    "tool_calls": [
                                        {
                                            "id": "call_01",
                                            "type": "function",
                                            "function": {
                                                "name": "grep_search",
                                                "arguments": '{"query": "CircuitBreaker"}',
                                            },
                                        }
                                    ],
                                },
                                "finish_reason": "tool_calls",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": 20_000,
                            "completion_tokens": 500,
                            "prompt_tokens_details": {"cached_tokens": 16_000},
                        },
                    },
                )

            def _stream_openai_chat(self, req: dict[str, Any] | None) -> None:
                model = (req or {}).get("model") or "gpt-5"
                self.close_connection = True
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()

                chunks = [
                    {
                        "id": "chatcmpl_sse",
                        "model": model,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "id": "call_sse",
                                            "type": "function",
                                            "function": {"name": "edit_file", "arguments": '{"path":'},
                                        }
                                    ]
                                },
                            }
                        ],
                    },
                    {
                        "id": "chatcmpl_sse",
                        "model": model,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {
                                    "tool_calls": [
                                        {"index": 0, "function": {"arguments": '"main.py"}'}}
                                    ]
                                },
                            }
                        ],
                    },
                    {
                        "id": "chatcmpl_sse",
                        "model": model,
                        "choices": [],
                        "usage": {
                            "prompt_tokens": 30_000,
                            "completion_tokens": 800,
                            "prompt_tokens_details": {"cached_tokens": 24_000},
                        },
                    },
                ]
                for c in chunks:
                    self.wfile.write(f"data: {json.dumps(c)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

            def _json_openai_responses(self, req: dict[str, Any] | None) -> None:
                model = (req or {}).get("model") or "gpt-5-codex"
                self._send_json(
                    200,
                    {
                        "id": "resp_01",
                        "object": "response",
                        "model": model,
                        "output": [
                            {
                                "type": "function_call",
                                "id": "fc_01",
                                "call_id": "call_r1",
                                "name": "run_tests",
                                "arguments": '{"suite": "unit"}',
                            }
                        ],
                        "usage": {
                            "input_tokens": 15_000,
                            "output_tokens": 600,
                            "input_tokens_details": {"cached_tokens": 12_000},
                        },
                    },
                )

            def _stream_openai_responses(self, req: dict[str, Any] | None) -> None:
                model = (req or {}).get("model") or "gpt-5-codex"
                self.close_connection = True
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()

                events = [
                    {"type": "response.created", "response": {"id": "resp_sse", "model": model}},
                    {
                        "type": "response.output_item.added",
                        "output_index": 0,
                        "item": {
                            "type": "function_call",
                            "id": "fc_sse",
                            "name": "shell",
                            "arguments": "",
                        },
                    },
                    {
                        "type": "response.function_call_arguments.delta",
                        "item_id": "fc_sse",
                        "output_index": 0,
                        "delta": '{"cmd": "ls"}',
                    },
                    {
                        "type": "response.completed",
                        "response": {
                            "id": "resp_sse",
                            "model": model,
                            "output": [
                                {
                                    "type": "function_call",
                                    "id": "fc_sse",
                                    "name": "shell",
                                    "arguments": '{"cmd": "ls"}',
                                }
                            ],
                            "usage": {
                                "input_tokens": 18_000,
                                "output_tokens": 450,
                                "input_tokens_details": {"cached_tokens": 15_000},
                            },
                        },
                    },
                ]
                for ev in events:
                    self.wfile.write(
                        f"event: {ev['type']}\ndata: {json.dumps(ev)}\n\n".encode("utf-8")
                    )
                    self.wfile.flush()

        self._server = _MockUpstreamHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(
            target=self._server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
        )
        self._thread.start()

    @property
    def url(self) -> str:
        host, port = self._server.server_address
        return f"http://{host}:{port}"

    def close(self) -> None:
        self._server.shutdown()
        self._thread.join(timeout=3.0)
        self._server.server_close()


@pytest.fixture
def mock_upstream() -> MockUpstream:
    up = MockUpstream()
    yield up
    up.close()


def _http_json(
    proxy_url: str,
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], dict[str, Any]]:
    parsed = urllib.parse.urlsplit(proxy_url)
    conn = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=5.0)
    try:
        req_headers = {"Content-Type": "application/json"}
        if headers:
            req_headers.update(headers)
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        conn.request(method, path, body=body, headers=req_headers)
        resp = conn.getresponse()
        raw = resp.read()
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, resp_headers, json.loads(raw.decode("utf-8"))
    finally:
        conn.close()


# --------------------------------------------------------------------------- #
# Proxy Test Cases
# --------------------------------------------------------------------------- #


class TestFuseTapProxyServer:
    """Comprehensive tests for local proxy forwarding, SSE streaming, and 429 fuses."""

    def test_anthropic_non_streaming_and_early_flushed_sse_streaming(
        self, tmp_path: Path, mock_upstream: MockUpstream
    ) -> None:
        breaker = CircuitBreaker(
            "anth-proxy",
            config=FuseConfig(max_cost=10.0, max_rate_per_min=0.0, max_loop=5),
            base_dir=tmp_path,
            engine=PricingEngine(load_env=False),
        )
        p_cfg = ProxyConfig(host="127.0.0.1", port=0, upstream=mock_upstream.url)
        status_buf = io.StringIO()

        with FuseTapProxyServer(p_cfg, breaker, status_stream=status_buf) as proxy:
            # 1. Non-streaming POST /v1/messages
            status, _, data = _http_json(
                proxy.url,
                "POST",
                "/v1/messages",
                {
                    "model": "claude-sonnet-4-5",
                    "stream": False,
                    "messages": [{"role": "user", "content": "Inspect src/app.py"}],
                },
            )
            assert status == 200
            assert data["id"] == "msg_mock_01"

            # 2. SSE streaming POST /v1/messages — assert first chunk flushes BEFORE final chunk!
            parsed = urllib.parse.urlsplit(proxy.url)
            conn = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=5.0)
            try:
                req_body = json.dumps(
                    {
                        "model": "claude-sonnet-4-5",
                        "stream": True,
                        "messages": [{"role": "user", "content": "Run pytest now"}],
                    }
                ).encode("utf-8")
                conn.request(
                    "POST",
                    "/v1/messages",
                    body=req_body,
                    headers={"Content-Type": "application/json"},
                )
                resp = conn.getresponse()
                assert resp.status == 200
                assert "text/event-stream" in (resp.getheader("Content-Type") or "")

                sse_lines: list[str] = []
                t_first: float | None = None
                while True:
                    raw_line = resp.fp.readline()
                    if not raw_line:
                        break
                    decoded = raw_line.decode("utf-8").rstrip("\r\n")
                    if decoded:
                        sse_lines.append(decoded)
                        if t_first is None and "message_start" in decoded:
                            t_first = time.monotonic()
                            mock_upstream.first_chunk_received_by_client.set()
                t_end = time.monotonic()
            finally:
                conn.close()

            assert t_first is not None
            # Handshake proves first SSE chunk reached client BEFORE upstream sent tail chunks
            assert mock_upstream.upstream_saw_first_chunk_ack is True
            assert (t_end - t_first) >= 0.04
            assert any("message_stop" in line for line in sse_lines)

        events = load_events("anth-proxy", base_dir=tmp_path)
        assert len(events) == 2

        ev_json, ev_sse = events[0], events[1]
        assert ev_json.provider is Provider.ANTHROPIC
        assert ev_json.streaming is False
        assert ev_json.usage == UsageRecord(
            input_tokens=2_000, output_tokens=400, cache_read_tokens=18_000, cache_creation_tokens=0
        )
        assert len(ev_json.tool_calls) == 1 and ev_json.tool_calls[0].startswith("read_file:")

        assert ev_sse.streaming is True
        # merge_max across message_start (input=1500, cache_read=25000, output=1) + message_delta (output=350)
        assert ev_sse.usage == UsageRecord(
            input_tokens=1_500, output_tokens=350, cache_read_tokens=25_000, cache_creation_tokens=0
        )
        assert len(ev_sse.tool_calls) == 1 and ev_sse.tool_calls[0].startswith("bash:")
        assert ev_sse.cost.total_cost > 0.0
        assert ev_sse.cost.cache_savings > 0.0

    def test_openai_chat_completions_and_responses_json_and_sse(
        self, tmp_path: Path, mock_upstream: MockUpstream
    ) -> None:
        breaker = CircuitBreaker(
            "oai-proxy",
            config=FuseConfig(max_cost=10.0, max_rate_per_min=0.0, max_loop=10),
            base_dir=tmp_path,
            engine=PricingEngine(load_env=False),
        )
        p_cfg = ProxyConfig(
            host="127.0.0.1", port=0, upstream=mock_upstream.url, inject_stream_usage=True
        )

        with FuseTapProxyServer(p_cfg, breaker, status_stream=io.StringIO()) as proxy:
            # 1. /v1/chat/completions non-streaming
            st1, _, d1 = _http_json(
                proxy.url,
                "POST",
                "/v1/chat/completions",
                {"model": "gpt-5", "messages": [{"role": "user", "content": "Search breaker"}]},
            )
            assert st1 == 200 and d1["id"] == "chatcmpl_01"

            # 2. /v1/chat/completions SSE streaming (omitting stream_options -> proxy injects include_usage!)
            parsed = urllib.parse.urlsplit(proxy.url)
            conn = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=5.0)
            try:
                conn.request(
                    "POST",
                    "/v1/chat/completions",
                    body=json.dumps(
                        {
                            "model": "gpt-5",
                            "stream": True,
                            "messages": [{"role": "user", "content": "Edit main.py"}],
                        }
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                resp = conn.getresponse()
                assert resp.status == 200
                stream_text = resp.read().decode("utf-8")
                assert "[DONE]" in stream_text
            finally:
                conn.close()

            # Verify proxy injected stream_options.include_usage=True on upstream request #2
            assert mock_upstream.requests[1]["json"]["stream_options"] == {"include_usage": True}

            # 3. /v1/responses non-streaming
            st3, _, d3 = _http_json(
                proxy.url,
                "POST",
                "/v1/responses",
                {"model": "gpt-5-codex", "input": "Run unit tests"},
            )
            assert st3 == 200 and d3["id"] == "resp_01"

            # 4. /v1/responses SSE streaming
            conn2 = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=5.0)
            try:
                conn2.request(
                    "POST",
                    "/v1/responses",
                    body=json.dumps(
                        {"model": "gpt-5-codex", "stream": True, "input": "List workspace"}
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                resp2 = conn2.getresponse()
                assert resp2.status == 200
                resp2_text = resp2.read().decode("utf-8")
                assert "response.completed" in resp2_text
            finally:
                conn2.close()

        events = load_events("oai-proxy", base_dir=tmp_path)
        assert len(events) == 4

        # Chat JSON: 20k prompt - 16k cached = 4k uncached input
        assert events[0].usage.input_tokens == 4_000
        assert events[0].usage.cache_read_tokens == 16_000
        assert events[0].usage.output_tokens == 500
        assert events[0].tool_calls[0].startswith("grep_search:")

        # Chat SSE: 30k prompt - 24k cached = 6k uncached input
        assert events[1].streaming is True
        assert events[1].usage.input_tokens == 6_000
        assert events[1].usage.cache_read_tokens == 24_000
        assert events[1].usage.output_tokens == 800
        assert events[1].tool_calls[0].startswith("edit_file:")

        # Responses JSON: 15k input - 12k cached = 3k uncached
        assert events[2].usage.input_tokens == 3_000
        assert events[2].usage.cache_read_tokens == 12_000
        assert events[2].tool_calls[0].startswith("run_tests:")

        # Responses SSE: 18k input - 15k cached = 3k uncached
        assert events[3].streaming is True
        assert events[3].usage.input_tokens == 3_000
        assert events[3].usage.cache_read_tokens == 15_000
        assert events[3].usage.output_tokens == 450
        assert events[3].tool_calls[0].startswith("shell:")

    def test_cache_avalanche_recorded_through_proxy(
        self, tmp_path: Path, mock_upstream: MockUpstream
    ) -> None:
        call_idx = {"n": 0}

        def avalanche_handler(
            handler: http.server.BaseHTTPRequestHandler, rec: dict[str, Any]
        ) -> bool:
            call_idx["n"] += 1
            if call_idx["n"] == 1:
                usage = {
                    "input_tokens": 5_000,
                    "cache_read_input_tokens": 45_000,
                    "cache_creation_input_tokens": 0,
                    "output_tokens": 400,
                }
            else:
                usage = {
                    "input_tokens": 2_000,
                    "cache_read_input_tokens": 0,
                    "cache_creation_input_tokens": 48_000,
                    "output_tokens": 400,
                }
            body = json.dumps(
                {"id": f"msg_{call_idx['n']}", "model": "claude-sonnet-4-5", "usage": usage}
            ).encode("utf-8")
            handler.send_response(200)
            handler.send_header("Content-Type", "application/json")
            handler.send_header("Content-Length", str(len(body)))
            handler.send_header("Connection", "close")
            handler.end_headers()
            handler.wfile.write(body)
            return True

        mock_upstream.custom_handler = avalanche_handler
        breaker = CircuitBreaker(
            "avalanche-proxy",
            config=FuseConfig(max_cost=10.0, max_rate_per_min=0.0, max_loop=10),
            base_dir=tmp_path,
            engine=PricingEngine(load_env=False),
        )

        with FuseTapProxyServer(
            ProxyConfig(host="127.0.0.1", port=0, upstream=mock_upstream.url),
            breaker,
            status_stream=io.StringIO(),
        ) as proxy:
            for turn in (1, 2):
                st, _, _ = _http_json(
                    proxy.url,
                    "POST",
                    "/v1/messages",
                    {
                        "model": "claude-sonnet-4-5",
                        "messages": [{"role": "user", "content": f"Turn {turn}"}],
                    },
                )
                assert st == 200

        summary = summarize_session("avalanche-proxy", base_dir=tmp_path)
        assert summary.cache_avalanche_count == 1
        events = load_events("avalanche-proxy", base_dir=tmp_path)
        assert any(a.kind == ALERT_CACHE_AVALANCHE for a in events[1].alerts)

    def test_budget_fuse_returns_429_without_hitting_upstream(
        self, tmp_path: Path, mock_upstream: MockUpstream
    ) -> None:
        # Tight budget: $0.05. Default mock Anthropic response costs:
        # 2k * $3/M ($0.006) + 18k * $0.30/M ($0.0054) + 400 * $15/M ($0.006) = $0.0174/req.
        # Set max_cost = $0.015 so 1st request trips budget_exceeded!
        breaker = CircuitBreaker(
            "budget-429",
            config=FuseConfig(max_cost=0.015, max_rate_per_min=0.0, max_loop=10),
            base_dir=tmp_path,
            engine=PricingEngine(load_env=False),
        )

        with FuseTapProxyServer(
            ProxyConfig(host="127.0.0.1", port=0, upstream=mock_upstream.url),
            breaker,
            status_stream=io.StringIO(),
        ) as proxy:
            st1, _, _ = _http_json(
                proxy.url,
                "POST",
                "/v1/messages",
                {"model": "claude-sonnet-4-5", "messages": [{"role": "user", "content": "Req 1"}]},
            )
            assert st1 == 200
            assert mock_upstream.hit_count == 1
            assert breaker.tripped is True

            # 2nd request must be blocked locally with HTTP 429 WITHOUT hitting upstream!
            st2, headers2, body2 = _http_json(
                proxy.url,
                "POST",
                "/v1/messages",
                {"model": "claude-sonnet-4-5", "messages": [{"role": "user", "content": "Req 2"}]},
            )
            assert st2 == 429
            assert mock_upstream.hit_count == 1  # UNCHANGED!
            assert headers2.get("x-fusetap-tripped") == "true"
            assert headers2.get("x-fusetap-reason") == "budget_exceeded"
            assert body2["type"] == "error"
            err = body2["error"]
            assert err["type"] == "fusetap_circuit_open"
            assert err["reason"] == "budget_exceeded"
            assert err["current_cost_usd"] > 0.015
            assert err["max_cost_usd"] == pytest.approx(0.015)
            assert err["blocked_count"] == 1
            assert err["estimated_stop_loss_usd"] > 0.0
            assert isinstance(err["suggested_actions"], list) and err["suggested_actions"]

    def test_loop_fuse_returns_429_without_hitting_upstream(
        self, tmp_path: Path, mock_upstream: MockUpstream
    ) -> None:
        breaker = CircuitBreaker(
            "loop-429",
            config=FuseConfig(max_cost=10.0, max_rate_per_min=0.0, max_loop=3),
            base_dir=tmp_path,
            engine=PricingEngine(load_env=False),
        )
        identical_payload = {
            "model": "gpt-5",
            "messages": [{"role": "user", "content": "Retry identical failing step"}],
        }

        with FuseTapProxyServer(
            ProxyConfig(host="127.0.0.1", port=0, upstream=mock_upstream.url),
            breaker,
            status_stream=io.StringIO(),
        ) as proxy:
            for _ in range(2):
                st, _, _ = _http_json(proxy.url, "POST", "/v1/chat/completions", identical_payload)
                assert st == 200
            assert mock_upstream.hit_count == 2

            # 3rd identical request is caught pre-flight by LoopDetector.peek -> 429 without upstream hit!
            st3, headers3, body3 = _http_json(
                proxy.url, "POST", "/v1/chat/completions", identical_payload
            )
            assert st3 == 429
            assert mock_upstream.hit_count == 2  # UNCHANGED!
            assert headers3.get("x-fusetap-tripped") == "true"
            assert headers3.get("x-fusetap-reason") == "loop_detected"
            assert body3["error"]["reason"] == "loop_detected"

    def test_warn_only_allows_requests_despite_exceeding_limits(
        self, tmp_path: Path, mock_upstream: MockUpstream
    ) -> None:
        breaker = CircuitBreaker(
            "warn-proxy",
            config=FuseConfig(max_cost=0.001, max_rate_per_min=0.0, max_loop=2, warn_only=True),
            base_dir=tmp_path,
            engine=PricingEngine(load_env=False),
        )
        payload = {"model": "claude-sonnet-4-5", "messages": [{"role": "user", "content": "Same"}]}

        with FuseTapProxyServer(
            ProxyConfig(host="127.0.0.1", port=0, upstream=mock_upstream.url),
            breaker,
            status_stream=io.StringIO(),
        ) as proxy:
            for _ in range(3):
                st, _, _ = _http_json(proxy.url, "POST", "/v1/messages", payload)
                assert st == 200
            assert mock_upstream.hit_count == 3
            assert breaker.tripped is True
            assert breaker.state.blocked_count == 0

    def test_health_status_passthrough_and_502_on_unreachable_upstream(
        self, tmp_path: Path, mock_upstream: MockUpstream
    ) -> None:
        breaker = CircuitBreaker(
            "ctrl-proxy",
            config=FuseConfig(max_cost=5.0),
            base_dir=tmp_path,
            engine=PricingEngine(load_env=False),
        )
        with FuseTapProxyServer(
            ProxyConfig(host="127.0.0.1", port=0, upstream=mock_upstream.url),
            breaker,
            status_stream=io.StringIO(),
        ) as proxy:
            st_h, _, health = _http_json(proxy.url, "GET", "/_fusetap/health")
            assert st_h == 200
            assert health == {"ok": True, "session_id": "ctrl-proxy", "tripped": False}

            assert _http_json(proxy.url, "GET", "/_fusetap/status")[0] == 403
            st_s, _, status_data = _http_json(
                proxy.url, "GET", "/_fusetap/status",
                headers={"Authorization": "Bearer " + proxy.token},
            )
            assert st_s == 200
            assert status_data["session_id"] == "ctrl-proxy"
            assert "state" in status_data and "config" in status_data

            # Transparent GET /v1/models passthrough
            st_m, _, models_data = _http_json(proxy.url, "GET", "/v1/models")
            assert st_m == 200
            assert models_data["data"][0]["id"] == "gpt-5"

        # Find a guaranteed closed local port (bind ephemeral socket and close it)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            dead_port = s.getsockname()[1]

        dead_breaker = CircuitBreaker("dead-up", base_dir=tmp_path, engine=PricingEngine(load_env=False))
        with FuseTapProxyServer(
            ProxyConfig(host="127.0.0.1", port=0, upstream=f"http://127.0.0.1:{dead_port}", timeout=1.0),
            dead_breaker,
            status_stream=io.StringIO(),
        ) as bad_proxy:
            st_502, _, err_502 = _http_json(
                bad_proxy.url,
                "POST",
                "/v1/messages",
                {"model": "claude-sonnet-4-5", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert st_502 == 502
            assert err_502["error"]["type"] == "fusetap_upstream_error"
