"""Local transparent HTTP reverse proxy for FuseTap.

Intercepts Anthropic (``/v1/messages``) and OpenAI (``/v1/chat/completions``,
``/v1/responses``) traffic using Python's standard library only:

* Pre-request interception against :class:`fusetap.breaker.CircuitBreaker` —
  returns HTTP 429 immediately without touching upstream when the fuse is open.
* Transparent forwarding for both non-streaming JSON and real-time SSE
  (``text/event-stream``) responses, flushing every SSE line to the client as
  soon as it arrives from upstream while incrementally parsing token usage and
  tool calls.
* Built-in ``GET /_fusetap/health`` and ``GET /_fusetap/status`` endpoints.
"""

from __future__ import annotations

import datetime
import gzip
import http.client
import http.server
import json
import ssl
import sys
import threading
import time
import urllib.parse
import zlib
from dataclasses import dataclass
from typing import Any, Mapping, TextIO

from .breaker import CircuitBreaker
from .detector import (
    compute_error_signature,
    compute_request_fingerprint,
    normalize_tool_calls,
)
from .models import (
    ALERT_BUDGET_WARNING,
    ALERT_CACHE_AVALANCHE,
    ALERT_FUSE_TRIPPED,
    ALERT_LOOP_DETECTED,
    BreakerDecision,
    FuseReason,
    Provider,
    RequestEvent,
    UsageRecord,
    extract_usage,
    extract_usage_from_anthropic,
    extract_usage_from_openai,
)
from .pricing import infer_provider

#: Hop-by-hop headers (RFC 7230) that must never be forwarded across proxy hops.
HOP_BY_HOP_HEADERS: frozenset[str] = frozenset(
    {
        "host",
        "connection",
        "keep-alive",
        "proxy-connection",
        "proxy-authenticate",
        "proxy-authorization",
        "transfer-encoding",
        "te",
        "trailer",
        "upgrade",
        "content-length",
    }
)

_ANTHROPIC_PREFIXES = ("/v1/messages",)
_OPENAI_PATHS = ("/v1/chat/completions", "/v1/responses")
_OPENAI_CHAT_PATHS = ("/v1/chat/completions", "/chat/completions")

_CLIENT_DISCONNECT_ERRORS = (
    BrokenPipeError,
    ConnectionResetError,
    ConnectionAbortedError,
    OSError,
)


@dataclass
class ProxyConfig:
    """Configuration for :class:`FuseTapProxyServer`."""

    host: str = "127.0.0.1"
    port: int = 8787
    upstream: str = ""
    openai_upstream: str = "https://api.openai.com"
    anthropic_upstream: str = "https://api.anthropic.com"
    timeout: float = 120.0
    inject_stream_usage: bool = True


# --------------------------------------------------------------------------- #
# Protocol & payload helpers
# --------------------------------------------------------------------------- #


def _clean_path(raw_path: str) -> str:
    """Return the path component of a request target without query string."""
    return urllib.parse.urlsplit(raw_path).path or "/"


def _detect_provider(
    path: str, headers: Mapping[str, str], model: str = ""
) -> Provider:
    """Classify the upstream provider from endpoint path, headers, or model."""
    norm = path.rstrip("/") or "/"
    if norm == "/v1/messages" or norm.startswith("/v1/messages/") or norm == "/messages":
        return Provider.ANTHROPIC
    if (
        norm in _OPENAI_PATHS
        or norm.startswith("/v1/chat/completions/")
        or norm.startswith("/v1/responses/")
        or norm in ("/chat/completions", "/responses")
    ):
        return Provider.OPENAI

    inferred = infer_provider(model=model, endpoint=norm)
    if inferred is not Provider.UNKNOWN:
        return inferred

    lower_headers = {k.lower(): v for k, v in headers.items()}
    if "anthropic-version" in lower_headers or "anthropic-beta" in lower_headers:
        return Provider.ANTHROPIC
    if "x-api-key" in lower_headers and "authorization" not in lower_headers:
        return Provider.ANTHROPIC
    if "authorization" in lower_headers:
        return Provider.OPENAI
    return Provider.UNKNOWN


def _is_llm_endpoint(method: str, path: str) -> bool:
    """Return True if ``(method, path)`` is an LLM generation POST endpoint."""
    if method.upper() != "POST":
        return False
    norm = path.rstrip("/") or "/"
    if norm == "/v1/messages" or (
        norm.startswith("/v1/messages/") and not norm.endswith("/count_tokens")
    ):
        return True
    if norm == "/messages":
        return True
    if norm in _OPENAI_PATHS or norm in ("/chat/completions", "/responses"):
        return True
    if norm.startswith("/v1/chat/completions/") or norm.startswith("/v1/responses/"):
        return True
    return False


def _resolve_upstream(config: ProxyConfig, provider: Provider) -> str:
    """Pick the upstream base URL for a request."""
    if config.upstream:
        return config.upstream
    if provider is Provider.ANTHROPIC:
        return config.anthropic_upstream
    if provider is Provider.OPENAI:
        return config.openai_upstream
    return config.openai_upstream


def _join_upstream_path(base_path: str, request_target: str) -> str:
    """Join an upstream URL's base path with the client's request target."""
    base = base_path.rstrip("/")
    req = request_target if request_target.startswith("/") else "/" + request_target
    if not base:
        return req or "/"
    req_only_path = urllib.parse.urlsplit(req).path
    if req_only_path == base or req_only_path.startswith(base + "/"):
        return req
    return base + req


def _parse_connection_tokens(headers: list[tuple[str, str]]) -> set[str]:
    """Extract extra hop-by-hop header names listed in ``Connection`` headers."""
    extra: set[str] = set()
    for name, value in headers:
        if name.lower() == "connection":
            for token in value.split(","):
                tok = token.strip().lower()
                if tok:
                    extra.add(tok)
    return extra


def _decompress_body(raw: bytes, content_encoding: str) -> bytes:
    """Decompress gzip/deflate response bytes for JSON inspection."""
    if not raw:
        return raw
    enc = (content_encoding or "").lower()
    if "gzip" in enc or raw[:2] == b"\x1f\x8b":
        try:
            return gzip.decompress(raw)
        except (OSError, EOFError, zlib.error):
            return raw
    if "deflate" in enc:
        for wbits in (zlib.MAX_WBITS, -zlib.MAX_WBITS):
            try:
                return zlib.decompress(raw, wbits)
            except zlib.error:
                continue
    return raw


def _try_parse_json(raw: bytes) -> Any:
    """Best-effort UTF-8 JSON parse; returns None on failure."""
    if not raw:
        return None
    try:
        return json.loads(raw.decode("utf-8", errors="replace"))
    except ValueError:
        return None


def _extract_text_content(content: Any) -> str:
    """Flatten string or Anthropic/OpenAI content-block lists into text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping):
                txt = item.get("text") or item.get("content")
                if isinstance(txt, str):
                    parts.append(txt)
        return "\n".join(parts)
    if isinstance(content, Mapping):
        return json.dumps(content, ensure_ascii=False, sort_keys=True)
    return str(content) if content is not None else ""


def _looks_like_tool_error_text(text: str) -> Any:
    """Return an error payload if a tool output clearly indicates failure."""
    stripped = text.strip()
    if not stripped:
        return None
    if stripped[:1] == "{":
        try:
            obj = json.loads(stripped)
            if isinstance(obj, Mapping):
                if obj.get("is_error") is True or obj.get("error"):
                    return obj
                if obj.get("ok") is False and (obj.get("message") or obj.get("stderr")):
                    return obj
        except ValueError:
            pass
    lower = stripped.lower()
    if lower.startswith(("error:", "traceback (most recent call last):", "fatal:")):
        return stripped
    return None


def _extract_request_error_signature(req_json: Mapping[str, Any]) -> str:
    """Extract an error signature from the latest tool result in a request, if failing.

    Only inspects the trailing user/tool turn so historical resolved errors do
    not re-trigger loop detection on subsequent turns.
    """
    messages = req_json.get("messages")
    if isinstance(messages, list) and messages:
        # Anthropic: last message is role="user" with tool_result content blocks
        last = messages[-1]
        if isinstance(last, Mapping):
            role = str(last.get("role") or "").lower()
            if role == "user" and isinstance(last.get("content"), list):
                err_texts: list[str] = []
                for block in last["content"]:
                    if (
                        isinstance(block, Mapping)
                        and block.get("type") == "tool_result"
                        and block.get("is_error") is True
                    ):
                        err_texts.append(_extract_text_content(block.get("content")))
                if err_texts:
                    return compute_error_signature(error="\n".join(err_texts))
            elif role in ("tool", "function"):
                # OpenAI Chat Completions: check contiguous trailing tool messages
                err_items: list[str] = []
                for msg in reversed(messages):
                    if not isinstance(msg, Mapping):
                        break
                    if str(msg.get("role") or "").lower() not in ("tool", "function"):
                        break
                    txt = _extract_text_content(msg.get("content"))
                    err_val = _looks_like_tool_error_text(txt)
                    if err_val is not None:
                        err_items.append(
                            err_val if isinstance(err_val, str) else json.dumps(err_val, sort_keys=True)
                        )
                if err_items:
                    return compute_error_signature(error="\n".join(reversed(err_items)))

    # OpenAI Responses API: input list with trailing function_call_output items
    inp = req_json.get("input")
    if isinstance(inp, list) and inp:
        err_items = []
        for item in reversed(inp):
            if not isinstance(item, Mapping):
                break
            itype = str(item.get("type") or "")
            if itype not in ("function_call_output", "custom_tool_call_output"):
                break
            out_text = _extract_text_content(item.get("output"))
            if item.get("is_error") is True:
                err_items.append(out_text or "tool_error")
            else:
                err_val = _looks_like_tool_error_text(out_text)
                if err_val is not None:
                    err_items.append(
                        err_val if isinstance(err_val, str) else json.dumps(err_val, sort_keys=True)
                    )
        if err_items:
            return compute_error_signature(error="\n".join(reversed(err_items)))

    return ""


def _extract_response_tool_calls(provider: Provider, data: Mapping[str, Any]) -> list[str]:
    """Extract normalized tool calls from a non-streaming LLM response body."""
    raw_calls: list[Any] = []

    # Anthropic Messages: content[].type == "tool_use"
    content = data.get("content")
    if isinstance(content, list):
        for block in content:
            if isinstance(block, Mapping) and block.get("type") == "tool_use":
                raw_calls.append(block)

    # OpenAI Chat Completions: choices[].message.tool_calls / function_call
    choices = data.get("choices")
    if isinstance(choices, list):
        for choice in choices:
            if not isinstance(choice, Mapping):
                continue
            msg = choice.get("message")
            if not isinstance(msg, Mapping):
                continue
            tcs = msg.get("tool_calls")
            if isinstance(tcs, list):
                raw_calls.extend(tcs)
            fc = msg.get("function_call")
            if isinstance(fc, Mapping):
                raw_calls.append(fc)

    # OpenAI Responses API: output[].type == "function_call"
    output = data.get("output")
    if isinstance(output, list):
        for item in output:
            if isinstance(item, Mapping) and item.get("type") in (
                "function_call",
                "custom_tool_call",
            ):
                raw_calls.append(item)

    return normalize_tool_calls(raw_calls)


# --------------------------------------------------------------------------- #
# Incremental SSE parser
# --------------------------------------------------------------------------- #


class _SSEAccumulator:
    """Incrementally extracts model, usage, tool calls, and errors from SSE lines."""

    def __init__(self, provider: Provider, initial_model: str = "") -> None:
        self.provider = provider
        self.model = initial_model
        self.usage = UsageRecord()
        self.error_signature: str = ""

        # Multi-line data buffer (for rare multi-line SSE data blocks)
        self._data_lines: list[str] = []

        # Anthropic content_block tool_use assembly: index -> dict
        self._anthropic_tools: dict[int, dict[str, Any]] = {}
        # OpenAI Chat Completions delta tool_calls: (choice_idx, tc_idx) -> dict
        self._openai_chat_tools: dict[tuple[int, int], dict[str, str]] = {}
        # OpenAI Responses API function_call assembly: key -> dict
        self._openai_resp_tools: dict[str, dict[str, Any]] = {}
        self._openai_resp_order: list[str] = []

    def feed_line(self, raw_line: bytes) -> None:
        """Feed one raw SSE line (preserving incremental parsing)."""
        line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
        if not line:
            if self._data_lines:
                joined = "\n".join(self._data_lines)
                self._data_lines.clear()
                self._consume_data(joined)
            return
        if line.startswith(":"):
            return
        if line.startswith("data:"):
            payload = line[5:]
            if payload.startswith(" "):
                payload = payload[1:]
            stripped = payload.strip()
            if not stripped or stripped == "[DONE]":
                self._data_lines.clear()
                return
            # Fast path: standard single-line JSON SSE event
            if not self._data_lines:
                try:
                    obj = json.loads(stripped)
                except ValueError:
                    self._data_lines.append(payload)
                    return
                if isinstance(obj, Mapping):
                    self._consume_payload(obj)
                return
            self._data_lines.append(payload)

    def flush(self) -> None:
        """Flush any buffered multi-line SSE data on EOF."""
        if self._data_lines:
            joined = "\n".join(self._data_lines)
            self._data_lines.clear()
            self._consume_data(joined)

    def _consume_data(self, data_str: str) -> None:
        stripped = data_str.strip()
        if not stripped or stripped == "[DONE]":
            return
        try:
            obj = json.loads(stripped)
        except ValueError:
            return
        if isinstance(obj, Mapping):
            self._consume_payload(obj)

    def _consume_payload(self, obj: Mapping[str, Any]) -> None:
        ev_type = obj.get("type")

        # --- Anthropic SSE events ---
        if ev_type == "message_start":
            msg = obj.get("message")
            if isinstance(msg, Mapping):
                if msg.get("model"):
                    self.model = str(msg["model"])
                if isinstance(msg.get("usage"), Mapping):
                    self.usage = self.usage.merge_max(extract_usage_from_anthropic(obj))
            return

        if ev_type == "content_block_start":
            cb = obj.get("content_block")
            if isinstance(cb, Mapping) and cb.get("type") == "tool_use":
                idx = int(obj.get("index", len(self._anthropic_tools)))
                self._anthropic_tools[idx] = {
                    "name": str(cb.get("name") or "tool"),
                    "input": cb.get("input"),
                    "json_parts": [],
                }
            return

        if ev_type == "content_block_delta":
            delta = obj.get("delta")
            if isinstance(delta, Mapping) and delta.get("type") == "input_json_delta":
                idx = int(obj.get("index", 0))
                slot = self._anthropic_tools.get(idx)
                if slot is not None:
                    part = delta.get("partial_json")
                    if isinstance(part, str):
                        slot["json_parts"].append(part)
            return

        if ev_type == "message_delta":
            if isinstance(obj.get("usage"), Mapping):
                self.usage = self.usage.merge_max(extract_usage_from_anthropic(obj))
            return

        # --- OpenAI Responses API SSE events ---
        if isinstance(ev_type, str) and ev_type.startswith("response."):
            self._consume_responses_event(ev_type, obj)
            return

        # --- SSE error event (Anthropic / OpenAI) ---
        if ev_type == "error" or (isinstance(obj.get("error"), Mapping) and "choices" not in obj):
            self.error_signature = compute_error_signature(error=obj)
            return

        # --- OpenAI Chat Completions SSE chunk ---
        if obj.get("model"):
            self.model = str(obj["model"])
        if isinstance(obj.get("usage"), Mapping):
            if self.provider is Provider.ANTHROPIC:
                self.usage = self.usage.merge_max(extract_usage_from_anthropic(obj))
            else:
                self.usage = self.usage.merge_max(extract_usage_from_openai(obj))

        choices = obj.get("choices")
        if isinstance(choices, list):
            for c_pos, choice in enumerate(choices):
                if not isinstance(choice, Mapping):
                    continue
                c_idx = int(choice.get("index", c_pos))
                delta = choice.get("delta")
                if not isinstance(delta, Mapping):
                    continue
                tcs = delta.get("tool_calls")
                if isinstance(tcs, list):
                    for tc_pos, tc in enumerate(tcs):
                        if not isinstance(tc, Mapping):
                            continue
                        tc_idx = int(tc.get("index", tc_pos))
                        key = (c_idx, tc_idx)
                        slot = self._openai_chat_tools.setdefault(
                            key, {"name": "", "arguments": ""}
                        )
                        fn = tc.get("function")
                        if isinstance(fn, Mapping):
                            if fn.get("name"):
                                slot["name"] += str(fn["name"])
                            if fn.get("arguments"):
                                slot["arguments"] += str(fn["arguments"])
                fc = delta.get("function_call")
                if isinstance(fc, Mapping):
                    key = (c_idx, -1)
                    slot = self._openai_chat_tools.setdefault(
                        key, {"name": "", "arguments": ""}
                    )
                    if fc.get("name"):
                        slot["name"] += str(fc["name"])
                    if fc.get("arguments"):
                        slot["arguments"] += str(fc["arguments"])

    def _consume_responses_event(self, ev_type: str, obj: Mapping[str, Any]) -> None:
        resp_obj = obj.get("response")
        if isinstance(resp_obj, Mapping):
            if resp_obj.get("model"):
                self.model = str(resp_obj["model"])
            if isinstance(resp_obj.get("usage"), Mapping):
                self.usage = self.usage.merge_max(extract_usage_from_openai(obj))
            if ev_type == "response.failed" or isinstance(resp_obj.get("error"), Mapping):
                self.error_signature = compute_error_signature(
                    error=resp_obj.get("error") or resp_obj
                )
            if ev_type in ("response.completed", "response.incomplete"):
                output = resp_obj.get("output")
                if isinstance(output, list):
                    for pos, item in enumerate(output):
                        if isinstance(item, Mapping) and item.get("type") in (
                            "function_call",
                            "custom_tool_call",
                        ):
                            key = str(
                                item.get("id")
                                or item.get("call_id")
                                or f"out:{pos}"
                            )
                            if key not in self._openai_resp_tools:
                                self._openai_resp_order.append(key)
                            self._openai_resp_tools[key] = {
                                "name": str(item.get("name") or "tool"),
                                "arguments": item.get("arguments") or "",
                            }

        if ev_type in ("response.output_item.added", "response.output_item.done"):
            item = obj.get("item")
            if isinstance(item, Mapping) and item.get("type") in (
                "function_call",
                "custom_tool_call",
            ):
                key = str(
                    item.get("id")
                    or item.get("call_id")
                    or f"idx:{obj.get('output_index', len(self._openai_resp_order))}"
                )
                if key not in self._openai_resp_tools:
                    self._openai_resp_order.append(key)
                    self._openai_resp_tools[key] = {
                        "name": str(item.get("name") or "tool"),
                        "arguments": str(item.get("arguments") or ""),
                    }
                else:
                    if item.get("name"):
                        self._openai_resp_tools[key]["name"] = str(item["name"])
                    if item.get("arguments"):
                        self._openai_resp_tools[key]["arguments"] = str(item["arguments"])

        elif ev_type == "response.function_call_arguments.delta":
            key = str(
                obj.get("item_id")
                or f"idx:{obj.get('output_index', 0)}"
            )
            slot = self._openai_resp_tools.get(key)
            if slot is None and self._openai_resp_order:
                slot = self._openai_resp_tools[self._openai_resp_order[-1]]
            if slot is not None and isinstance(obj.get("delta"), str):
                slot["arguments"] = str(slot.get("arguments") or "") + obj["delta"]

        elif ev_type == "response.function_call_arguments.done":
            key = str(
                obj.get("item_id")
                or f"idx:{obj.get('output_index', 0)}"
            )
            slot = self._openai_resp_tools.get(key)
            if slot is None and self._openai_resp_order:
                slot = self._openai_resp_tools[self._openai_resp_order[-1]]
            if slot is not None:
                if obj.get("name"):
                    slot["name"] = str(obj["name"])
                if obj.get("arguments") is not None:
                    slot["arguments"] = str(obj["arguments"])

    def tool_calls(self) -> list[str]:
        """Return normalized tool-call signatures collected during the stream."""
        self.flush()
        raw: list[dict[str, Any]] = []
        for idx in sorted(self._anthropic_tools):
            slot = self._anthropic_tools[idx]
            joined = "".join(slot["json_parts"]).strip()
            inp: Any = slot.get("input")
            if joined:
                try:
                    inp = json.loads(joined)
                except ValueError:
                    inp = joined
            raw.append({"name": slot["name"], "input": inp})

        for key in sorted(self._openai_chat_tools):
            slot = self._openai_chat_tools[key]
            if slot["name"] or slot["arguments"]:
                raw.append({"name": slot["name"] or "tool", "arguments": slot["arguments"]})

        for key in self._openai_resp_order:
            slot = self._openai_resp_tools[key]
            raw.append({"name": slot["name"] or "tool", "arguments": slot.get("arguments", "")})

        return normalize_tool_calls(raw)


# --------------------------------------------------------------------------- #
# HTTP server & request handler
# --------------------------------------------------------------------------- #


class _FuseTapHTTPServer(http.server.ThreadingHTTPServer):
    """ThreadingHTTPServer subclass wired to a :class:`FuseTapProxyServer`."""

    daemon_threads = True
    allow_reuse_address = True
    block_on_close = False

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_class: type[http.server.BaseHTTPRequestHandler],
        *,
        proxy: "FuseTapProxyServer",
    ) -> None:
        self.proxy = proxy
        super().__init__(server_address, handler_class)


class _ProxyRequestHandler(http.server.BaseHTTPRequestHandler):
    """Handles incoming HTTP requests and proxies them with circuit-breaking."""

    protocol_version = "HTTP/1.1"
    server: _FuseTapHTTPServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Suppress default stderr Apache-style logs; FuseTap emits its own status lines.
        return

    def do_GET(self) -> None:
        self._handle_request()

    def do_POST(self) -> None:
        self._handle_request()

    def do_PUT(self) -> None:
        self._handle_request()

    def do_PATCH(self) -> None:
        self._handle_request()

    def do_DELETE(self) -> None:
        self._handle_request()

    def do_HEAD(self) -> None:
        self._handle_request()

    def do_OPTIONS(self) -> None:
        self._handle_request()

    # ------------------------------------------------------------------ #
    # Request body reading
    # ------------------------------------------------------------------ #

    def _read_request_body(self) -> bytes:
        te = (self.headers.get("Transfer-Encoding") or "").lower()
        if "chunked" in te:
            return self._read_chunked_body()
        raw_len = self.headers.get("Content-Length")
        if not raw_len:
            return b""
        try:
            length = max(0, int(raw_len))
        except ValueError:
            return b""
        if length == 0:
            return b""
        return self.rfile.read(length)

    def _read_chunked_body(self) -> bytes:
        chunks: list[bytes] = []
        while True:
            size_line = self.rfile.readline()
            if not size_line:
                break
            size_str = size_line.split(b";", 1)[0].strip()
            if not size_str:
                continue
            try:
                size = int(size_str, 16)
            except ValueError:
                break
            if size <= 0:
                # Consume trailing headers + final CRLF
                while True:
                    trailer = self.rfile.readline()
                    if not trailer or trailer in (b"\r\n", b"\n"):
                        break
                break
            chunks.append(self.rfile.read(size))
            self.rfile.readline()  # trailing CRLF after chunk
        return b"".join(chunks)

    # ------------------------------------------------------------------ #
    # Built-in responses
    # ------------------------------------------------------------------ #

    def _send_json(
        self,
        status: int,
        payload: Mapping[str, Any],
        extra_headers: Mapping[str, str] | None = None,
    ) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)
                self.wfile.flush()
        except _CLIENT_DISCONNECT_ERRORS:
            return

    # ------------------------------------------------------------------ #
    # Main request dispatch
    # ------------------------------------------------------------------ #

    def _handle_request(self) -> None:
        proxy = self.server.proxy
        breaker = proxy.breaker
        config = proxy.config
        method = self.command.upper()
        path = _clean_path(self.path)
        norm_path = path.rstrip("/") or "/"

        # 1. Built-in control endpoints
        if method in ("GET", "HEAD") and norm_path == "/_fusetap/health":
            self._send_json(
                200,
                {
                    "ok": True,
                    "session_id": breaker.session_id,
                    "tripped": breaker.tripped,
                },
            )
            return

        if method in ("GET", "HEAD") and norm_path == "/_fusetap/status":
            self._send_json(200, breaker.status())
            return

        # 2. Read request body & classify
        try:
            raw_body = self._read_request_body()
        except _CLIENT_DISCONNECT_ERRORS:
            return

        req_headers_items = list(self.headers.items())
        req_headers_map = {k: v for k, v in req_headers_items}
        is_llm = _is_llm_endpoint(method, path)

        req_json: dict[str, Any] | None = None
        model = ""
        is_stream = False
        fingerprint = ""
        req_error_sig = ""
        forward_body = raw_body
        body_rewritten = False

        if is_llm and raw_body:
            decoded_req = _decompress_body(
                raw_body, self.headers.get("Content-Encoding", "")
            )
            parsed = _try_parse_json(decoded_req)
            if isinstance(parsed, dict):
                req_json = parsed
                model = str(req_json.get("model") or "")
                is_stream = bool(req_json.get("stream", False))
                req_error_sig = _extract_request_error_signature(req_json)
                fingerprint = compute_request_fingerprint(model, req_json)

        provider = _detect_provider(path, req_headers_map, model=model)

        # Optional stream_options injection for OpenAI /v1/chat/completions
        if (
            is_llm
            and is_stream
            and config.inject_stream_usage
            and provider is Provider.OPENAI
            and norm_path in _OPENAI_CHAT_PATHS
            and isinstance(req_json, dict)
        ):
            stream_opts = req_json.get("stream_options")
            if stream_opts is None:
                req_json["stream_options"] = {"include_usage": True}
                forward_body = json.dumps(req_json, ensure_ascii=False).encode("utf-8")
                body_rewritten = True
            elif isinstance(stream_opts, dict) and "include_usage" not in stream_opts:
                stream_opts["include_usage"] = True
                forward_body = json.dumps(req_json, ensure_ascii=False).encode("utf-8")
                body_rewritten = True

        # 3. Pre-request circuit breaker check
        if is_llm:
            estimated = breaker.estimate_next_cost(model)
            decision = breaker.check_before_request(
                fingerprint=fingerprint,
                tool_calls=None,
                error_signature=req_error_sig or None,
                estimated_cost=estimated,
            )
            if not decision.allowed:
                blocked_ev = breaker.record_blocked(
                    provider=provider,
                    model=model,
                    endpoint=path,
                    decision=decision,
                    streaming=is_stream,
                    request_fingerprint=fingerprint,
                    error_signature=req_error_sig or None,
                    source="proxy",
                )
                reason_str = (
                    decision.reason.value
                    if isinstance(decision.reason, FuseReason)
                    else str(decision.reason or "")
                )
                self._send_json(
                    429,
                    breaker.build_429_response(),
                    extra_headers={
                        "X-FuseTap-Tripped": "true",
                        "X-FuseTap-Reason": reason_str,
                    },
                )
                proxy._emit_blocked_line(blocked_ev, decision)
                return

        # 4. Build upstream connection & forward headers
        upstream_url = _resolve_upstream(config, provider)
        parsed_up = urllib.parse.urlsplit(upstream_url)
        scheme = (parsed_up.scheme or "http").lower()
        up_host = parsed_up.hostname
        if not up_host or scheme not in ("http", "https"):
            self._send_json(
                502,
                {
                    "type": "error",
                    "error": {
                        "type": "fusetap_upstream_error",
                        "message": f"Invalid upstream URL: {upstream_url!r}",
                    },
                },
            )
            return

        up_port = parsed_up.port or (443 if scheme == "https" else 80)
        target_path = _join_upstream_path(parsed_up.path, self.path)

        extra_hop = _parse_connection_tokens(req_headers_items)
        fwd_headers: dict[str, str] = {}
        for name, value in req_headers_items:
            low = name.lower()
            if low in HOP_BY_HOP_HEADERS or low in extra_hop:
                continue
            if low == "accept-encoding":
                continue
            if body_rewritten and low == "content-encoding":
                continue
            fwd_headers[name] = value

        # Request uncompressed responses so JSON/SSE inspection is reliable, and
        # ask upstream to close after this response (we use one connection per request).
        fwd_headers["Accept-Encoding"] = "identity"
        fwd_headers["Connection"] = "close"
        has_body = len(forward_body) > 0 or method in ("POST", "PUT", "PATCH")
        if has_body:
            fwd_headers["Content-Length"] = str(len(forward_body))

        start_mono = time.monotonic()
        conn: http.client.HTTPConnection | None = None
        try:
            if scheme == "https":
                conn = http.client.HTTPSConnection(
                    up_host,
                    up_port,
                    timeout=config.timeout,
                    context=ssl.create_default_context(),
                )
            else:
                conn = http.client.HTTPConnection(
                    up_host, up_port, timeout=config.timeout
                )
            conn.request(
                method,
                target_path,
                body=forward_body if has_body else None,
                headers=fwd_headers,
            )
            resp = conn.getresponse()
        except (OSError, http.client.HTTPException, ssl.SSLError, ValueError) as exc:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
            proxy._emit_upstream_error_line(model or path, exc)
            self._send_json(
                502,
                {
                    "type": "error",
                    "error": {
                        "type": "fusetap_upstream_error",
                        "message": f"Upstream connection failed ({upstream_url}): {exc}",
                    },
                },
            )
            return

        try:
            resp_ct = resp.getheader("Content-Type") or ""
            is_sse = "text/event-stream" in resp_ct.lower() or (
                is_llm and is_stream and resp.status < 400 and not resp_ct
            )

            if is_sse:
                self._relay_sse(
                    resp=resp,
                    is_llm=is_llm,
                    provider=provider,
                    model=model,
                    endpoint=path,
                    fingerprint=fingerprint,
                    req_error_sig=req_error_sig,
                    start_mono=start_mono,
                )
            else:
                self._relay_buffered(
                    resp=resp,
                    is_llm=is_llm,
                    provider=provider,
                    model=model,
                    endpoint=path,
                    is_stream=is_stream,
                    fingerprint=fingerprint,
                    req_error_sig=req_error_sig,
                    start_mono=start_mono,
                )
        finally:
            try:
                conn.close()
            except Exception:
                pass

    # ------------------------------------------------------------------ #
    # Response relaying
    # ------------------------------------------------------------------ #

    def _relay_buffered(
        self,
        *,
        resp: http.client.HTTPResponse,
        is_llm: bool,
        provider: Provider,
        model: str,
        endpoint: str,
        is_stream: bool,
        fingerprint: str,
        req_error_sig: str,
        start_mono: float,
    ) -> None:
        raw_body = b"" if self.command == "HEAD" else resp.read()
        resp_headers = resp.getheaders()
        extra_hop = _parse_connection_tokens(resp_headers)

        try:
            self.send_response(resp.status, resp.reason)
            for name, value in resp_headers:
                low = name.lower()
                if low in HOP_BY_HOP_HEADERS or low in extra_hop:
                    continue
                self.send_header(name, value)
            self.send_header("Content-Length", str(len(raw_body)))
            self.end_headers()
            if self.command != "HEAD" and raw_body:
                self.wfile.write(raw_body)
                self.wfile.flush()
        except _CLIENT_DISCONNECT_ERRORS:
            pass

        if not is_llm:
            return

        latency_ms = (time.monotonic() - start_mono) * 1000.0
        decoded = _decompress_body(raw_body, resp.getheader("Content-Encoding") or "")
        resp_json = _try_parse_json(decoded)

        final_model = model
        usage = UsageRecord()
        tool_calls: list[str] = []
        error_sig = ""

        if isinstance(resp_json, Mapping):
            if resp_json.get("model"):
                final_model = str(resp_json["model"])
            elif isinstance(resp_json.get("response"), Mapping) and resp_json["response"].get("model"):
                final_model = str(resp_json["response"]["model"])

            if resp.status < 400:
                usage = extract_usage(provider, resp_json)
                tool_calls = _extract_response_tool_calls(provider, resp_json)
            else:
                error_sig = compute_error_signature(resp.status, resp_json)
        elif resp.status >= 400:
            snippet = decoded.decode("utf-8", errors="replace")[:500]
            error_sig = compute_error_signature(resp.status, snippet or resp.reason)

        if not error_sig and resp.status < 400:
            error_sig = req_error_sig

        event = RequestEvent(
            timestamp=time.time(),
            session_id=self.server.proxy.breaker.session_id,
            source="proxy",
            provider=provider,
            model=final_model,
            endpoint=endpoint,
            status_code=resp.status,
            streaming=is_stream,
            latency_ms=latency_ms,
            usage=usage,
            request_fingerprint=fingerprint,
            tool_calls=tool_calls,
            error_signature=error_sig or None,
        )
        decision = self.server.proxy.breaker.record_event(event)
        self.server.proxy._emit_event_line(event, decision)

    def _relay_sse(
        self,
        *,
        resp: http.client.HTTPResponse,
        is_llm: bool,
        provider: Provider,
        model: str,
        endpoint: str,
        fingerprint: str,
        req_error_sig: str,
        start_mono: float,
    ) -> None:
        resp_headers = resp.getheaders()
        extra_hop = _parse_connection_tokens(resp_headers)
        content_encoding = (resp.getheader("Content-Encoding") or "").lower()
        decompressor = (
            zlib.decompressobj(16 + zlib.MAX_WBITS)
            if "gzip" in content_encoding
            else None
        )

        # Immediately send response status + headers before reading any stream body.
        self.close_connection = True
        has_ct = False
        has_cc = False
        client_alive = True
        try:
            self.send_response(resp.status, resp.reason)
            for name, value in resp_headers:
                low = name.lower()
                if low in HOP_BY_HOP_HEADERS or low in extra_hop:
                    continue
                if low == "content-type":
                    has_ct = True
                elif low == "cache-control":
                    has_cc = True
                self.send_header(name, value)
            if not has_ct:
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            if not has_cc:
                self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.flush()
        except _CLIENT_DISCONNECT_ERRORS:
            client_alive = False

        acc = _SSEAccumulator(provider=provider, initial_model=model) if is_llm else None
        pending_decomp = b""

        try:
            while True:
                if decompressor is not None:
                    chunk = resp.read1(4096) if hasattr(resp, "read1") else resp.read(4096)
                    if not chunk:
                        break
                    if client_alive:
                        try:
                            self.wfile.write(chunk)
                            self.wfile.flush()
                        except _CLIENT_DISCONNECT_ERRORS:
                            client_alive = False
                            break
                    if acc is not None:
                        try:
                            pending_decomp += decompressor.decompress(chunk)
                        except zlib.error:
                            pending_decomp = b""
                        while b"\n" in pending_decomp:
                            line_bytes, pending_decomp = pending_decomp.split(b"\n", 1)
                            acc.feed_line(line_bytes + b"\n")
                else:
                    line = resp.readline()
                    if not line:
                        break
                    if client_alive:
                        try:
                            self.wfile.write(line)
                            self.wfile.flush()
                        except _CLIENT_DISCONNECT_ERRORS:
                            client_alive = False
                            break
                    if acc is not None:
                        acc.feed_line(line)
        except (OSError, http.client.HTTPException):
            pass

        if acc is not None and pending_decomp:
            acc.feed_line(pending_decomp)

        if not is_llm or acc is None:
            return

        latency_ms = (time.monotonic() - start_mono) * 1000.0
        tool_calls = acc.tool_calls()
        error_sig = acc.error_signature
        if not error_sig and resp.status >= 400:
            error_sig = compute_error_signature(resp.status, resp.reason)
        if not error_sig and resp.status < 400:
            error_sig = req_error_sig

        event = RequestEvent(
            timestamp=time.time(),
            session_id=self.server.proxy.breaker.session_id,
            source="proxy",
            provider=provider,
            model=acc.model or model,
            endpoint=endpoint,
            status_code=resp.status,
            streaming=True,
            latency_ms=latency_ms,
            usage=acc.usage,
            request_fingerprint=fingerprint,
            tool_calls=tool_calls,
            error_signature=error_sig or None,
        )
        decision = self.server.proxy.breaker.record_event(event)
        self.server.proxy._emit_event_line(event, decision)


# --------------------------------------------------------------------------- #
# Public server wrapper & runner
# --------------------------------------------------------------------------- #


class FuseTapProxyServer:
    """Thread-safe local reverse proxy server bound to a :class:`CircuitBreaker`."""

    def __init__(
        self,
        proxy_config: ProxyConfig,
        breaker: CircuitBreaker,
        *,
        status_stream: TextIO | None = None,
    ) -> None:
        self.config: ProxyConfig = proxy_config
        self.proxy_config: ProxyConfig = proxy_config
        self.breaker: CircuitBreaker = breaker
        self.status_stream: TextIO = sys.stderr if status_stream is None else status_stream

        self._status_lock = threading.Lock()
        self._lifecycle_lock = threading.Lock()
        self._turn_counter = 0
        self._thread: threading.Thread | None = None
        self._serving = False
        self._closed = False

        self._httpd = _FuseTapHTTPServer(
            (proxy_config.host, proxy_config.port),
            _ProxyRequestHandler,
            proxy=self,
        )

    @property
    def server_address(self) -> tuple[str, int]:
        """Bound ``(host, port)`` tuple (reflects ephemeral port when ``port=0``)."""
        addr = self._httpd.server_address
        return (str(addr[0]), int(addr[1]))

    @property
    def url(self) -> str:
        """Listening base URL (``http://host:port``)."""
        host, port = self.server_address
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        return f"http://{host}:{port}"

    def _serve_loop(self) -> None:
        try:
            self._httpd.serve_forever(poll_interval=0.1)
        finally:
            with self._lifecycle_lock:
                self._serving = False

    def start(self) -> None:
        """Start serving in a background daemon thread (idempotent)."""
        with self._lifecycle_lock:
            if self._closed:
                raise RuntimeError("FuseTapProxyServer has been stopped")
            if self._thread is not None and self._thread.is_alive():
                return
            self._serving = True
            self._thread = threading.Thread(
                target=self._serve_loop,
                name=f"fusetap-proxy-{self.server_address[1]}",
                daemon=True,
            )
            self._thread.start()

    def serve_forever(self) -> None:
        """Serve requests in the current thread until :meth:`stop` or interrupt."""
        with self._lifecycle_lock:
            if self._closed:
                raise RuntimeError("FuseTapProxyServer has been stopped")
            self._serving = True
        self._serve_loop()

    def stop(self) -> None:
        """Gracefully shut down the HTTP server and release its socket."""
        with self._lifecycle_lock:
            if self._closed:
                return
            self._closed = True
            thread = self._thread
            was_serving = self._serving

        if was_serving and threading.current_thread() is not thread:
            try:
                self._httpd.shutdown()
            except Exception:
                pass
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=5.0)
        try:
            self._httpd.server_close()
        except Exception:
            pass

    def __enter__(self) -> "FuseTapProxyServer":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.stop()

    # ------------------------------------------------------------------ #
    # Live terminal status output
    # ------------------------------------------------------------------ #

    def _write_status(self, line: str) -> None:
        with self._status_lock:
            try:
                self.status_stream.write(line + "\n")
                self.status_stream.flush()
            except Exception:
                pass

    @staticmethod
    def _now_hms() -> str:
        return datetime.datetime.now().strftime("%H:%M:%S")

    def _emit_event_line(
        self, event: RequestEvent, decision: BreakerDecision
    ) -> None:
        with self._status_lock:
            self._turn_counter += 1
            turn = self._turn_counter

        cfg = self.breaker.config
        total = self.breaker.total_cost
        delta = event.cost.total_cost
        budget_part = (
            f"${total:.4f}/${cfg.max_cost:.2f}"
            if cfg.max_cost > 0
            else f"${total:.4f}"
        )
        if event.usage.total_prompt_tokens > 0:
            cache_part = f"cache {event.usage.cache_hit_ratio:.0%}"
        else:
            cache_part = "cache -"

        tags: list[str] = []
        if event.status_code >= 400:
            tags.append(f"HTTP {event.status_code}")
        alert_kinds = {a.kind for a in event.alerts}
        if ALERT_CACHE_AVALANCHE in alert_kinds:
            tags.append("AVALANCHE")
        if ALERT_LOOP_DETECTED in alert_kinds:
            tags.append("LOOP")
        if ALERT_BUDGET_WARNING in alert_kinds:
            tags.append("BUDGET_WARN")
        if ALERT_FUSE_TRIPPED in alert_kinds or decision.tripped:
            reason_val = (
                decision.reason.value
                if isinstance(decision.reason, FuseReason)
                else str(decision.reason or "")
            )
            prefix = "WARN_ONLY" if cfg.warn_only else "TRIPPED"
            tags.append(f"{prefix}:{reason_val}" if reason_val else prefix)

        status_str = " ".join(f"[{t}]" for t in tags) if tags else "OK"
        model_label = event.model or event.provider.value
        mode = "sse" if event.streaming else "json"
        line = (
            f"[{self._now_hms()}] #{turn} {model_label} ({mode}) | "
            f"+${delta:.4f} (total {budget_part}) | {cache_part} | "
            f"{event.latency_ms:.0f}ms | {status_str}"
        )
        self._write_status(line)

    def _emit_blocked_line(
        self, event: RequestEvent, decision: BreakerDecision
    ) -> None:
        st = self.breaker.state
        reason_val = (
            decision.reason.value
            if isinstance(decision.reason, FuseReason)
            else str(decision.reason or st.reason or "circuit_open")
        )
        model_label = event.model or event.provider.value
        line = (
            f"[{self._now_hms()}] [BLOCKED] {model_label} | reason={reason_val} | "
            f"total ${st.total_cost_usd:.4f} | "
            f"stop-loss +${event.estimated_saved_usd:.4f} "
            f"(cum ${st.estimated_stop_loss_usd:.4f}, #{st.blocked_count})"
        )
        self._write_status(line)

    def _emit_upstream_error_line(self, target: str, exc: Exception) -> None:
        line = f"[{self._now_hms()}] [502 UPSTREAM ERROR] {target} | {exc}"
        self._write_status(line)


def _format_startup_banner(server: FuseTapProxyServer) -> str:
    cfg = server.config
    bcfg = server.breaker.config
    limits: list[str] = []
    if bcfg.max_cost > 0:
        limits.append(f"max_cost=${bcfg.max_cost:.2f}")
    if bcfg.max_rate_per_min > 0:
        limits.append(f"max_rate=${bcfg.max_rate_per_min:.2f}/min")
    if bcfg.max_loop > 0:
        limits.append(f"max_loop={bcfg.max_loop}")
    if bcfg.warn_only:
        limits.append("mode=warn-only")
    limits_str = ", ".join(limits) if limits else "disabled"

    if cfg.upstream:
        upstream_str = f"all -> {cfg.upstream}"
    else:
        upstream_str = (
            f"anthropic -> {cfg.anthropic_upstream} | openai -> {cfg.openai_upstream}"
        )

    return "\n".join(
        [
            "FuseTap proxy listening",
            f"  URL:       {server.url}",
            f"  Session:   {server.breaker.session_id}",
            f"  Limits:    {limits_str}",
            f"  Upstreams: {upstream_str}",
            "  Press Ctrl+C to stop.",
        ]
    )


def run_proxy(
    proxy_config: ProxyConfig,
    breaker: CircuitBreaker,
    *,
    status_stream: TextIO | None = None,
) -> int:
    """Start the proxy with a startup banner and run until ``KeyboardInterrupt``."""
    server = FuseTapProxyServer(
        proxy_config, breaker, status_stream=status_stream
    )
    server._write_status(_format_startup_banner(server))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()
        st = breaker.state
        server._write_status(
            f"[{server._now_hms()}] FuseTap proxy stopped | "
            f"session={breaker.session_id} | total=${st.total_cost_usd:.4f} | "
            f"blocked={st.blocked_count} | stop-loss=${st.estimated_stop_loss_usd:.4f}"
        )
    return 0


__all__ = [
    "HOP_BY_HOP_HEADERS",
    "ProxyConfig",
    "FuseTapProxyServer",
    "run_proxy",
]
