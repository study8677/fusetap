"""Async loopback HTTP/1.1 reverse proxy with a bounded metering tap."""
from __future__ import annotations

import asyncio
import math
import re
import secrets
import uuid
from .control import active_owner
from .ledger import NANO
from .detector import stable_json, short_hash
import json
import sys
import threading
import time
import urllib.parse
import zlib
from dataclasses import dataclass
from typing import Any, Mapping

from .breaker import BURST_OUTPUT_TOKENS, CircuitBreaker
from .detector import (
    compute_error_signature,
    compute_request_fingerprint,
    normalize_tool_calls,
    normalize_tool_text,
    normalize_tool_data,
)
from .models import (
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

_OPENAI_PATHS = ("/v1/chat/completions", "/v1/responses")
_OPENAI_CHAT_PATHS = ("/v1/chat/completions", "/chat/completions")

@dataclass
class ProxyConfig:
    """Configuration for :class:`FuseTapProxyServer`."""

    host: str = "127.0.0.1"
    port: int = 8787
    upstream: str = ""
    openai_upstream: str = "https://api.openai.com"
    anthropic_upstream: str = "https://api.anthropic.com"
    google_upstream: str = "https://generativelanguage.googleapis.com"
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
    if "/models/" in norm and ":" in norm or "x-goog-api-key" in headers:
        return Provider.GOOGLE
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
    return norm in (*_OPENAI_PATHS, "/chat/completions", "/responses", "/v1/messages", "/messages") or (
        "/models/" in norm and norm.endswith((":generateContent", ":streamGenerateContent")))


def _resolve_upstream(config: ProxyConfig, provider: Provider) -> str:
    """Pick the upstream base URL for a request."""
    if config.upstream:
        return config.upstream
    if provider is Provider.GOOGLE:
        return config.google_upstream
    if provider is Provider.ANTHROPIC:
        return config.anthropic_upstream
    if provider is Provider.OPENAI:
        return config.openai_upstream
    return config.openai_upstream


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


MAX_BODY = 16 << 20


def _decode(raw, encoding):
    encoding = (encoding or "").strip().lower()
    if not encoding or encoding == "identity":
        return raw
    if encoding not in ("gzip", "deflate"):
        raise ValueError("unsupported encoding")
    decoder = zlib.decompressobj(31 if encoding == "gzip" else 15)
    try:
        data = decoder.decompress(raw, MAX_BODY + 1)
    except zlib.error:
        if encoding != "deflate":
            raise
        decoder = zlib.decompressobj(-15)
        data = decoder.decompress(raw, MAX_BODY + 1)
    if len(data) > MAX_BODY or not decoder.eof or decoder.unused_data:
        raise ValueError("invalid or oversized encoding")
    return data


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


_FAILURE = re.compile(
    r"^\s*(?:FAILED\b|fatal:|traceback \(most recent call last\):)|\berror:"
    r"|\b[1-9]\d*\s+(?:failed|errors?)\b|\bexit(?:ed with)? (?:code|status)[:= ]+-?[1-9]\d*\b"
    r"|command not found|permission denied|no such file or directory", re.I | re.M)
_SUCCESS = re.compile(r"^\s*(?:ok\b|success\b)|\b(?:\d+ passed|working tree clean|exit code[:= ]+0)\b", re.I)


def _tool_results(body):
    """Yield only the trailing tool turn, never earlier resolved failures."""
    messages = body.get("messages")
    if isinstance(messages, list) and messages and isinstance(messages[-1], Mapping):
        last = messages[-1]
        if last.get("role") == "user" and isinstance(last.get("content"), list):
            for block in last["content"]:
                if isinstance(block, Mapping) and block.get("type") == "tool_result":
                    yield block.get("content"), block.get("is_error")
        else:
            for msg in reversed(messages):
                if not isinstance(msg, Mapping) or msg.get("role") not in ("tool", "function"):
                    break
                yield msg.get("content"), msg.get("is_error")
    items = body.get("input")
    if isinstance(items, list):
        for item in reversed(items):
            if not isinstance(item, Mapping) or item.get("type") not in (
                    "function_call_output", "custom_tool_call_output"):
                break
            yield item.get("output"), item.get("is_error")
    contents = body.get("contents")
    if isinstance(contents, list) and contents and isinstance(contents[-1], Mapping):
        parts = contents[-1].get("parts")
        if isinstance(parts, list):
            for part in parts:
                fn = part.get("functionResponse") if isinstance(part, Mapping) else None
                if isinstance(fn, Mapping):
                    yield fn.get("response"), None


def _tool_outcome(body):
    errors, results = [], []
    success = True
    for raw, flag in _tool_results(body):
        text = _extract_text_content(raw).strip()
        obj = raw
        if text.startswith("{") and isinstance(raw, str):
            try:
                obj = json.loads(text)
            except ValueError:
                pass
        data = obj if isinstance(obj, Mapping) else {}
        if data:
            text = normalize_tool_data(data)
        code = data.get("exit_code", data.get("exitCode"))
        failed = (flag is True or data.get("is_error") is True or data.get("error")
                  or data.get("ok") is False or (type(code) is int and code != 0)
                  or _FAILURE.search(text))
        if failed:
            errors.append(text or "tool_error")
        if not (flag is False or data.get("ok") is True or code == 0 or _SUCCESS.search(text)):
            success = False
        results.append(normalize_tool_text(text))
    signature = compute_error_signature(error="\n".join(errors))
    outcome = "ok:" if success and not errors else "result:"
    return signature, outcome + short_hash(stable_json(results)) if results else ""


def _extract_request_error_signature(req_json: Mapping[str, Any]) -> str:
    return _tool_outcome(req_json)[0]


def _extract_response_tool_calls(provider: Provider, data: Mapping[str, Any]) -> list[str]:
    """Extract normalized tool calls from a non-streaming LLM response body."""
    raw_calls: list[Any] = []

    if provider == Provider.GOOGLE:
        for candidate in data.get("candidates") or []:
            content = candidate.get("content") if isinstance(candidate, Mapping) else None
            if isinstance(content, Mapping):
                raw_calls.extend(part for part in content.get("parts") or []
                                 if isinstance(part, Mapping) and isinstance(part.get("functionCall"), Mapping))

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
        self.final_usage = False
        self._google_tools: list[str] = []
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
        if self.provider == Provider.GOOGLE:
            self._google_tools.extend(_extract_response_tool_calls(self.provider, obj))
            if obj.get("error"):
                self.error_signature = compute_error_signature(error=obj["error"])
            if obj.get("usageMetadata"):
                self.usage = self.usage.merge_max(extract_usage(self.provider, obj))
                self.final_usage = True
            return
        if ev_type == "message_delta" and obj.get("usage"):
            self.final_usage = True
        if ev_type in ("response.completed", "response.incomplete") or (
                self.provider == Provider.OPENAI and obj.get("usage")):
            self.final_usage = True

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
                                "arguments": item.get("arguments") or item.get("input") or "",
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
                        "arguments": str(item.get("arguments") or item.get("input") or ""),
                    }
                else:
                    if item.get("name"):
                        self._openai_resp_tools[key]["name"] = str(item["name"])
                    if item.get("arguments") or item.get("input"):
                        self._openai_resp_tools[key]["arguments"] = item.get("arguments") or item["input"]

        elif ev_type in ("response.function_call_arguments.delta", "response.custom_tool_call_input.delta"):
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

        return self._google_tools + normalize_tool_calls(raw)


# --------------------------------------------------------------------------- #
# HTTP server & request handler
# --------------------------------------------------------------------------- #


def _meter(event, raw, encoding, sse, complete):
    """Inspect a bounded copy independently of downstream framing."""
    try:
        data = _decode(raw, encoding)
        final = True
        if sse:
            acc = _SSEAccumulator(event.provider, event.model)
            for line in data.splitlines():
                acc.feed_line(line)
            event.tool_calls = acc.tool_calls()
            event.model, event.usage = acc.model, acc.usage
            event.error_signature = acc.error_signature or event.error_signature
            final = acc.final_usage
        else:
            try:
                payload = json.loads(data)
            except ValueError:
                if not (400 <= event.status_code < 500 and not data.lstrip().startswith((b"{", b"["))):
                    raise
                payload = {}
            for obj in payload if isinstance(payload, list) else [payload]:
                if not isinstance(obj, dict):
                    continue
                event.model = str(obj.get("model") or event.model)
                event.usage = event.usage.merge_max(extract_usage(event.provider, obj))
                event.tool_calls.extend(_extract_response_tool_calls(event.provider, obj))
                if event.status_code >= 400 or obj.get("error"):
                    event.error_signature = compute_error_signature(event.status_code, obj)
        if not event.usage.is_empty:
            event.metering_status = "COMPLETE" if final and complete else "PARTIAL"
    except (ValueError, TypeError, AttributeError, OverflowError, RecursionError, zlib.error):
        event.termination = "unreadable_usage"


def _hour_cache(value):
    if isinstance(value, list):
        return any(_hour_cache(item) for item in value)
    if isinstance(value, dict):
        control = value.get("cache_control")
        return (isinstance(control, dict) and control.get("ttl") == "1h"
                or _hour_cache(value.get("content")))
    return False


class PrefixMonitor:
    """Only the diagnostic label survives this proxy process."""
    def __init__(self):
        self.history = {}

    def observe(self, event, body):
        group = (event.provider, event.model)
        key = (*group, event.agent_key)
        messages = body.get("messages") or body.get("contents") or body.get("input") or []
        system = body.get("system") or body.get("instructions") or body.get("systemInstruction")
        if isinstance(messages, list):
            if not system:
                system = [m for m in messages if isinstance(m, dict) and m.get("role") in ("system", "developer")]
            first = next((m for m in messages if isinstance(m, dict) and m.get("role") == "user"),
                         messages[:1])
        else:
            first = str(messages)[:256]
        hashes = [short_hash(stable_json(v)) for v in (system, body.get("tools"), first)]
        ttl = 3600 if _hour_cache([system, messages, body.get("tools")]) else 300
        old = self.history.get(key)
        now = time.time()
        read = event.usage.cache_read_tokens
        cause = ""
        if old and old[2] - read >= max(2, old[2] * 0.5):
            for i, label in enumerate(("system_prompt_mutated", "tools_mutated", "prefix_mutated")):
                if old[0][i] != hashes[i]:
                    cause = label
                    break
            if not cause and now - old[1] >= old[3]:
                cause = "ttl_expired"
        elif not old and not read and any(k[:2] == group and v[2] for k, v in self.history.items()):
            cause = "new_subagent_cold_start"
        self.history[key] = hashes, now, read, ttl
        return cause


def _end_to_end(headers):
    skip = HOP_BY_HOP_HEADERS | _parse_connection_tokens(headers) | {"x-fusetap-agent"}
    return [(k, v) for k, v in headers if k.lower() not in skip]


class FuseTapProxyServer:
    def __init__(self, config, breaker, status_stream=None):
        self.config, self.breaker = config, breaker
        self.output = status_stream or sys.stderr
        self.protected = 0
        self.monitor = PrefixMonitor()
        self.tasks = set()
        self.thread = None

    @property
    def url(self):
        host, port = self.server_address
        return f"http://{host}:{port}"

    def start(self):
        if self.thread:
            return
        import httpx
        import h11
        self.httpx, self.h11 = httpx, h11
        self.ready = threading.Event()
        self.failure = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        self.ready.wait()
        if self.failure:
            raise self.failure

    def _run(self):
        try:
            asyncio.run(self._serve())
        except Exception as exc:
            self.failure = exc
        finally:
            self.ready.set()

    async def _serve(self):
        self.loop = asyncio.get_running_loop()
        self.shutdown = asyncio.Event()
        cfg = self.config
        timeout = self.httpx.Timeout(cfg.timeout, connect=min(10, cfg.timeout), pool=5)
        async with self.httpx.AsyncClient(timeout=timeout) as self.client:
            server = await asyncio.start_server(self._accept, cfg.host, cfg.port,
                                                backlog=128, start_serving=False)
            async with server:
                self.server_address = server.sockets[0].getsockname()[:2]
                with active_owner(self.breaker, self.server_address[1]) as self.token:
                    await server.start_serving()
                    self.ready.set()
                    await self.shutdown.wait()
                    server.close()
                    if self.tasks:
                        _, pending = await asyncio.wait(self.tasks, timeout=3)
                        for task in pending:
                            task.cancel()
                        await asyncio.gather(*pending, return_exceptions=True)

    def stop(self):
        if self.thread:
            if self.thread.is_alive():
                self.loop.call_soon_threadsafe(self.shutdown.set)
            self.thread.join()
            self.thread = None

    def serve_forever(self):
        self.start()
        while self.thread.is_alive():
            self.thread.join(.25)

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *args):
        self.stop()

    def log(self, line):
        print(line, file=self.output, flush=True)

    async def _accept(self, reader, writer):
        task = asyncio.current_task()
        if len(self.tasks) >= 128:
            writer.close()
            return
        self.tasks.add(task)
        h = self.h11
        conn = h.Connection(h.SERVER)
        try:
            async with asyncio.timeout(30):
                body = bytearray()
                while True:
                    part = conn.next_event()
                    if part is h.NEED_DATA:
                        conn.receive_data(await reader.read(65536))
                    elif isinstance(part, h.ConnectionClosed):
                        return
                    elif isinstance(part, h.Request):
                        request = part
                        if conn.they_are_waiting_for_100_continue:
                            writer.write(conn.send(h.InformationalResponse(status_code=100, headers=[])))
                    elif isinstance(part, h.Data):
                        body.extend(part.data)
                        if len(body) > MAX_BODY:
                            return self._json(writer, conn, 413, {})
                    elif isinstance(part, h.EndOfMessage):
                        break
            await self._dispatch(request, bytes(body), writer, conn)
        except (h.RemoteProtocolError, ValueError, TimeoutError, zlib.error, RecursionError):
            if conn.our_state is h.SEND_RESPONSE:
                self._json(writer, conn, 400, {"error": "invalid request"})
        except (OSError, h.LocalProtocolError):
            pass
        finally:
            writer.close()
            self.tasks.discard(task)

    def _json(self, writer, conn, code, obj, headers=()):
        h = self.h11
        data = json.dumps(obj).encode()
        fields = [("Content-Type", "application/json"), ("Content-Length", str(len(data))),
                  ("Connection", "close"), *headers]
        writer.write(conn.send(h.Response(status_code=code, headers=fields)))
        writer.write(conn.send(h.Data(data=data)))
        writer.write(conn.send(h.EndOfMessage()))

    def _control(self, method, path, headers, raw, writer, conn):
        br = self.breaker
        if path == "/_fusetap/health":
            return self._json(writer, conn, 200, dict(ok=True, session_id=br.session_id, tripped=br.tripped))
        auth = headers.get("authorization", "")
        if writer.get_extra_info("peername")[0] != "127.0.0.1" or not secrets.compare_digest(
                auth.encode(), ("Bearer " + self.token).encode()):
            return self._json(writer, conn, 403, {})
        if method == "POST" and path == "/_fusetap/reset":
            br.reset()
            self.monitor = PrefixMonitor()
        elif method == "POST" and path == "/_fusetap/config":
            obj = json.loads(raw)
            value = obj.get("max_cost") if isinstance(obj, dict) else None
            if type(value) not in (float, int) or not 0 < value < math.inf:
                return self._json(writer, conn, 400, {})
            br.config.max_cost = value
        elif (method, path) != ("GET", "/_fusetap/status"):
            return self._json(writer, conn, 404, {})
        with br.transaction():
            self._json(writer, conn, 200, br.status())

    async def _dispatch(self, request, raw, writer, conn):
        method, target = request.method.decode(), request.target.decode()
        if not target.startswith("/") or target.startswith("//"):
            raise ValueError("origin form required")
        path = urllib.parse.unquote(_clean_path(target)).rstrip("/")
        if any(piece in (".", "..") for piece in path.split("/")) or "//" in path:
            raise ValueError("ambiguous target")
        items = [(k.decode(), v.decode("latin1")) for k, v in request.headers]
        headers = dict(items)
        if path.startswith("/_fusetap/"):
            return self._control(method, path, headers, raw, writer, conn)
        br = self.breaker
        provider = _detect_provider(path, headers)
        base = _resolve_upstream(self.config, provider)
        base = base.rstrip("/")
        for prefix in ("/v1", "/v1beta", "/v1alpha"):
            if base.endswith(prefix) and target.startswith(prefix + "/"):
                base = base.removesuffix(prefix)
                break
        url = base + target
        event = None
        result = ""
        limit = None
        body = {}
        if _is_llm_endpoint(method, path):
            data = _decode(raw, headers.get("content-encoding", ""))
            body = json.loads(data)
            if not isinstance(body, dict):
                raise ValueError("object required")
            model = str(body.get("model") or "")
            if provider == Provider.GOOGLE:
                model = path.rsplit("/", 1)[1].split(":")[0]
            stream = bool(body.get("stream")) or path.endswith(":streamGenerateContent")
            if stream and self.config.inject_stream_usage and path in _OPENAI_CHAT_PATHS:
                opts = body.setdefault("stream_options", {})
                if isinstance(opts, dict) and "include_usage" not in opts:
                    opts["include_usage"] = True
                    raw = json.dumps(body).encode()
                    items = [(k, v) for k, v in items if k != "content-encoding"]
            fp = compute_request_fingerprint(model, body)
            err, result = _tool_outcome(body)
            # Explicit successes are assessed as action/result pairs, not
            # raw repeated prompts. Keep the full digest for the ledger.
            loop_fp = "" if result.startswith("ok:") else fp
            if not isinstance(body.get("generationConfig", {}), dict):
                raise ValueError("invalid generation config")
            limit = next((n for n in (body.get("max_output_tokens"), body.get("max_tokens"),
                          body.get("max_completion_tokens"), body.get("generationConfig", {}).get("maxOutputTokens"))
                          if n is not None), None)
            if limit is not None and (type(limit) is not int or not 0 < limit <= 10**9):
                raise ValueError("invalid token limit")
            key = uuid.uuid4().hex
            self.protected += 1
            agent = short_hash(headers.get("x-fusetap-agent", ""))
            decision = br.reserve_estimated(key, model, len(data) // 3 + 1, limit,
                                            fingerprint=loop_fp, error_signature=err)
            if not decision.allowed:
                br.record_blocked(provider, model, path, decision, stream, fp)
                response = br.build_429_response()
                reason = decision.reason.value
                if not decision.tripped:
                    response["error"].update(reason=reason, message=decision.message,
                                             suggested_actions=["Reduce request size or increase budget."])
                return self._json(writer, conn, 429, response, [
                    ("x-should-retry", "false"), ("x-fusetap-reason", reason),
                    ("x-fusetap-tripped", str(decision.tripped).lower())])
            event = RequestEvent(request_id=key, provider=provider, model=model, endpoint=path,
                                 request_fingerprint=fp, streaming=stream, error_signature=err,
                                 status_code=502, metering_status="MISSING",
                                 agent_key=provider.value + ":" + agent + ":")
        await self._relay(method, url, items, raw, event, body, writer, conn, result, limit)

    async def _relay(self, method, url, items, raw, event, body, writer, conn, result, limit):
        h = self.h11
        start = time.monotonic()
        copy = bytearray()
        complete = started = overflow = sse = False
        encoding = ""
        try:
            async with self.client.stream(method, url, headers=_end_to_end(items), content=raw) as response:
                if event:
                    event.status_code = response.status_code
                sse = "text/event-stream" in response.headers.get("content-type", "").lower()
                if event and sse:
                    event.streaming = True
                encoding = response.headers.get("content-encoding", "")
                fields = _end_to_end(response.headers.multi_items()) + [("connection", "close")]
                writer.write(conn.send(h.Response(status_code=response.status_code, headers=fields)))
                started = True
                async for chunk in response.aiter_raw():
                    if event and not overflow:
                        overflow = len(copy) + len(chunk) > MAX_BODY
                        if not overflow:
                            copy.extend(chunk)
                    writer.write(conn.send(h.Data(data=chunk)))
                    await writer.drain()
                complete = True
        except (self.httpx.HTTPError, OSError, h.LocalProtocolError) as exc:
            if not started:
                if event and isinstance(exc, (self.httpx.ConnectError, self.httpx.ConnectTimeout,
                                               self.httpx.ProxyError, self.httpx.PoolTimeout)):
                    event.metering_status = "NOT_APPLICABLE"
                self._json(writer, conn, 502, {"error": {"type": "fusetap_upstream_error"}})
        finally:
            if event:
                event.latency_ms = (time.monotonic() - start) * 1000
                event.termination = "finished" if complete else "interrupted"
                if event.metering_status == "NOT_APPLICABLE":
                    event.termination = "not_sent"
                elif not overflow:
                    _meter(event, copy, encoding, sse, complete)
                    # Only a complete rejection can release exposure without usage.
                    if (complete and event.status_code in (400, 401, 403, 404, 405, 413, 415, 422, 429)
                            and event.metering_status == "MISSING"
                            and (event.termination == "finished" or not copy)):
                        event.metering_status = "NOT_APPLICABLE"
                        event.termination = "rejected"
                cause = ""
                if event.metering_status == "COMPLETE":
                    cause = self.monitor.observe(event, body)
                br = self.breaker
                with br.transaction():
                    if cause:
                        br.state.cache_cause = f"[CAUSE: {cause}]"
                    # A lost response can hide a much longer generation than
                    # the solo prediction. Never shrink partial or reserved risk.
                    risk = 0
                    if event.metering_status not in ("COMPLETE", "NOT_APPLICABLE"):
                        output = min(limit or BURST_OUTPUT_TOKENS, BURST_OUTPUT_TOKENS)
                        risk = round(br.engine.estimate_cost(event.model, 0, output) * NANO)
                    br.record_event(event, result=result, risk_floor=risk)
                label = " METERING DEGRADED" if br.state.unsettled_risk_usd else ""
                self.log(f"{br.state.capability}{label} {event.status_code} {event.model} "
                         f"Confirmed ${br.total_cost:.6f} {br.state.cache_cause}")
        if complete:
            writer.write(conn.send(h.EndOfMessage()))
            await writer.drain()


def run_proxy(proxy_config, breaker, *, status_stream=None):
    with FuseTapProxyServer(proxy_config, breaker, status_stream) as server:
        degraded = " METERING DEGRADED" if breaker.state.unsettled_risk_usd else ""
        server.log(f"FuseTap {breaker.state.capability}{degraded} {server.url} session={breaker.session_id}")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0
