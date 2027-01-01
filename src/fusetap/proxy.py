"""Async loopback HTTP/1.1 reverse proxy with a bounded metering tap."""
from __future__ import annotations

import asyncio
import json
import math
import re
import secrets
import signal
import sqlite3
import sys
import threading
import time
import urllib.parse
import uuid
import zlib
from contextlib import AsyncExitStack, contextmanager
from copy import deepcopy
from dataclasses import dataclass, field, replace
from http import HTTPStatus
from typing import Any, Mapping

from .breaker import BURST_OUTPUT_TOKENS, CircuitBreaker
from .control import active_owner, is_loopback
from .detector import (
    compute_error_signature,
    compute_request_fingerprint,
    normalize_tool_calls,
    normalize_tool_text,
    normalize_tool_data,
    short_hash,
    stable_json,
)
from .ledger import NANO
from .models import (
    AlertEvent,
    FuseReason,
    Provider,
    RequestEvent,
    UsageRecord,
    _UsageSnapshots,
)
from .prefix import PrefixMonitor
from .pricing import PER_MILLION, infer_provider
from .storage import DatabaseBusyError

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
MAX_BODY = 16 << 20


class _PayloadTooLarge(ValueError):
    pass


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
    max_request_bytes: int = MAX_BODY

    def __post_init__(self):
        if self.max_request_bytes <= 0:
            raise ValueError("--max-request-bytes must be positive")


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
    if "/models/" in norm and ":" in norm:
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

    lower_headers = {k.lower(): v for k, v in headers.items()}
    if "x-goog-api-key" in lower_headers:
        return Provider.GOOGLE
    inferred = infer_provider(model=model, endpoint=norm)
    if inferred is not Provider.UNKNOWN:
        return inferred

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


def _parse_connection_tokens(headers) -> set[str]:
    """Extract extra hop-by-hop header names listed in ``Connection`` headers."""
    extra: set[str] = set()
    for name, value in headers:
        if name.lower() == "connection":
            if isinstance(value, bytes):
                value = value.decode("latin1")
            for token in value.split(","):
                tok = token.strip().lower()
                if tok:
                    extra.add(tok)
    return extra


def _invalid_constant(value):
    raise ValueError("non-finite JSON constant")


def _decode(raw, encoding, limit=MAX_BODY, *, partial=False):
    encoding = (encoding or "").strip().lower()
    if not encoding or encoding == "identity":
        return raw
    if encoding not in ("gzip", "deflate"):
        raise ValueError("unsupported encoding")
    if encoding == "gzip":
        # A gzip file may contain multiple members. Bound both their combined
        # output and the unused input copied by zlib at each member boundary.
        data = bytearray()
        decoder = zlib.decompressobj(31)
        for pos in range(0, len(raw), 16384):
            chunk = raw[pos:pos + 16384]
            while chunk:
                if decoder.eof:
                    decoder = zlib.decompressobj(31)
                data.extend(decoder.decompress(chunk, limit + 1 - len(data)))
                if len(data) > limit:
                    raise _PayloadTooLarge
                chunk = decoder.unused_data
        if not decoder.eof and not partial:
            raise ValueError("invalid gzip encoding")
        return data
    decoder = zlib.decompressobj(15)
    try:
        data = decoder.decompress(raw, limit + 1)
    except zlib.error:
        decoder = zlib.decompressobj(-15)
        data = decoder.decompress(raw, limit + 1)
    if len(data) > limit:
        raise _PayloadTooLarge
    if (not decoder.eof and not partial) or decoder.unused_data:
        raise ValueError("invalid encoding")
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
        self.malformed = False
        self.terminal = ""
        self.message_open = False
        self._first_line = True
        self._google_tools: list[str] = []
        self.snapshots = _UsageSnapshots(provider)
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

    @property
    def usage(self):
        return self.snapshots.usage

    @property
    def done(self):
        return self.terminal == "[DONE]"

    def feed_line(self, raw_line: bytes) -> None:
        """Feed one raw SSE line (preserving incremental parsing)."""
        if self.terminal:
            return
        if self._first_line:
            raw_line = raw_line.removeprefix(b"\xef\xbb\xbf")
            self._first_line = False
        try:
            line = raw_line.decode("utf-8").rstrip("\r\n")
        except UnicodeDecodeError:
            self.malformed = True
            return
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
        """EOF cannot dispatch an event without its blank line."""
        if self._data_lines:
            self._data_lines.clear()
            self.malformed = True

    def _consume_data(self, data_str: str) -> None:
        stripped = data_str.strip()
        if stripped == "[DONE]":
            self.terminal = stripped
            return
        if not stripped:
            return
        try:
            obj = json.loads(stripped)
            if isinstance(obj, Mapping):
                self._consume_payload(obj)
        except (ValueError, TypeError, AttributeError, OverflowError, RecursionError):
            # Preserve usage from earlier events even if this frame is incomplete.
            self.malformed = True

    def _consume_payload(self, obj: Mapping[str, Any]) -> None:
        ev_type = obj.get("type")
        if self.provider == Provider.GOOGLE:
            self._google_tools.extend(_extract_response_tool_calls(self.provider, obj))
            if obj.get("error"):
                self.error_signature = compute_error_signature(error=obj["error"])
                self.final_usage = False
            if self.snapshots.add(obj):
                self.final_usage = not self.error_signature
            return
        if ev_type == "message_stop" and self.provider == Provider.ANTHROPIC:
            self.terminal = ev_type
            self.message_open = False
            return

        # --- Anthropic SSE events ---
        if ev_type == "message_start":
            self.message_open = True
            msg = obj.get("message")
            if isinstance(msg, Mapping):
                if msg.get("model"):
                    self.model = str(msg["model"])
                self.snapshots.add(obj)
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
            self.final_usage = self.snapshots.add(obj)
            return

        # --- OpenAI Responses API SSE events ---
        if isinstance(ev_type, str) and ev_type.startswith("response."):
            if ev_type in ("response.completed", "response.incomplete", "response.failed"):
                self.terminal = ev_type
            reported = self.snapshots.add(obj)
            self.final_usage = reported and ev_type in ("response.completed", "response.incomplete")
            self._consume_responses_event(ev_type, obj)
            return

        # --- SSE error event (Anthropic / OpenAI) ---
        if ev_type == "error" or (isinstance(obj.get("error"), Mapping) and "choices" not in obj):
            self.error_signature = compute_error_signature(error=obj)
            return

        # --- OpenAI Chat Completions SSE chunk ---
        if obj.get("model"):
            self.model = str(obj["model"])
        if self.snapshots.add(obj) and self.provider == Provider.OPENAI:
            self.final_usage = True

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


@dataclass
class _ProxyEvent(RequestEvent):
    """Keep diagnostic evidence separate from counters fed to the breaker."""

    partial_usage: UsageRecord | None = None
    preflight_alerts: list[AlertEvent] = field(default_factory=list)

    def to_dict(self):
        row = super().to_dict()
        if self.partial_usage is not None:
            row["usage"] = self.partial_usage.to_dict()
        if self.preflight_alerts:
            # Settlement can rediscover a predicted loop, but the latch is
            # already set so the corresponding trip is only in preflight.
            def identity(alert):
                return alert.kind, alert.details.get("dimension"), alert.details.get("signature")

            seen = {identity(a) for a in self.preflight_alerts}
            alerts = self.preflight_alerts + [a for a in self.alerts if identity(a) not in seen]
            row["alerts"] = [a.to_dict() for a in alerts]
        return row


def _meter(event, raw, encoding, sse, complete, engine):
    """Inspect a bounded copy independently of downstream framing."""
    event.metering_status = "MISSING"
    try:
        data = _decode(raw, encoding, partial=sse and not complete)
        final = True
        if sse:
            acc = _SSEAccumulator(event.provider, event.model)
            for line in data.splitlines():
                acc.feed_line(line)
                if acc.terminal:
                    break
            event.tool_calls = acc.tool_calls()
            event.model, snapshots = acc.model, acc.snapshots
            event.error_signature = acc.error_signature or event.error_signature
            final = acc.final_usage and not (acc.message_open or acc.malformed or acc.error_signature)
            if event.endpoint in _OPENAI_CHAT_PATHS:
                final = final and acc.done
            if not final and event.status_code < 400:
                event.termination = "interrupted"
        else:
            snapshots = _UsageSnapshots(event.provider)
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
                snapshots.add(obj)
                if event.provider == Provider.GOOGLE and obj.get("error"):
                    final = False
                event.tool_calls.extend(_extract_response_tool_calls(event.provider, obj))
                if event.status_code >= 400 or obj.get("error"):
                    event.error_signature = compute_error_signature(event.status_code, obj)
        event.usage = snapshots.usage
        if snapshots.counters:
            # Reject impossible counters before they can overflow SQLite INTEGER
            # and roll back settlement, leaving a permanent in-flight reservation.
            cost = engine.calculate(event.model, event.usage)
            if not 0 <= cost.total_cost * NANO < 2**63:
                raise ValueError("usage exceeds ledger range")
            event.metering_status = "COMPLETE" if final and complete else "PARTIAL"
            if event.metering_status == "COMPLETE":
                event.cost = cost
    except (ValueError, TypeError, AttributeError, OverflowError, RecursionError, zlib.error):
        event.usage = UsageRecord()
        event.termination = "unreadable_usage"


def _end_to_end(headers):
    skip = HOP_BY_HOP_HEADERS | _parse_connection_tokens(headers) | {"x-fusetap-agent"}
    return [(k, v) for k, v in headers if k.lower() not in skip]


def _upstream_headers(headers):
    # Forward raw response bytes, so both the client and the metering tap
    # must understand the coding. Override httpx defaults even on omission.
    fields = []
    encodings = []
    for name, value in _end_to_end(headers):
        if name.lower() != "accept-encoding":
            fields.append((name, value))
            continue
        for item in value.split(","):
            if item.partition(";")[0].strip().lower() in {"gzip", "deflate", "identity"}:
                encodings.append(item.strip())  # Preserve client quality weights.
    fields.append(("accept-encoding", ", ".join(encodings) or "identity"))
    return fields


class FuseTapProxyServer:
    def __init__(self, config, breaker, status_stream=None):
        self.config, self.breaker = config, breaker
        self.output = status_stream or sys.stderr
        self.protected = 0
        self.monitor = PrefixMonitor(breaker.engine, breaker.config.cache_avalanche_min_tokens)
        self.tasks = set()
        self.thread = None
        self._pending_loops = {}
        self._pending_settlements = []
        self._retry = None

    @property
    def url(self):
        host, port = self.server_address
        if ":" in host:
            host = f"[{host}]"
        return f"http://{host}:{port}"

    def start(self):
        if self.thread:
            return
        try:
            import httpx
            import h11
        except ImportError as exc:
            raise RuntimeError("Install proxy dependencies with pip install 'fusetap[proxy]'") from exc
        self.httpx, self.h11 = httpx, h11
        self.ready = threading.Event()
        self.failure = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        self.ready.wait()
        if self.failure:
            self.thread.join()
            self.thread = None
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
        self._shutdown = asyncio.Event()
        self._pending_loops.clear()
        self._pending_settlements.clear()
        self._retry = None
        cfg = self.config
        timeout = self.httpx.Timeout(cfg.timeout, connect=min(10, cfg.timeout), pool=5)
        async with self.httpx.AsyncClient(timeout=timeout) as self.client:
            try:
                # localhost:0 can otherwise allocate different IPv4 and IPv6
                # ports. Choose a single address for both roles.
                host = "127.0.0.1" if cfg.host == "localhost" else cfg.host
                server = await asyncio.start_server(self._accept, host, cfg.port,
                                                    backlog=128, start_serving=False)
            except OSError as exc:
                raise OSError(f"Cannot bind {cfg.host}:{cfg.port} ({exc}). "
                              "Choose another port with --port.") from exc
            async with AsyncExitStack() as stack:
                listeners = [await stack.enter_async_context(server)]
                self.server_address = server.sockets[0].getsockname()[:2]
                host, port = self.server_address
                host = {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(host, host)
                self._control_only_address = None
                if not is_loopback(host):
                    # A specific external interface cannot receive a connection
                    # to loopback. Keep bearer traffic on a separate local port.
                    control = await asyncio.start_server(self._accept, "127.0.0.1", 0, start_serving=False)
                    listeners.append(await stack.enter_async_context(control))
                    self._control_only_address = control.sockets[0].getsockname()
                    host, port = self._control_only_address
                with active_owner(self.breaker, port, host) as self.token:
                    for listener in listeners:
                        await listener.start_serving()
                    self.ready.set()
                    await self._shutdown.wait()
                    for listener in listeners:
                        listener.close()
                    if self.tasks:
                        _, pending = await asyncio.wait(tuple(self.tasks), timeout=0.5)
                        for task in pending:
                            task.cancel()
                        await asyncio.gather(*pending, return_exceptions=True)
                    if self._pending_settlements:
                        self._retry_settlements()

    def stop(self):
        if self.thread:
            if self.thread.is_alive():
                self.loop.call_soon_threadsafe(self._shutdown.set)
            self.thread.join()
            self.thread = None

    shutdown = stop

    def serve_forever(self):
        self.start()
        thread = self.thread
        while thread.is_alive():
            thread.join(.25)

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *args):
        self.stop()

    def log(self, line):
        print(line, file=self.output, flush=True)

    async def _accept(self, reader, writer):
        task = asyncio.current_task()
        if self._shutdown.is_set() or len(self.tasks) >= 128:
            writer.close()
            return
        self.tasks.add(task)
        h = self.h11
        conn = h.Connection(h.SERVER)
        try:
            await self._handle(reader, writer, conn)
        except (OSError, h.LocalProtocolError):
            # The downstream may disappear even while writing an error response.
            pass
        finally:
            writer.close()
            try:
                async with asyncio.timeout(0.5):
                    await writer.wait_closed()
            except (OSError, TimeoutError):
                writer.transport.abort()
            except asyncio.CancelledError:
                writer.transport.abort()
                raise
            finally:
                self.tasks.discard(task)

    async def _handle(self, reader, writer, conn):
        h = self.h11
        limit = self.config.max_request_bytes
        try:
            async with asyncio.timeout(30):
                body = bytearray()
                while True:
                    part = conn.next_event()
                    if part is h.NEED_DATA:
                        chunk = await reader.read(65536)
                        if not chunk:
                            raise ValueError("missing or incomplete request")
                        conn.receive_data(chunk)
                    elif isinstance(part, h.Request):
                        request = part
                        headers = dict(part.headers)
                        if b"content-length" in headers and b"transfer-encoding" in headers:
                            raise ValueError("ambiguous request length")
                        if int(headers.get(b"content-length", 0)) > limit:
                            raise _PayloadTooLarge
                        if conn.they_are_waiting_for_100_continue:
                            writer.write(conn.send(h.InformationalResponse(status_code=100, headers=[])))
                    elif isinstance(part, h.Data):
                        if len(body) + len(part.data) > limit:
                            raise _PayloadTooLarge
                        body.extend(part.data)
                    elif isinstance(part, h.EndOfMessage):
                        break
            # One request per socket. Detect disconnects even while upstream is idle.
            watcher = asyncio.create_task(self._watch_disconnect(reader, asyncio.current_task()))
            try:
                await self._dispatch(request, bytes(body), writer, conn)
            finally:
                watcher.cancel()
                await asyncio.gather(watcher, return_exceptions=True)
        except _PayloadTooLarge:
            error = {"type": "payload_too_large", "max_request_bytes": limit}
            self._json(writer, conn, 413, {"error": error})
        except (sqlite3.Error, DatabaseBusyError) as exc:
            self.log(f"Session database error: {exc}")
            if conn.our_state is h.SEND_RESPONSE:
                self._json(writer, conn, 503, {"error": {"type": "ledger_unavailable"}})
        except (h.RemoteProtocolError, ValueError, TimeoutError, zlib.error, RecursionError):
            if conn.our_state in (h.IDLE, h.SEND_RESPONSE):
                self._json(writer, conn, 400, {"error": {"type": "invalid_request"}})

    @staticmethod
    async def _watch_disconnect(reader, task):
        try:
            # EOF can be a valid write-side half-close. Only a socket error
            # proves disconnect here. Otherwise rely on downstream writes.
            await reader.read(1)
        except OSError:
            task.cancel()

    def _json(self, writer, conn, code, obj, headers=()):
        h = self.h11
        data = json.dumps(obj).encode()
        fields = [("Content-Type", "application/json"), ("Content-Length", str(len(data))),
                  ("Connection", "close"), *headers]
        writer.write(conn.send(h.Response(status_code=code, headers=fields,
                                          reason=HTTPStatus(code).phrase.encode())))
        writer.write(conn.send(h.Data(data=data)))
        writer.write(conn.send(h.EndOfMessage()))

    def _control(self, method, path, headers, raw, writer, conn):
        br = self.breaker
        if path == "/_fusetap/health":
            return self._json(writer, conn, 200, dict(ok=True, session_id=br.session_id, tripped=br.tripped))
        auth = headers.get("authorization", "")
        peer = writer.get_extra_info("peername")
        if not peer or not is_loopback(peer[0]) or not secrets.compare_digest(
                auth.encode(), ("Bearer " + self.token).encode()):
            return self._json(writer, conn, 403, {})
        if method == "POST" and path == "/_fusetap/reset":
            self._flush_settlements()
            with br.transaction():
                br.reset()
                status = br.status()
            self.monitor.history.clear()
            self._pending_loops.clear()
            return self._json(writer, conn, 200, status)
        elif method == "POST" and path == "/_fusetap/config":
            obj = json.loads(raw)
            value = obj.get("max_cost") if isinstance(obj, dict) else None
            if type(value) not in (float, int) or not 0 < value < math.inf:
                return self._json(writer, conn, 400, {})
            br.config.max_cost = value
        elif (method, path) != ("GET", "/_fusetap/status"):
            return self._json(writer, conn, 404, {})
        self._json(writer, conn, 200, br.status(refresh=True))

    def _reserve(self, key, model, prompt, limit, fingerprint, error):
        """Include live requests without advancing durable completion history."""
        br = self.breaker
        with br.transaction() as state:
            alerts = []
            if self._pending_loops and br.loop_detector.threshold and not br.tripped:
                detector = deepcopy(br.loop_detector)
                for request_id, (fp, err) in self._pending_loops.items():
                    if request_id in state["reserved"]:
                        detector.observe(fp, error_signature=err)
                now = time.time()
                loop = detector.peek(fingerprint, error_signature=error, timestamp=now)
                if loop:
                    alerts = [loop, br._trip(FuseReason.LOOP_DETECTED, loop.message, now)]
                    br.commit("fuse_tripped")
                # The prospective detector already checked the full sequence.
                decision = br.reserve_estimated(key, model, prompt, limit)
                decision.alerts.extend(alerts)
            else:
                decision = br.reserve_estimated(key, model, prompt, limit,
                                                fingerprint=fingerprint, error_signature=error)
        # The exclusive session owner runs all admissions on one event loop.
        # No await separates this update from the successful reservation.
        if decision.allowed:
            self._pending_loops[key] = fingerprint, error
        return decision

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
        if self._control_only_address and writer.get_extra_info("sockname") == self._control_only_address:
            return self._json(writer, conn, 404, {})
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
            data = _decode(raw, headers.get("content-encoding", ""), self.config.max_request_bytes)
            body = json.loads(data, parse_constant=_invalid_constant)
            if not isinstance(body, dict):
                raise ValueError("object required")
            model = str(body.get("model") or "")
            if provider == Provider.GOOGLE and "/models/" in path and ":" in path:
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
            generation = body.get("generationConfig")
            if generation is None:
                generation = {}
            if not isinstance(generation, dict):
                raise ValueError("invalid generation config")
            limit = next((n for n in (body.get("max_output_tokens"), body.get("max_tokens"),
                          body.get("max_completion_tokens"), generation.get("maxOutputTokens"))
                          if n is not None), None)
            if limit is not None and (type(limit) is not int or not 0 < limit <= 10**9):
                raise ValueError("invalid token limit")
            key = uuid.uuid4().hex
            self.protected += 1
            agent = short_hash(headers.get("x-fusetap-agent", ""))
            self._flush_settlements()
            decision = self._reserve(key, model, len(data) // 3 + 1, limit, loop_fp, err)
            if not decision.allowed:
                br.record_blocked(provider, model, path, decision, stream, fp)
                response = br.build_429_response()
                reason = decision.reason.value
                if provider == Provider.GOOGLE:
                    response["error"].update(code=429, status="RESOURCE_EXHAUSTED")
                if not decision.tripped:
                    response["error"].update(reason=reason, message=decision.message,
                                             suggested_actions=["Reduce request size or increase budget."])
                return self._json(writer, conn, 429, response, [
                    ("x-should-retry", "false"), ("x-fusetap-reason", reason),
                    ("x-fusetap-tripped", str(decision.tripped).lower())])
            event = _ProxyEvent(request_id=key, session_id=br.session_id, provider=provider,
                                model=model, endpoint=path, preflight_alerts=decision.alerts,
                                request_fingerprint=fp, streaming=stream, error_signature=err,
                                status_code=502, metering_status="MISSING",
                                agent_key=provider.value + ":" + agent + ":")
        try:
            await self._relay(method, url, items, raw, event, body, writer, conn, result, limit)
        finally:
            if event:
                self._pending_loops.pop(event.request_id, None)

    async def _relay(self, method, url, items, raw, event, body, writer, conn, result, limit):
        h = self.h11
        start = time.monotonic()
        copy = bytearray()
        complete = started = overflow = sse = False
        encoding = ""
        try:
            async with self.client.stream(method, url, headers=_upstream_headers(items), content=raw) as response:
                if event:
                    event.status_code = response.status_code
                sse = "text/event-stream" in response.headers.get("content-type", "").lower()
                if event and sse:
                    event.streaming = True
                encoding = response.headers.get("content-encoding", "")
                fields = _end_to_end([(k.decode("ascii"), v) for k, v in response.headers.raw])
                fields.append(("connection", "close"))
                head = h.Response(status_code=response.status_code, headers=fields)
                # Flush SSE headers immediately. For JSON, keep the option to
                # report a gateway error until the first body bytes arrive.
                if sse or response.status_code >= 400:
                    writer.write(conn.send(head))
                    started = True
                async for chunk in response.aiter_raw():
                    if not started:
                        writer.write(conn.send(head))
                        started = True
                    if event and not overflow:
                        overflow = len(copy) + len(chunk) > MAX_BODY
                        if not overflow:
                            copy.extend(chunk)
                    writer.write(conn.send(h.Data(data=chunk)))
                    await writer.drain()
                if not started:
                    writer.write(conn.send(head))
                    started = True
                complete = True
        except (self.httpx.HTTPError, self.httpx.InvalidURL) as exc:
            # Once headers are on the wire, close without a false end-of-message.
            if not started:
                code = 504 if isinstance(exc, self.httpx.TimeoutException) else 502
                if event:
                    event.status_code = code
                    if isinstance(exc, (self.httpx.ConnectError, self.httpx.ConnectTimeout,
                                        self.httpx.ProxyError, self.httpx.PoolTimeout,
                                        self.httpx.InvalidURL, self.httpx.UnsupportedProtocol)):
                        event.metering_status = "NOT_APPLICABLE"
                self._json(writer, conn, code, {"error": {"type": "fusetap_upstream_error"}})
        finally:
            if event:
                event.latency_ms = (time.monotonic() - start) * 1000
                event.termination = "finished" if complete else "interrupted"
                if event.metering_status == "NOT_APPLICABLE":
                    event.termination = "not_sent"
                elif not overflow:
                    if copy:
                        _meter(event, copy, encoding, sse, complete, self.breaker.engine)
                    # Only a complete rejection can release exposure without usage.
                    if (complete and event.status_code in (400, 401, 403, 404, 405, 413, 415, 422, 429)
                            and event.metering_status == "MISSING" and event.termination == "finished"):
                        event.metering_status = "NOT_APPLICABLE"
                        event.termination = "rejected"
                self.monitor.observe(event, body)
                br = self.breaker
                # A lost response can hide a much longer generation than
                # the solo prediction. Never shrink partial or reserved risk.
                risk = 0
                if event.metering_status not in ("COMPLETE", "NOT_APPLICABLE"):
                    output = min(limit or BURST_OUTPUT_TOKENS, BURST_OUTPUT_TOKENS)
                    price = br.engine.get_pricing(event.model, prompt_tokens=event.usage.total_prompt_tokens)
                    multiplier = br.engine.effective_multiplier(event.model)
                    risk = round(output * price.output * (multiplier / PER_MILLION) * NANO)
                    if not event.usage.is_empty:
                        observed = br.engine.calculate(event.model, event.usage)
                        risk = max(risk, round(observed.total_cost * NANO))
                        event = replace(event, partial_usage=event.usage, usage=UsageRecord())
                self._pending_settlements.append((event, result, risk))
                try:
                    self._flush_settlements()
                except (sqlite3.Error, DatabaseBusyError) as exc:
                    self.log(f"Settlement database error for {event.request_id}: {exc}")
                    if isinstance(exc, DatabaseBusyError) and self._retry is None:
                        self._retry = self.loop.call_later(.25, self._retry_settlements)
                else:
                    label = " METERING DEGRADED" if br.state.unsettled_risk_usd else ""
                    self.log(f"{br.state.capability}{label} {event.status_code} {event.model} "
                             f"Confirmed ${br.total_cost:.6f} {event.prefix_diff.get('tag', '')}")
        if complete:
            writer.write(conn.send(h.EndOfMessage()))
            await writer.drain()

    def _flush_settlements(self, *, nowait=False):
        # Preserve completion order across contention. A failed commit leaves
        # the durable reservations intact and blocks further admission.
        if self._pending_settlements:
            with self.breaker.transaction(nowait=nowait):
                for event, result, risk in self._pending_settlements:
                    self.breaker.record_event(event, result=result, risk_floor=risk)
            self._pending_settlements.clear()

    def _retry_settlements(self):
        self._retry = None
        try:
            self._flush_settlements(nowait=True)
        except DatabaseBusyError:
            if not self._shutdown.is_set():
                self._retry = self.loop.call_later(.25, self._retry_settlements)
        except sqlite3.Error as exc:
            self.log(f"Settlement database error on retry: {exc}")


@contextmanager
def shutdown_signals(*, interactive=False):
    """Defer shutdown to the CLI thread, outside signal handlers and locks."""
    pending = []
    previous = {}
    if threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            if signal.getsignal(sig) == signal.SIG_IGN:
                continue
            # A caught disposition resets on exec, so the child can still
            # handle terminal Ctrl+C normally even if it uses the default.
            if interactive and sig == signal.SIGINT:
                previous[sig] = signal.signal(sig, lambda signum, frame: None)
            else:
                previous[sig] = signal.signal(sig, lambda signum, frame: pending.append(signum))
    try:
        yield pending
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def run_proxy(proxy_config, breaker, *, status_stream=None):
    with shutdown_signals() as signals, FuseTapProxyServer(proxy_config, breaker, status_stream) as server:
        degraded = " METERING DEGRADED" if breaker.state.unsettled_risk_usd else ""
        server.log(f"FuseTap {breaker.state.capability}{degraded} {server.url} session={breaker.session_id}")
        while not signals and server.thread.is_alive():
            server.thread.join(.1)
    return 0
