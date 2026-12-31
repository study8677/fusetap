"""Local JSONL session log watcher & coding-agent hook engine for FuseTap.

Supports zero-dependency parsing, one-shot scanning, real-time ``tail -f``
watching, and Claude Code / Codex hook interception using the same
``CircuitBreaker`` (budget, burn-rate, loop, and cache-avalanche detectors)
as the HTTP proxy.

Supported JSONL log formats (auto-detected per line):
  * **Claude Code** (``~/.claude/projects/*/*.jsonl``)
  * **Codex CLI** (``~/.codex/sessions/**/*.jsonl``)
  * **Antigravity (AGY) / Gemini / OpenAI / Anthropic / FuseTap** JSONL logs
"""

from __future__ import annotations

import glob as globlib
import hashlib
import json
import math
import os
import re
import sys
import threading
import time
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, TextIO

from .breaker import CircuitBreaker
from .detector import (
    compute_error_signature,
    compute_request_fingerprint,
    normalize_tool_calls,
    normalize_tool_data,
    normalize_tool_text,
    short_hash,
)
from .ledger import (
    NANO,
    get_sessions_dir,
    load_events,
    summarize_session,
    summarize_events,
)
from .models import (
    ALERT_BUDGET_WARNING,
    ALERT_CACHE_AVALANCHE,
    ALERT_FUSE_TRIPPED,
    ALERT_LOOP_DETECTED,
    AlertEvent,
    BreakerDecision,
    CostBreakdown,
    FuseConfig,
    FuseReason,
    Provider,
    RequestEvent,
    SessionSummary,
    UsageRecord,
    _UsageSnapshots,
    extract_usage,
    extract_usage_from_anthropic,
    extract_usage_from_google,
    extract_usage_from_openai,
)
from .prefix import MAX_BASELINES, PrefixMonitor
from .pricing import PricingEngine, calculate_cost, infer_provider, normalize_model_name

_EXIT_CODE_RE = re.compile(r"(?i)\bexit\s+code:\s*([1-9]\d*)")
_GLOB_CHARS = frozenset("*?[")
_MAX_HOOK_BYTES = 16 * 1024 * 1024
_ANCHOR_BYTES = 4096

_PRE_HOOK_EVENTS = frozenset(
    {"pretooluse", "pre_tool_use", "before_tool_call", "pre_tool", "tool_call"}
)
_POST_FAILURE_HOOK_EVENTS = frozenset(
    {"posttoolusefailure", "post_tool_use_failure", "tool_error", "tool_failure"}
)
_POST_HOOK_EVENTS = frozenset(
    {"posttooluse", "post_tool_use", "after_tool_call", "post_tool"}
)
_STOP_HOOK_EVENTS = frozenset(
    {"stop", "subagentstop", "subagent_stop", "session_end"}
)


# --------------------------------------------------------------------------- #
# Timestamp & payload helpers
# --------------------------------------------------------------------------- #


def _parse_timestamp(value: Any) -> float:
    """Parse ISO-8601 or epoch seconds, milliseconds, microseconds or nanoseconds."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return 0.0
    try:
        ts = float(value)
    except OverflowError:
        return 0.0
    except ValueError:
        s = value.strip()
        try:
            if s.endswith(("Z", "z")):
                s = s[:-1] + "+00:00"
            dt = datetime.fromisoformat(s)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.timestamp()
        except (OSError, OverflowError, ValueError):
            return 0.0
    if ts >= 1e17:
        ts /= 1e9
    elif ts >= 1e14:
        ts /= 1e6
    elif ts >= 1e12:
        ts /= 1e3
    return ts if 0 < ts <= 253402300799 else 0.0


def _extract_timestamp(data: Mapping[str, Any]) -> float:
    for key in ("timestamp", "ts", "created_at", "created", "time"):
        ts = _parse_timestamp(data.get(key))
        if ts > 0:
            return ts
    for wrapper in ("message", "payload", "response", "metadata"):
        inner = data.get(wrapper)
        if isinstance(inner, Mapping):
            for key in ("timestamp", "ts", "created_at", "created"):
                ts = _parse_timestamp(inner.get(key))
                if ts > 0:
                    return ts
    return 0.0


def _extract_session_id(data: Mapping[str, Any], default: str = "") -> str:
    for key in ("session_id", "sessionId", "conversation_id", "conversationId"):
        val = data.get(key)
        if isinstance(val, str) and val.strip():
            return val
    payload = data.get("payload")
    if isinstance(payload, Mapping):
        if data.get("type") == "session_meta" and isinstance(payload.get("id"), str):
            val = payload["id"]
            if val.strip():
                return val
        for key in ("session_id", "sessionId"):
            val = payload.get(key)
            if isinstance(val, str) and val.strip():
                return val
    return default


def _status_code(data):
    value = data.get("status_code")
    if isinstance(value, str) and re.fullmatch(r"[1-5][0-9]{2}", value.strip()):
        return int(value)
    return value if type(value) is int and 100 <= value <= 599 else 200


def _request_body(data):
    """Only explicit request fields are evidence. Assistant output is not history."""
    for key in ("request", "request_body", "body"):
        value = data.get(key)
        if isinstance(value, dict):
            return value["body"] if isinstance(value.get("body"), dict) else value
    return data


def _has_prefix(body):
    return any(key in body for key in ("system", "instructions", "systemInstruction",
               "system_instruction", "tools", "messages", "input", "contents", "prompt"))


def _extract_model(data: Mapping[str, Any]) -> str:
    for key in ("model", "model_name", "modelName", "modelVersion", "model_version"):
        val = data.get(key)
        if isinstance(val, str) and val.strip() and val.strip() != "<synthetic>":
            return val.strip()
    for wrapper in ("message", "payload", "response", "metadata", "result"):
        inner = data.get(wrapper)
        if isinstance(inner, Mapping):
            for key in ("model", "model_name", "modelName", "modelVersion", "model_version"):
                val = inner.get(key)
                if isinstance(val, str) and val.strip() and val.strip() != "<synthetic>":
                    return val.strip()
            info = inner.get("info")
            if isinstance(info, Mapping):
                val = info.get("model") or info.get("model_name")
                if isinstance(val, str) and val.strip():
                    return val.strip()
    return ""


def _text_from_content(content: Any) -> str:
    """Flatten string or Anthropic/OpenAI content block list to plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping):
                txt = item.get("text") or item.get("content") or item.get("message")
                if isinstance(txt, str):
                    parts.append(txt)
        return "\n".join(parts)
    if isinstance(content, Mapping):
        for key in ("message", "error", "stderr", "output", "text", "content"):
            val = content.get(key)
            if isinstance(val, str) and val.strip():
                return val
    return str(content)


def _extract_tool_calls_from_mapping(obj: Mapping[str, Any]) -> list[str]:
    """Extract normalized tool calls from Anthropic, OpenAI, Gemini, or generic payloads."""
    raw_calls: list[Any] = []

    # Direct tool_calls list
    if isinstance(obj.get("tool_calls"), list):
        raw_calls.extend(obj["tool_calls"])

    # Single tool_name / function_call / functionCall
    if obj.get("tool_name"):
        args: Any = None
        for k in ("tool_input", "args", "arguments", "input", "parameters"):
            if k in obj:
                args = obj[k]
                break
        raw_calls.append({"name": obj["tool_name"], "input": args})
    if isinstance(obj.get("function_call"), Mapping):
        raw_calls.append(obj["function_call"])
    if isinstance(obj.get("functionCall"), Mapping):
        raw_calls.append(obj["functionCall"])

    # Anthropic content blocks
    content = obj.get("content")
    if isinstance(content, list):
        for block in content:
            if isinstance(block, Mapping):
                if block.get("type") == "tool_use":
                    raw_calls.append(block)
                elif isinstance(block.get("functionCall"), Mapping):
                    raw_calls.append(block["functionCall"])

    # OpenAI Chat Completions choices
    choices = obj.get("choices")
    if isinstance(choices, list):
        for choice in choices:
            if not isinstance(choice, Mapping):
                continue
            msg = choice.get("message")
            if isinstance(msg, Mapping):
                if isinstance(msg.get("tool_calls"), list):
                    raw_calls.extend(msg["tool_calls"])
                if isinstance(msg.get("function_call"), Mapping):
                    raw_calls.append(msg["function_call"])

    # OpenAI Responses API output items
    output = obj.get("output")
    if isinstance(output, list):
        for item in output:
            if isinstance(item, Mapping) and item.get("type") in (
                "function_call",
                "custom_tool_call",
                "tool_use",
            ):
                raw_calls.append(item)

    # Google Gemini candidates[].content.parts[].functionCall
    candidates = obj.get("candidates")
    if isinstance(candidates, list):
        for cand in candidates:
            if not isinstance(cand, Mapping):
                continue
            c_content = cand.get("content")
            if isinstance(c_content, Mapping) and isinstance(c_content.get("parts"), list):
                for part in c_content["parts"]:
                    if isinstance(part, Mapping) and isinstance(part.get("functionCall"), Mapping):
                        raw_calls.append(part["functionCall"])

    return normalize_tool_calls(raw_calls)


def _extract_codex_tool_output_error(payload: Mapping[str, Any]) -> str | None:
    """Detect an error in a Codex ``function_call_output`` / ``custom_tool_call_output``."""
    if payload.get("is_error") is True or payload.get("error"):
        err = payload.get("error") or payload.get("output") or "tool_error"
        return compute_error_signature(error=err)
    out = payload.get("output")
    if isinstance(out, str):
        s = out.strip()
        if s.startswith("{"):
            try:
                parsed = json.loads(s)
                if isinstance(parsed, Mapping):
                    out = parsed
            except ValueError:
                pass
    if isinstance(out, Mapping):
        if out.get("is_error") is True or out.get("error"):
            return compute_error_signature(error=out.get("error") or out.get("output") or out)
        meta = out.get("metadata") if isinstance(out.get("metadata"), Mapping) else {}
        exit_code = out.get("exit_code", meta.get("exit_code"))
        if isinstance(exit_code, int) and exit_code != 0:
            return compute_error_signature(error=out.get("output") or f"exit_code:{exit_code}")
    elif isinstance(out, str):
        if _EXIT_CODE_RE.search(out):
            return compute_error_signature(error=out)
    return None


def _extract_claude_user_error(data: Mapping[str, Any]) -> str | None:
    """Detect ``tool_result`` with ``is_error: True`` in a Claude Code ``user`` line."""
    # Top-level tool_result
    if data.get("type") == "tool_result" and data.get("is_error") is True:
        txt = _text_from_content(data.get("content")) or str(data.get("error") or "tool_error")
        return compute_error_signature(error=txt)

    msg = data.get("message")
    if isinstance(msg, Mapping):
        content = msg.get("content")
        if isinstance(content, list):
            errors: list[str] = []
            for block in content:
                if (
                    isinstance(block, Mapping)
                    and block.get("type") == "tool_result"
                    and block.get("is_error") is True
                ):
                    txt = _text_from_content(block.get("content")) or "tool_error"
                    errors.append(txt)
            if errors:
                return compute_error_signature(error="\n".join(errors))

    tur = data.get("toolUseResult")
    if isinstance(tur, Mapping) and (tur.get("is_error") is True or tur.get("isError") is True):
        txt = _text_from_content(tur.get("error") or tur.get("stderr") or tur.get("content") or tur)
        return compute_error_signature(error=txt)
    return None


def _is_fusetap_event_dict(data: Mapping[str, Any]) -> bool:
    """Heuristic check for FuseTap's own serialized ``RequestEvent`` JSONL line."""
    usage = data.get("usage")
    cost = data.get("cost")
    if not (isinstance(usage, Mapping) and isinstance(cost, Mapping)):
        return False
    has_fusetap_usage = any(
        k in usage for k in ("cache_read_tokens", "cache_creation_tokens", "input_tokens")
    )
    has_fusetap_cost = "total_cost" in cost or "pricing_model" in cost
    has_fusetap_meta = any(
        k in data for k in ("request_fingerprint", "blocked", "estimated_saved_usd", "source")
    )
    return has_fusetap_usage and has_fusetap_cost and has_fusetap_meta


def _extract_generic_usage(
    data: Mapping[str, Any], provider: Provider
) -> tuple[UsageRecord, Provider]:
    """Find and extract usage from generic/AGY/Gemini/OpenAI/Anthropic dicts."""
    # Check Gemini usageMetadata first (top-level or nested)
    for container in (
        data,
        data.get("response"),
        data.get("message"),
        data.get("result"),
        data.get("payload"),
        data.get("metadata"),
    ):
        if not isinstance(container, Mapping):
            continue
        for key in ("usageMetadata", "usage_metadata"):
            um = container.get(key)
            if isinstance(um, Mapping):
                usage = extract_usage_from_google(um)
                if not usage.is_empty:
                    return usage, (Provider.GOOGLE if provider is Provider.UNKNOWN else provider)

    # Check usage / token_usage dicts
    for container in (
        data,
        data.get("message"),
        data.get("response"),
        data.get("payload"),
        data.get("result"),
        data.get("metadata"),
    ):
        if not isinstance(container, Mapping):
            continue
        for key in ("usage", "token_usage"):
            u = container.get(key)
            if isinstance(u, Mapping):
                # Sniff Google fields inside usage too
                if "promptTokenCount" in u or "prompt_token_count" in u:
                    usage = extract_usage_from_google(u)
                    p = Provider.GOOGLE if provider is Provider.UNKNOWN else provider
                elif (
                    provider is Provider.OPENAI
                    or "prompt_tokens" in u
                    or "input_tokens_details" in u
                    or "cached_input_tokens" in u
                    or "reasoning_output_tokens" in u
                ):
                    usage = extract_usage_from_openai(u)
                    p = Provider.OPENAI if provider is Provider.UNKNOWN else provider
                elif (
                    provider is Provider.ANTHROPIC
                    or "cache_read_input_tokens" in u
                    or "cache_creation_input_tokens" in u
                ):
                    usage = extract_usage_from_anthropic(u)
                    p = Provider.ANTHROPIC if provider is Provider.UNKNOWN else provider
                else:
                    usage = extract_usage(provider, u)
                    p = provider
                if not usage.is_empty:
                    return usage, p

    return UsageRecord(), provider


def _usage_diff(cur: UsageRecord, prev: UsageRecord) -> UsageRecord:
    return UsageRecord(**{key: count - getattr(prev, key) for key, count in cur.to_dict().items()})


def _codex_delta(info, previous):
    """Advance each cumulative counter only once, even on partial or stale rows."""
    previous = previous or UsageRecord()
    raw = info["total_token_usage"]
    current = extract_usage_from_openai(raw)
    last = extract_usage_from_openai(info.get("last_token_usage"))
    delta = _counter_advance(current, previous)
    if "cached_input_tokens" not in raw and not current.cache_read_tokens:
        delta.cache_read_tokens = min(delta.input_tokens, last.cache_read_tokens)
        delta.input_tokens -= delta.cache_read_tokens
    if "reasoning_output_tokens" not in raw and not current.reasoning_tokens:
        delta.reasoning_tokens = min(delta.output_tokens, last.reasoning_tokens)
    return delta, previous + delta


def _counter_advance(current, previous):
    """Only newly observed volume can be billed across a counter boundary."""
    prompt = max(current.total_prompt_tokens - previous.total_prompt_tokens, 0)
    output = max(current.output_tokens - previous.output_tokens, 0)
    writes = min(prompt, max(current.cache_creation_tokens - previous.cache_creation_tokens, 0))
    reads = min(prompt - writes, max(current.cache_read_tokens - previous.cache_read_tokens, 0))
    reasoning = min(output, max(current.reasoning_tokens - previous.reasoning_tokens, 0))
    delta = UsageRecord(prompt - reads - writes, output, reads, writes, reasoning_tokens=reasoning)
    for field in ("cache_write_1h_tokens", "cache_write_30m_tokens", "cache_write_12h_tokens"):
        count = min(writes, max(getattr(current, field) - getattr(previous, field), 0))
        setattr(delta, field, count)
        writes -= count
    return delta


def _merge_unique(first: list[str], second: list[str]) -> list[str]:
    if not first:
        return list(second)
    if not second:
        return list(first)
    out = list(first)
    for item in second:
        if item not in out:
            out.append(item)
    return out


# --------------------------------------------------------------------------- #
# Internal parsed-line classification (shared by parse_log_line & LogStreamParser)
# --------------------------------------------------------------------------- #


@dataclass
class _ParsedLine:
    """Intermediate representation of one JSONL line before stateful merging."""

    event: RequestEvent | None = None
    is_partial: bool = False  # split-line tool call or tool error (no usage)
    model: str = ""
    provider: Provider = Provider.UNKNOWN
    session_id: str = ""
    timestamp: float = 0.0
    tool_calls: list[str] = field(default_factory=list)
    error_signature: str | None = None
    codex_total_usage: UsageRecord | None = None
    codex_total_only: bool = False


def _parse_json_object(
    data: Mapping[str, Any],
    *,
    default_session_id: str = "",
    source: str = "watch",
    engine: PricingEngine | None = None,
    fallback_model: str = "",
    prev_codex_total: UsageRecord | None = None,
) -> _ParsedLine:
    """Decode one already-parsed JSON dict across all supported agent log formats."""
    ts = _extract_timestamp(data)
    sid = _extract_session_id(data, default_session_id)
    model = _extract_model(data) or _extract_model(_request_body(data))
    eff_model = model or fallback_model
    rec_type = str(data.get("type") or "").strip()

    # 1. FuseTap's own RequestEvent JSONL
    if _is_fusetap_event_dict(data):
        ev = RequestEvent.from_dict(data)
        if not ev.session_id and sid:
            ev.session_id = sid
        if not ev.model and eff_model:
            ev.model = eff_model
        if ev.provider is Provider.UNKNOWN and ev.model:
            ev.provider = infer_provider(ev.model, ev.endpoint)
        if not ev.cost.pricing_model and not ev.usage.is_empty:
            ev.cost = calculate_cost(ev.model, ev.usage, engine=engine)
        return _ParsedLine(
            event=ev,
            model=ev.model,
            provider=ev.provider,
            session_id=ev.session_id,
            timestamp=ev.timestamp or ts,
        )

    # 2. Codex CLI metadata / context lines
    if rec_type == "session_meta":
        prov = infer_provider(model) if model else Provider.OPENAI
        return _ParsedLine(model=model, provider=prov, session_id=sid, timestamp=ts)

    if rec_type == "turn_context":
        prov = infer_provider(model) if model else Provider.OPENAI
        return _ParsedLine(model=model, provider=prov, session_id=sid, timestamp=ts)

    # 3. Codex CLI event_msg
    if rec_type == "event_msg" and isinstance(data.get("payload"), Mapping):
        payload = data["payload"]
        ptype = str(payload.get("type") or "")
        if ptype == "token_count":
            info = payload.get("info")
            usage_dict: Mapping[str, Any] | None = None
            total_usage_rec: UsageRecord | None = None
            used_total_only = False

            if isinstance(info, Mapping):
                if isinstance(info.get("total_token_usage"), Mapping):
                    usage, total_usage_rec = _codex_delta(info, prev_codex_total)
                    used_total_only = True
                elif isinstance(info.get("last_token_usage"), Mapping):
                    usage_dict = info["last_token_usage"]
                elif isinstance(info.get("usage"), Mapping):
                    usage_dict = info["usage"]
            elif isinstance(payload.get("usage"), Mapping):
                usage_dict = payload["usage"]
            elif "input_tokens" in payload or "output_tokens" in payload:
                usage_dict = payload

            if usage_dict is not None:
                usage = extract_usage_from_openai(usage_dict)
            elif not used_total_only:
                return _ParsedLine(
                    model=model,
                    provider=infer_provider(eff_model) if eff_model else Provider.OPENAI,
                    session_id=sid,
                    timestamp=ts,
                    codex_total_usage=total_usage_rec,
                )

            if usage.is_empty:
                return _ParsedLine(
                    model=model,
                    provider=infer_provider(eff_model) if eff_model else Provider.OPENAI,
                    session_id=sid,
                    timestamp=ts,
                    codex_total_usage=total_usage_rec,
                )

            prov = infer_provider(eff_model)
            if prov is Provider.UNKNOWN:
                prov = Provider.OPENAI
            cost = calculate_cost(eff_model, usage, engine=engine)
            ev = RequestEvent(
                timestamp=ts,
                session_id=sid,
                source=source,
                provider=prov,
                model=eff_model,
                endpoint="codex:token_count",
                status_code=200,
                usage=usage,
                cost=cost,
            )
            return _ParsedLine(
                event=ev,
                model=model,
                provider=prov,
                session_id=sid,
                timestamp=ts,
                codex_total_usage=total_usage_rec,
                codex_total_only=used_total_only,
            )

        if ptype in ("error", "agent_error", "stream_error"):
            err_msg = payload.get("message") or payload.get("error") or payload
            err_sig = compute_error_signature(error=err_msg)
            prov = infer_provider(eff_model) if eff_model else Provider.OPENAI
            ev = RequestEvent(
                timestamp=ts,
                session_id=sid,
                source=source,
                provider=prov,
                model=eff_model,
                endpoint=f"codex:{ptype}",
                status_code=500,
                error_signature=err_sig,
            )
            return _ParsedLine(
                event=ev,
                model=model,
                provider=prov,
                session_id=sid,
                timestamp=ts,
                error_signature=err_sig,
            )

        return _ParsedLine(model=model, session_id=sid, timestamp=ts)

    # 4. Codex CLI response_item / direct function_call / custom_tool_call
    if rec_type in ("response_item", "function_call", "custom_tool_call"):
        payload = data.get("payload") if rec_type == "response_item" else data
        if not isinstance(payload, Mapping):
            return _ParsedLine(session_id=sid, timestamp=ts)
        ptype = str(payload.get("type") or rec_type)

        if ptype in ("function_call", "custom_tool_call"):
            tcalls = normalize_tool_calls(payload)
            usage, prov = _extract_generic_usage(data, infer_provider(eff_model))
            if prov is Provider.UNKNOWN:
                prov = Provider.OPENAI
            fp = compute_request_fingerprint(eff_model, None, tool_calls=tcalls) if tcalls else ""
            cost = calculate_cost(eff_model, usage, engine=engine) if not usage.is_empty else CostBreakdown()
            ev = RequestEvent(
                timestamp=ts,
                session_id=sid,
                source=source,
                provider=prov,
                model=eff_model,
                endpoint=f"codex:{ptype}",
                status_code=200,
                usage=usage,
                cost=cost,
                request_fingerprint=fp,
                tool_calls=tcalls,
            )
            return _ParsedLine(
                event=ev,
                is_partial=usage.is_empty,
                model=model,
                provider=prov,
                session_id=sid,
                timestamp=ts,
                tool_calls=tcalls,
            )

        if ptype in ("function_call_output", "custom_tool_call_output"):
            err_sig = _extract_codex_tool_output_error(payload)
            if not err_sig:
                return _ParsedLine(model=model, session_id=sid, timestamp=ts)
            prov = infer_provider(eff_model) if eff_model else Provider.OPENAI
            ev = RequestEvent(
                timestamp=ts,
                session_id=sid,
                source=source,
                provider=prov,
                model=eff_model,
                endpoint=f"codex:{ptype}",
                status_code=200,
                error_signature=err_sig,
            )
            return _ParsedLine(
                event=ev,
                is_partial=True,
                model=model,
                provider=prov,
                session_id=sid,
                timestamp=ts,
                error_signature=err_sig,
            )

        # response_item with message / usage
        usage, prov = _extract_generic_usage(data, infer_provider(eff_model))
        tcalls = _extract_tool_calls_from_mapping(payload)
        if usage.is_empty and not tcalls:
            return _ParsedLine(model=model, session_id=sid, timestamp=ts)
        if prov is Provider.UNKNOWN:
            prov = Provider.OPENAI
        fp = compute_request_fingerprint(eff_model, payload.get("content"), tool_calls=tcalls)
        cost = calculate_cost(eff_model, usage, engine=engine) if not usage.is_empty else CostBreakdown()
        ev = RequestEvent(
            timestamp=ts,
            session_id=sid,
            source=source,
            provider=prov,
            model=eff_model,
            endpoint=f"codex:{ptype}",
            status_code=200,
            usage=usage,
            cost=cost,
            request_fingerprint=fp,
            tool_calls=tcalls,
        )
        return _ParsedLine(
            event=ev,
            is_partial=usage.is_empty,
            model=model,
            provider=prov,
            session_id=sid,
            timestamp=ts,
            tool_calls=tcalls,
        )

    # 5. Claude Code JSONL: assistant
    if rec_type == "assistant" and isinstance(data.get("message"), Mapping):
        msg = data["message"]
        prov = infer_provider(eff_model)
        if prov is Provider.UNKNOWN:
            prov = Provider.ANTHROPIC

        usage = UsageRecord()
        if isinstance(msg.get("usage"), Mapping):
            usage = extract_usage_from_anthropic(msg)
        elif isinstance(data.get("usage"), Mapping):
            usage = extract_usage_from_anthropic(data)

        tcalls = _extract_tool_calls_from_mapping(msg)
        if not tcalls:
            tcalls = _extract_tool_calls_from_mapping(data)

        err_sig: str | None = None
        status_code = _status_code(data)
        if data.get("isApiErrorMessage") or data.get("error"):
            err_sig = compute_error_signature(
                status_code=status_code if status_code >= 400 else None,
                error=data.get("error") or _text_from_content(msg.get("content")) or "api_error",
            )

        if usage.is_empty and not tcalls and not err_sig:
            return _ParsedLine(model=model, provider=prov, session_id=sid, timestamp=ts)

        fp = str(data.get("request_fingerprint") or "")
        if not fp:
            if tcalls:
                fp = compute_request_fingerprint(eff_model, msg.get("content"), tool_calls=tcalls)
            elif msg.get("content"):
                fp = compute_request_fingerprint(eff_model, msg.get("content"))
        cost = calculate_cost(eff_model, usage, engine=engine) if not usage.is_empty else CostBreakdown()
        ev = RequestEvent(
            timestamp=ts,
            session_id=sid,
            source=source,
            provider=prov,
            model=eff_model,
            endpoint="claude_code:assistant",
            status_code=status_code,
            usage=usage,
            cost=cost,
            request_fingerprint=fp,
            tool_calls=tcalls,
            error_signature=err_sig,
        )
        return _ParsedLine(
            event=ev,
            is_partial=False,
            model=model,
            provider=prov,
            session_id=sid,
            timestamp=ts,
            tool_calls=tcalls,
            error_signature=err_sig,
        )

    # 6. Claude Code JSONL: user / tool_result error
    if rec_type in ("user", "tool_result"):
        err_sig = _extract_claude_user_error(data)
        if not err_sig:
            return _ParsedLine(model=model, session_id=sid, timestamp=ts)
        prov = infer_provider(eff_model) if eff_model else Provider.ANTHROPIC
        ev = RequestEvent(
            timestamp=ts,
            session_id=sid,
            source=source,
            provider=prov,
            model=eff_model,
            endpoint="claude_code:tool_result",
            status_code=200,
            error_signature=err_sig,
        )
        return _ParsedLine(
            event=ev,
            is_partial=True,
            model=model,
            provider=prov,
            session_id=sid,
            timestamp=ts,
            error_signature=err_sig,
        )

    # Known non-usage metadata record types
    if rec_type in (
        "summary",
        "system",
        "file-history-snapshot",
        "progress",
        "queue-operation",
        "init",
        "heartbeat",
    ):
        usage_check, _ = _extract_generic_usage(data, infer_provider(eff_model))
        if usage_check.is_empty and not data.get("error"):
            return _ParsedLine(model=model, session_id=sid, timestamp=ts)

    # 7. Antigravity (AGY) / Gemini / OpenAI / Anthropic / Generic Agent JSONL
    inferred_prov = infer_provider(eff_model, str(data.get("endpoint") or ""))
    if isinstance(data.get("provider"), str) and data["provider"].strip():
        explicit_prov = Provider(data["provider"])
        if explicit_prov is not Provider.UNKNOWN:
            inferred_prov = explicit_prov

    usage, prov = _extract_generic_usage(data, inferred_prov)
    tcalls = _extract_tool_calls_from_mapping(data)
    for wrapper in ("message", "response", "payload", "result"):
        inner = data.get(wrapper)
        if isinstance(inner, Mapping):
            tcalls = _merge_unique(tcalls, _extract_tool_calls_from_mapping(inner))

    status_code = _status_code(data)
    err_obj = data.get("error") or data.get("error_message")
    err_sig = (
        compute_error_signature(
            status_code=status_code if status_code >= 400 else None,
            error=err_obj,
        )
        if (err_obj or status_code >= 400)
        else None
    ) or None

    if usage.is_empty and not tcalls and not err_sig:
        return _ParsedLine(model=model, provider=prov, session_id=sid, timestamp=ts)

    fp = str(data.get("request_fingerprint") or "")
    if not fp:
        conv: Any = None
        body = _request_body(data)
        for key in ("messages", "input", "contents", "prompt", "content"):
            if key in body:
                conv = body[key]
                break
        if conv is not None or tcalls:
            fp = compute_request_fingerprint(eff_model, conv, tool_calls=tcalls)

    cost = calculate_cost(eff_model, usage, engine=engine) if not usage.is_empty else CostBreakdown()
    latency_raw = data.get("latency_ms", data.get("duration_ms", 0.0))
    try:
        latency_ms = float(latency_raw) if latency_raw is not None else 0.0
    except (TypeError, ValueError, OverflowError):
        latency_ms = 0.0
    if not math.isfinite(latency_ms):
        latency_ms = 0.0

    ev = RequestEvent(
        timestamp=ts,
        session_id=sid,
        source=source,
        provider=prov,
        model=eff_model,
        endpoint=str(data.get("endpoint") or data.get("path") or ""),
        status_code=status_code,
        streaming=bool(data.get("streaming", False)),
        latency_ms=latency_ms,
        usage=usage,
        cost=cost,
        request_fingerprint=fp,
        tool_calls=tcalls,
        error_signature=err_sig,
    )
    return _ParsedLine(
        event=ev,
        is_partial=False,
        model=model,
        provider=prov,
        session_id=sid,
        timestamp=ts,
        tool_calls=tcalls,
        error_signature=err_sig,
    )


# --------------------------------------------------------------------------- #
# 1. Stateless single-line parser
# --------------------------------------------------------------------------- #


def parse_log_line(
    line: str,
    *,
    default_session_id: str = "",
    source: str = "watch",
    engine: PricingEngine | None = None,
) -> RequestEvent | None:
    """Parse one JSONL line from Claude Code, Codex CLI, AGY, or generic LLM logs.

    Returns ``None`` cleanly for blank, malformed, or metadata-only lines
    (never raises on invalid JSON).
    """
    if not isinstance(line, str):
        return None
    s = line.strip()
    if not s or not s.startswith("{"):
        return None
    try:
        data = json.loads(s)
    except (ValueError, RecursionError):
        return None
    if not isinstance(data, Mapping):
        return None
    try:
        return _parse_json_object(data, default_session_id=default_session_id,
                                  source=source, engine=engine).event
    except (ValueError, OverflowError, RecursionError):
        return None


# --------------------------------------------------------------------------- #
# 2. Stateful per-file stream parser
# --------------------------------------------------------------------------- #


class LogStreamParser:
    """Stateful per-file JSONL parser that correlates split-line agent logs.

    Tracks the most recent ``model``, ``provider``, ``session_id``, and any
    pending tool calls / tool errors across lines so split-line logs such as
    Codex (``turn_context`` + ``function_call`` + ``token_count``) or Claude
    Code (``assistant`` + ``user`` ``tool_result`` error) emit rich, unified
    ``RequestEvent``s without resetting ``LoopDetector`` streaks.
    """

    def __init__(
        self,
        *,
        default_session_id: str = "",
        source: str = "watch",
        engine: PricingEngine | None = None,
        default_model: str = "",
        min_tokens: int = FuseConfig.cache_avalanche_min_tokens,
    ) -> None:
        self.default_session_id: str = default_session_id
        self.session_id: str = default_session_id
        self.source: str = source
        self.engine: PricingEngine | None = engine
        self._default_model = default_model
        self._contexts = {}
        self._turns = {}
        self._pending_actions = {}
        self.model: str = default_model
        self.provider: Provider = infer_provider(default_model) if default_model else Provider.UNKNOWN
        self._pending_tool_calls: list[str] = []
        self._pending_error_signature: str | None = None
        self._pending_timestamp: float = 0.0
        self._pending_provider: Provider = Provider.UNKNOWN
        self._codex_totals: dict[str, UsageRecord] = {}
        self._message_id = ""
        self._monitor = PrefixMonitor(engine, min_tokens)

    def reset(self) -> None:
        """Clear pending line correlation buffers (e.g. after file truncation)."""
        self._contexts.clear()
        self._turns.clear()
        self._pending_actions.clear()
        self._pending_tool_calls.clear()
        self._pending_error_signature = None
        self._pending_timestamp = 0.0
        self._pending_provider = Provider.UNKNOWN
        self._codex_totals.clear()
        self._message_id = ""
        self._monitor.history.clear()

    def parse_line(self, line: str, *, monitor_prefix=True) -> RequestEvent | None:
        """Consume one JSONL line and return a correlated ``RequestEvent`` or ``None``."""
        if not isinstance(line, str):
            return None
        s = line.strip()
        if not s or not s.startswith("{"):
            return None
        try:
            data = json.loads(s)
        except (ValueError, RecursionError):
            return None
        if not isinstance(data, Mapping):
            return None

        try:
            event, details, _ = self._parse_turn(data, self._turns, {}, 0, monitor_prefix)
            if details:
                self._turns[details["logical"]] = details["blocks"]
            return event
        except (ValueError, OverflowError, RecursionError) as exc:
            warnings.warn(f"Skipping invalid transcript row: {exc}")
            return None

    def _context(self):
        return dict(model=self.model, provider=self.provider.value,
                    _pending_tool_calls=list(self._pending_tool_calls),
                    _pending_actions=dict(self._pending_actions),
                    _pending_error_signature=self._pending_error_signature,
                    _pending_timestamp=self._pending_timestamp,
                    _pending_provider=self._pending_provider.value,
                    _message_id=self._message_id,
                    _codex_totals={k: u.to_dict() for k, u in self._codex_totals.items()})

    def _load_context(self, sid, context):
        self.session_id = sid
        self.model = context.get("model", self._default_model)
        self.provider = Provider(context.get("provider", infer_provider(self.model)))
        self._pending_tool_calls = list(context.get("_pending_tool_calls", []))
        self._pending_actions = dict(context.get("_pending_actions", {}))
        self._pending_error_signature = context.get("_pending_error_signature")
        self._pending_timestamp = context.get("_pending_timestamp", 0.0)
        self._pending_provider = Provider(context.get("_pending_provider"))
        self._message_id = context.get("_message_id", "")
        self._codex_totals = _context_totals(context)

    def _parse_turn(self, data, turns, aliases, epoch, monitor_prefix=False):
        sid = _extract_session_id(data, self.session_id)
        if sid != self.session_id:
            self._contexts[self.session_id] = self._context()
            self._load_context(sid, self._contexts.pop(sid, {}))

        identity = _turn_id(data, sid)
        if data.get("type") == "message_start":
            self._message_id = identity
        elif data.get("type") == "message_delta" and not identity:
            identity = self._message_id
        elif data.get("type") == "message_stop":
            self._message_id = ""

        calls = {**self._pending_actions, **_tool_ids(data)}
        logical = aliases.get(identity, identity)
        if calls and not logical:
            logical = _call_key(sid, next(iter(calls)))
        old = turns.get(logical, {})
        if logical:
            data, counters, provisional = _provider_snapshot(data, old)
            if old.get("model"):
                data = dict(data, model=old["model"])
        continuation = "tools" in old or "usage" in old
        event = self._parse_row(data, monitor_prefix=monitor_prefix and not continuation)
        if not event or not logical:
            return event, {}, False
        if provisional:
            blocks = dict(old, model=event.model, counters=counters,
                          pending_tools=_merge_unique(old.get("pending_tools", []), event.tool_calls))
            event = None
        else:
            event, blocks = _reduce_turn(event, logical, old, self.engine, counters)
        details = dict(logical=logical, blocks=blocks)
        if identity and logical != identity:
            details["turn_alias"] = identity
        if calls:
            details["tool_links"] = {
                cid: dict(action=action, epoch=epoch, logical=logical)
                for cid, action in calls.items()
            }
        return event, details, continuation

    def _parse_row(self, data, *, monitor_prefix):
        payload = data.get("payload")
        info = payload.get("info") if isinstance(payload, dict) else None
        generation = info.get("counter_generation") if isinstance(info, dict) else None
        counter = json.dumps(generation) if isinstance(generation, (str, int)) else ""
        parsed = _parse_json_object(
            data,
            default_session_id=self.session_id or self.default_session_id,
            source=self.source,
            engine=self.engine,
            fallback_model=self.model,
            prev_codex_total=self._codex_totals.get(counter),
        )

        # Update rolling context state
        if parsed.model:
            self.model = parsed.model
            inferred = infer_provider(parsed.model)
            if inferred is not Provider.UNKNOWN:
                self.provider = inferred
        elif parsed.provider is not Provider.UNKNOWN and self.provider is Provider.UNKNOWN:
            self.provider = parsed.provider
        if parsed.codex_total_usage is not None:
            self._codex_totals[counter] = parsed.codex_total_usage

        # Split-line partial records (e.g. Codex function_call / Claude tool_result error)
        if parsed.is_partial:
            if parsed.tool_calls:
                self._pending_actions.update(_tool_ids(data))
                self._pending_tool_calls = _merge_unique(self._pending_tool_calls, parsed.tool_calls)
            if parsed.error_signature:
                self._pending_error_signature = parsed.error_signature
            if parsed.timestamp:
                self._pending_timestamp = parsed.timestamp
            if parsed.provider is not Provider.UNKNOWN:
                self._pending_provider = parsed.provider
            return None

        ev = parsed.event
        if ev is None:
            return None

        # Enrich the emitted event with tracked context and pending split-line data
        if not ev.session_id and self.session_id:
            ev.session_id = self.session_id
        if not ev.model and self.model:
            ev.model = self.model
            if not ev.usage.is_empty:
                ev.cost = calculate_cost(ev.model, ev.usage, engine=self.engine)
        if ev.provider is Provider.UNKNOWN:
            ev.provider = infer_provider(ev.model, ev.endpoint)
            if ev.provider is Provider.UNKNOWN and self.provider is not Provider.UNKNOWN:
                ev.provider = self.provider

        if self._pending_tool_calls:
            ev.tool_calls = _merge_unique(self._pending_tool_calls, ev.tool_calls)
            self._pending_tool_calls.clear()
            self._pending_actions.clear()

        if self._pending_error_signature and not ev.error_signature:
            ev.error_signature = self._pending_error_signature
            self._pending_error_signature = None
        elif ev.error_signature:
            self._pending_error_signature = None

        if not ev.request_fingerprint and ev.tool_calls:
            ev.request_fingerprint = compute_request_fingerprint(
                ev.model, None, tool_calls=ev.tool_calls
            )

        self._pending_timestamp = 0.0
        self._pending_provider = Provider.UNKNOWN
        if not _is_fusetap_event_dict(data):
            agent = data.get("agent_key") or data.get("agent_id") or data.get("agentId") or ""
            ev.agent_key = f"{ev.provider.value}:{short_hash(str(agent))}:"
            body = _request_body(data)
            if monitor_prefix and self._monitor.eligible(ev):
                if _has_prefix(body):
                    self._monitor.observe(ev, body)
                else:
                    self._monitor.forget(ev)
        return ev

    def flush(self) -> RequestEvent | None:
        """Emit any buffered split-line tool calls or errors if no usage line followed."""
        if not self._pending_tool_calls and not self._pending_error_signature:
            return None
        tcalls = list(self._pending_tool_calls)
        self._pending_actions.clear()
        err_sig = self._pending_error_signature
        ts = self._pending_timestamp
        prov = (
            infer_provider(self.model)
            if self.model
            else (self._pending_provider if self._pending_provider is not Provider.UNKNOWN else self.provider)
        )
        fp = compute_request_fingerprint(self.model, None, tool_calls=tcalls) if tcalls else ""
        self._pending_tool_calls.clear()
        self._pending_error_signature = None
        self._pending_timestamp = 0.0
        self._pending_provider = Provider.UNKNOWN
        return RequestEvent(
            timestamp=ts,
            session_id=self.session_id or self.default_session_id,
            source=self.source,
            provider=prov,
            model=self.model,
            endpoint="watch:pending",
            status_code=200,
            request_fingerprint=fp,
            tool_calls=tcalls,
            error_signature=err_sig,
        )


# --------------------------------------------------------------------------- #
# Live status formatting
# --------------------------------------------------------------------------- #


def _format_status_line(
    event: RequestEvent, decision: BreakerDecision, breaker: CircuitBreaker
) -> str:
    ts = event.timestamp or time.time()
    try:
        clock = datetime.fromtimestamp(ts).strftime("%H:%M:%S")
    except (OSError, OverflowError, ValueError):
        clock = datetime.fromtimestamp(time.time()).strftime("%H:%M:%S")
    model = event.model or "unknown"
    delta = event.cost.total_cost
    total = decision.state.total_cost_usd
    cache_pct = f"{event.usage.cache_hit_ratio:.0%}" if event.usage.total_prompt_tokens > 0 else "-"

    tags: list[str] = []
    if event.prefix_diff:
        tags.append("CAUSE: " + event.prefix_diff["cause"])
    for alert in decision.alerts:
        if alert.kind == ALERT_CACHE_AVALANCHE:
            tags.append("CACHE_AVALANCHE")
        elif alert.kind == ALERT_LOOP_DETECTED:
            tags.append("LOOP")
        elif alert.kind == ALERT_BUDGET_WARNING:
            tags.append("BUDGET_WARN")
        elif alert.kind == ALERT_FUSE_TRIPPED:
            reason = alert.details.get("reason") or (
                decision.reason.value if decision.reason else "tripped"
            )
            tags.append(f"TRIPPED:{reason}")

    if not tags and decision.tripped:
        reason = decision.reason.value if decision.reason else "tripped"
        tags.append(f"TRIPPED:{reason}")

    status_txt = " ".join(f"[{t}]" for t in tags) if tags else "OK"
    return (
        f"[FuseTap {clock}] {model} | +${delta:.4f} (total ${total:.4f}) "
        f"| cache {cache_pct} | {status_txt}\n"
    )


def _emit_status(
    stream: TextIO | None, event: RequestEvent, decision: BreakerDecision, breaker: CircuitBreaker
) -> None:
    if stream is None:
        return
    try:
        stream.write(_format_status_line(event, decision, breaker))
        stream.flush()
    except OSError:
        pass


def _peek_file_session_id(path: Path) -> str:
    """Peek at the first few lines of a JSONL file to discover an embedded session ID."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for _ in range(20):
                line = fh.readline()
                if not line:
                    break
                s = line.strip()
                if not s.startswith("{"):
                    continue
                try:
                    data = json.loads(s)
                except ValueError:
                    continue
                if isinstance(data, Mapping):
                    sid = _extract_session_id(data, "")
                    if sid:
                        return sid
    except OSError:
        pass
    return ""


# --------------------------------------------------------------------------- #
# 3. One-shot JSONL file scanner
# --------------------------------------------------------------------------- #


def scan_jsonl_file(
    path: Path | str,
    *,
    breaker: CircuitBreaker | None = None,
    config: FuseConfig | None = None,
    session_id: str | None = None,
    base_dir: Path | None = None,
    persist: bool = True,
    status_stream: TextIO | None = None,
) -> tuple[SessionSummary, list[RequestEvent]]:
    """Scan one JSONL log file through ``CircuitBreaker`` and return ``(summary, events)``."""
    file_path = Path(path).expanduser()
    if breaker is None:
        sid = session_id or _peek_file_session_id(file_path) or file_path.stem
        breaker = CircuitBreaker(sid, config=config, base_dir=base_dir)

    pairs = _ingest(file_path, breaker, "watch", persist=persist)
    events = [ev for ev, _ in pairs]
    for ev, decision in pairs:
        _emit_status(status_stream, ev, decision, breaker)
    summary = (summarize_session(breaker.session_id, breaker.base_dir) if persist else
               summarize_events(breaker.session_id, events, fuse_state=breaker.state))
    return summary, events


# --------------------------------------------------------------------------- #
# 4. Multi-path scanner & real-time tailer
# --------------------------------------------------------------------------- #


def _has_glob(pattern: str) -> bool:
    return any(ch in pattern for ch in _GLOB_CHARS)


def _discover_jsonl_files(raw_paths: Iterable[Path | str]) -> list[Path]:
    """Resolve explicit files, directories (recursive ``*.jsonl``), and glob patterns."""
    found: dict[Path, None] = {}
    for raw in raw_paths:
        text = os.path.expanduser(str(raw))
        if _has_glob(text):
            for match in sorted(globlib.glob(text, recursive=True)):
                p = Path(match)
                if p.is_file():
                    found[p.resolve()] = None
            continue
        p = Path(text)
        if p.is_dir():
            for child in sorted(p.rglob("*.jsonl")):
                if child.is_file():
                    found[child.resolve()] = None
        elif p.is_file():
            found[p.resolve()] = None
    return list(found.keys())


def _restore_prefix(log, entry, event, monitor):
    # Older cursors stored just an integer offset.
    offset = entry["offset"] if isinstance(entry, dict) else entry
    end = log.tell()
    try:
        log.seek(offset)
        row = json.loads(log.readline())
    except ValueError:
        return
    finally:
        log.seek(end)
    if isinstance(row, dict) and _extract_session_id(row, event.session_id) == event.session_id:
        parsed = _parse_json_object(row, default_session_id=event.session_id,
                                    fallback_model=event.model, engine=monitor.engine)
        previous = parsed.event
        if previous:
            if isinstance(entry, dict):
                previous.usage.cache_read_tokens = entry["reads"]
                previous.provider = Provider(entry["provider"])
            elif parsed.codex_total_only:
                # A cumulative row alone cannot recover the previous turn's delta.
                return
            previous.agent_key = event.agent_key
            monitor.observe(previous, _request_body(row))


def _warm_sibling(cursors, source, offsets, event, model):
    # A subagent can use a separate transcript. The current file's old cursor
    # may predate truncation, so only consult its in-memory offsets.
    def matches(entries):
        return any(isinstance(entry, dict) and entry["reads"] > 0
                   and entry["sid"] == event.session_id and entry["provider"] == event.provider.value
                   and entry["model"] == model and entry["agent_key"] != event.agent_key
                   for entry in entries.values())

    return matches(offsets) or any(matches(cursor.get("prefix_offsets", {}))
                                   for key, cursor in cursors.items()
                                   if key != source and isinstance(cursor, dict))


def _turn_id(row, sid):
    """Match provider identities, never prompt content or a polling HTTP request."""
    response = row.get("response")
    response = response if isinstance(response, dict) else row
    rid = response.get("id")
    request = row.get("requestId") or row.get("request_id")
    msg = row.get("message")
    mid = msg.get("id") if isinstance(msg, dict) else None
    kind = row.get("type")
    if rid and (response.get("object") == "response" or str(rid).startswith("resp_")
                or str(kind).startswith("response.")):
        identity = [sid, "openai.response", rid]
    elif kind == "assistant" and mid:
        # Keep existing Claude checkpoint keys compatible with older journals.
        identity = [sid, mid, request]
    elif kind in ("message_start", "message_delta", "message_stop"):
        request = request or mid or row.get("message_id")
        if not request:
            return ""
        identity = [sid, "anthropic.message", request]
    elif "usageMetadata" in response or "usage_metadata" in response:
        request = response.get("responseId") or response.get("response_id") or request
        if not request:
            return ""
        identity = [sid, "google.response", request]
    elif request and kind not in ("event_msg", "response_item"):
        identity = [sid, "request", request]
    else:
        return ""
    return hashlib.sha256(json.dumps(identity).encode()).hexdigest()


def _tool_ids(row):
    """Return explicit action IDs and normalized signatures, without raw arguments."""
    msg = row.get("message") or row.get("response") or row.get("payload") or row
    if not isinstance(msg, dict):
        return {}
    calls = {}
    if msg.get("type") in ("function_call", "custom_tool_call") and msg.get("call_id"):
        calls[str(msg["call_id"])] = normalize_tool_calls(msg)
    for field in ("content", "output", "tool_calls"):
        items = msg.get(field)
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict) or item.get("type") not in (
                    "tool_use", "function", "function_call", "custom_tool_call"):
                continue
            cid = item.get("call_id") or item.get("id")
            if cid:
                calls[str(cid)] = normalize_tool_calls(item)
    return calls


def _pending_turns(log, sid, state, source_session):
    """Find hooks that arrived before their transcript.

    Claude can put the usage on a text block *before* the tool ID. Inspect
    only the unread suffix and only when a callback is awaiting correlation.
    """
    pending = {cid: link["logical"] for cid, link in state.get("tool_links", {}).items()
               if link.get("pending")}
    matches = {}
    if not pending:
        return matches
    start = log.tell()
    try:
        for line in log:
            if not line.endswith(b"\n"):
                break
            try:
                row = json.loads(line)
            except (ValueError, RecursionError):
                continue
            if not isinstance(row, dict):
                continue
            sid = _extract_session_id(row, sid)
            if sid != source_session:
                continue
            for cid in _tool_ids(row):
                if cid in pending and (key := _turn_id(row, sid)):
                    matches[key] = pending.pop(cid)
            if not pending:
                break
    finally:
        log.seek(start)
    return matches


def _cost_diff(current, previous):
    delta = current.to_dict()
    for field in ("input_cost", "output_cost", "cache_read_cost", "cache_write_cost", "cache_savings"):
        delta[field] -= getattr(previous, field)
    delta["total_cost"] = (round(current.total_cost * NANO) - round(previous.total_cost * NANO)) / NANO
    return CostBreakdown(**delta)


def _provider_snapshot(row, old):
    """Normalize inclusive prompt counters before extracting usage.

    A frame containing just the cache split cannot be parsed in isolation.
    Keep only whitelisted counters while an explicit stream is in progress.
    """
    nested = isinstance(row.get("response"), dict)
    response = row["response"] if nested else row
    if "usageMetadata" in response or "usage_metadata" in response:
        provider, field = Provider.GOOGLE, "usageMetadata"
        candidates = response.get("candidates")
        pending = bool(isinstance(candidates, list) and candidates and not any(
            c.get("finishReason") or c.get("finish_reason") for c in candidates if isinstance(c, dict)))
    elif (response.get("object") == "response" or str(response.get("id")).startswith("resp_")
          or str(row.get("type")).startswith("response.")):
        provider, field = Provider.OPENAI, "usage"
        pending = response.get("status") in ("queued", "in_progress")
    else:
        return row, {}, False
    snapshots = _UsageSnapshots(provider)
    snapshots.counters = old.get("counters", {})
    if not snapshots.add(response):
        return row, snapshots.counters, pending
    response = dict(response, **{field: snapshots.counters})
    row = dict(row, response=response) if nested else response
    return dict(row, provider=provider.value), snapshots.counters, pending


def _reduce_turn(event, logical, old, engine, counters):
    """Fold one logical request into its cumulative snapshot and its billed delta."""
    event.logical_id = logical
    previous = old.get("tools", [])
    prior = event.usage if old.get("charged") else UsageRecord.from_dict(old.get("usage"))
    cumulative = event.usage if counters and not event.usage.is_empty else prior.merge_max(event.usage)
    blocks = dict(usage=cumulative.to_dict())
    if counters:
        blocks["counters"] = counters
    if "baseline" in old:
        # --from-end saw these counters but never paid for them. A later
        # cache split may only adjust the portion billed since that boundary.
        blocks["baseline"] = old["baseline"]
        skipped = UsageRecord.from_dict(old["baseline"])
        prior = _counter_advance(prior, skipped)
        cumulative = _counter_advance(cumulative, skipped)
    event.model = old.get("model") or event.model
    paid = (CostBreakdown.from_dict(old["cost"]) if "cost" in old
            else calculate_cost(event.model, prior, engine=engine))
    cost = paid if cumulative == prior else calculate_cost(event.model, cumulative, engine=engine)
    event.usage = _usage_diff(cumulative, prior)
    event.cost = _cost_diff(cost, paid)
    tools = _merge_unique(old.get("pending_tools", []), event.tool_calls)
    event.tool_calls = [t for t in tools if t not in previous]
    blocks.update(tools=previous + event.tool_calls, cost=cost.to_dict(), model=event.model)
    if not (event.tool_calls or any(event.usage.to_dict().values()) or event.cost.total_cost
            or event.error_signature):
        event = None
    return event, blocks


def _cursor_matches(log, cursor, size):
    """A file can be truncated and regrow past the old offset between polls."""
    end = cursor.get("offset", 0)
    if end > size:
        return False
    if "anchor" in cursor:
        head, tail = _cursor_edges(log, end)
        return hashlib.sha256(head + tail).hexdigest() == cursor["anchor"]
    return True


def _cursor_edges(log, end):
    """Sample the beginning and the committed boundary, leaving the file at end."""
    length = min(end, _ANCHOR_BYTES)
    log.seek(0)
    head = log.read(length)
    log.seek(end - length)
    return head, log.read(length)


def _context_totals(context):
    if context.get("_prev_codex_total"):  # Pre-generation cursor.
        return {"": UsageRecord.from_dict(context["_prev_codex_total"])}
    return {k: UsageRecord.from_dict(u) for k, u in context.get("_codex_totals", {}).items()}


def _codex_baselines(cursors):
    """A continuing session can move to a different inode (or back again)."""
    totals = {}
    for cursor in cursors.values():
        if not isinstance(cursor, dict):
            continue
        for sid, context in cursor.get("contexts", {}).items():
            for key, usage in _context_totals(context).items():
                session = totals.setdefault(sid, {})
                if key not in session or usage.total_tokens > session[key].total_tokens:
                    session[key] = usage
    return totals


def _ingest(path, breaker, source, baseline=False, filter_session=False, *, persist=True):
    """Commit complete lines with their parser context and logical usage."""
    pairs = []
    path = Path(path).expanduser()
    if not path.is_file() or path.resolve().is_relative_to(get_sessions_dir(breaker.base_dir).resolve()):
        return pairs
    with breaker.transaction(persist) as state, path.open("rb") as log:
        if not persist:
            state = {"cursors": {}, "logical": {}}
        stat = os.fstat(log.fileno())
        key = f"log:{stat.st_dev}:{stat.st_ino}"
        cursor = state["cursors"].get(key, {})
        totals = _codex_baselines(state["cursors"])
        if not _cursor_matches(log, cursor, stat.st_size):
            cursor = dict(offset=0, contexts={
                sid: {"_codex_totals": {k: u.to_dict() for k, u in session.items()}}
                for sid, session in totals.items()
            })
            breaker.commit("cursor", source=key, cursor=cursor)
        head, tail = _cursor_edges(log, cursor.get("offset", 0))
        contexts = cursor.get("contexts", {})
        offsets = cursor.get("prefix_offsets", {})
        monitor = PrefixMonitor(breaker.engine, breaker.config.cache_avalanche_min_tokens)
        pending = set(offsets)
        source_session = filter_session if isinstance(filter_session, str) else breaker.session_id
        sid = cursor.get("sid", source_session)
        aliases = _pending_turns(log, sid, state, source_session)
        aliases.update(state.get("turn_aliases", {}))
        parser = LogStreamParser(default_session_id=sid, source=source, engine=breaker.engine)
        for line in log:
            if persist and not line.endswith(b"\n"):
                break
            end = log.tell()
            if len(head) < _ANCHOR_BYTES:
                head += line[:_ANCHOR_BYTES - len(head)]
            tail = (tail + line[-_ANCHOR_BYTES:])[-_ANCHOR_BYTES:]
            try:
                row = json.loads(line)
            except (ValueError, RecursionError):
                continue
            if not isinstance(row, dict) or _is_fusetap_event_dict(row) or "schema_version" in row and "checksum" in row:
                continue
            sid = _extract_session_id(row, sid)
            if filter_session and sid != source_session:
                continue
            details = dict(source=key, cursor=dict(offset=end, sid=sid, contexts=contexts,
                           anchor=hashlib.sha256(head + tail).hexdigest(), prefix_offsets=offsets))
            context = contexts.get(sid, {})
            parser._load_context(sid, context)
            if sid in totals:
                parser._codex_totals = totals[sid].copy()
            try:
                ev, update, continuation = parser._parse_turn(
                    row, state.get("logical", {}), aliases, breaker.state.reset_count)
                details.update(update)
                if ev and not 0 <= abs(ev.cost.total_cost * NANO) < 2**63:
                    raise ValueError("cost outside ledger range")
            except (ValueError, OverflowError, RecursionError) as exc:
                # Only parsing/pricing failures are recoverable. Journal and
                # breaker errors must still roll back the entire transaction.
                warnings.warn(f"Skipping invalid transcript row ending at {end}: {exc}")
                if persist:
                    breaker.commit("cursor", source=key, cursor=details["cursor"])
                continue
            contexts[sid] = parser._context()
            if parser._codex_totals:
                totals[sid] = parser._codex_totals
            body = _request_body(row)
            if ev and not continuation and monitor.eligible(ev):
                model = normalize_model_name(ev.model)
                bucket = short_hash(json.dumps([sid, ev.agent_key, model]))
                prior = offsets.pop(bucket, None)
                needs_restore = bucket in pending
                pending.discard(bucket)
                if _has_prefix(body):
                    if needs_restore:
                        _restore_prefix(log, prior, ev, monitor)
                    reads = ev.usage.cache_read_tokens
                    sibling = prior is None and not reads and _warm_sibling(
                        state["cursors"], key, offsets, ev, model)
                    monitor.observe(ev, body, warm_sibling=sibling)
                    offsets[bucket] = dict(offset=end - len(line), reads=reads, sid=sid,
                                           provider=ev.provider.value, model=model, agent_key=ev.agent_key)
                    if len(offsets) > MAX_BASELINES:
                        oldest = next(iter(offsets))
                        del offsets[oldest]
                        pending.discard(oldest)
                else:
                    monitor.forget(ev)
            if ev and not baseline:
                decision = breaker.record_event(ev, persist=persist, continuation=continuation, **details)
                pairs.append((ev, decision))
            elif persist:
                if baseline and "usage" in details.get("blocks", {}):
                    blocks = details["blocks"]
                    blocks["baseline"] = blocks["usage"]
                    blocks["cost"] = CostBreakdown().to_dict()
                breaker.commit("cursor", **details)
            if not persist and update:
                state["logical"][update["logical"]] = update["blocks"]
        if not persist and not pairs:
            for sid, context in contexts.items():
                parser._load_context(sid, context)
                if ev := parser.flush():
                    pairs.append((ev, breaker.record_event(ev, persist=False)))
    return pairs


def _discover_sessions(path, session_id, previous, stat):
    if session_id:
        return dict(ids={session_id}, offset=stat.st_size, modified=stat.st_mtime_ns)
    ids = set(previous.get("ids", ()))
    with path.open("rb") as log:
        # Even a larger file may have replaced the prefix we already scanned.
        offset = previous.get("offset", 0) if _cursor_matches(log, previous, stat.st_size) else 0
        log.seek(offset)
        for line in log:
            if not line.endswith(b"\n"):
                break
            offset = log.tell()
            try:
                row = json.loads(line)
            except (ValueError, RecursionError):
                continue
            if isinstance(row, dict) and (sid := _extract_session_id(row)):
                ids.add(sid)
        head, tail = _cursor_edges(log, offset)
    return dict(ids=ids or {path.stem}, offset=offset, modified=stat.st_mtime_ns,
                anchor=hashlib.sha256(head + tail).hexdigest())


def watch_paths(
    paths: list[Path | str] | Path | str,
    *,
    config: FuseConfig | None = None,
    session_id: str | None = None,
    base_dir: Path | None = None,
    follow: bool = False,
    poll_interval: float = 0.25,
    from_end: bool = False,
    stop_event: threading.Event | None = None,
    status_stream: TextIO | None = None,
    on_event: Callable[[RequestEvent, BreakerDecision], Any] | None = None,
) -> SessionSummary:
    """Scan and optionally tail one or more JSONL files, directories, or globs.

    When ``follow=True``, polls for appended lines, file truncation/rotation,
    and newly created ``.jsonl`` files until ``stop_event`` is set or
    ``KeyboardInterrupt`` is raised. Returns the final ``SessionSummary``.
    """
    path_list: list[Path | str] = [paths] if isinstance(paths, (str, Path)) else list(paths)
    breakers = {}
    discovered = {}
    first = True
    stop = stop_event or threading.Event()
    try:
        while True:
            for path in _discover_jsonl_files(path_list):
                if path.is_relative_to(get_sessions_dir(base_dir).resolve()):
                    continue
                try:
                    stat = path.stat()
                    generation = (stat.st_dev, stat.st_ino)
                    previous = discovered.get(generation, {})
                    if previous.get("offset") == stat.st_size and stat.st_mtime_ns == previous["modified"]:
                        continue
                    current = _discover_sessions(path, session_id, previous, stat)
                except FileNotFoundError:
                    if not follow:
                        raise
                    continue
                for sid in sorted(current["ids"]):
                    if sid not in breakers:
                        breakers[sid] = CircuitBreaker(sid, config, base_dir)
                    br = breakers[sid]
                    try:
                        pairs = _ingest(path, br, "watch", first and from_end, not session_id)
                    except FileNotFoundError as exc:
                        if not follow or exc.filename and Path(exc.filename) != path:
                            raise
                        break
                    for event, decision in pairs:
                        _emit_status(status_stream, event, decision, br)
                        if on_event:
                            on_event(event, decision)
                else:
                    # A failed open/read must not mark this generation consumed.
                    discovered[generation] = current
            first = False
            if not follow or stop.wait(poll_interval):
                break
    except KeyboardInterrupt:
        pass
    if len(breakers) == 1:
        return summarize_session(next(iter(breakers)), base_dir)
    return summarize_events(session_id or "watch", [e for sid in breakers for e in load_events(sid, base_dir)])


def _extract_hook_tool_calls(payload: Mapping[str, Any]) -> list[str]:
    tool_name = payload.get("tool_name") or payload.get("toolName") or payload.get("name")
    tool_input: Any = None
    has_input = False
    for key in ("tool_input", "toolInput", "args", "arguments", "input", "parameters"):
        if key in payload:
            tool_input = payload[key]
            has_input = True
            break

    if not tool_name and "command" in payload:
        tool_name = "shell"
        if not has_input:
            tool_input = {"command": payload["command"]}
            has_input = True
    elif tool_name and not has_input and "command" in payload:
        tool_input = {"command": payload["command"]}

    if tool_name:
        return normalize_tool_calls({"name": str(tool_name), "input": tool_input})
    if payload.get("tool_calls"):
        return normalize_tool_calls(payload["tool_calls"])
    return []


def _extract_hook_error_signature(payload: Mapping[str, Any], is_post_failure: bool) -> str | None:
    err_obj: Any = payload.get("error") or payload.get("error_message")
    if not err_obj:
        resp = payload.get("tool_response") or payload.get("toolResponse") or payload.get("output")
        if isinstance(resp, Mapping):
            if is_post_failure or resp.get("is_error") is True or resp.get("isError") is True or resp.get("error"):
                err_obj = (resp.get("error") or resp.get("stderr") or resp.get("content")
                           or resp.get("output") or resp)
            else:
                exit_code = resp.get("exit_code", resp.get("exitCode"))
                if isinstance(exit_code, int) and exit_code != 0:
                    err_obj = resp.get("stderr") or resp.get("output") or f"exit_code:{exit_code}"
        elif is_post_failure and resp:
            err_obj = resp
    if not err_obj and is_post_failure:
        err_obj = payload.get("stderr") or payload.get("content") or payload.get("tool_name") or "tool_failure"
    if not err_obj:
        return None
    return compute_error_signature(error=err_obj)


def _hook_result(data, error):
    if error:
        return "result:" + error
    response = data.get("tool_response", data.get("toolResponse", data.get("output", "")))
    normalized = (normalize_tool_data(response) if isinstance(response, Mapping)
                  else normalize_tool_text(str(response)))
    return "ok:" + short_hash(normalized)


def _format_hook_system_message(alerts: list[AlertEvent], breaker: CircuitBreaker) -> str:
    if alerts:
        msgs = [a.message for a in alerts if a.message]
        if msgs:
            return "[FuseTap] " + " | ".join(msgs)
    if breaker.state.tripped and breaker.state.message:
        return f"[FuseTap] (warn-only) {breaker.state.message}"
    return ""


def _build_hook_response(
    *,
    allowed: bool,
    event_name: str,
    breaker: CircuitBreaker,
    decision: BreakerDecision,
    alerts: list[AlertEvent],
) -> dict[str, Any]:
    reason_enum = decision.reason or breaker.state.reason
    reason_val = reason_enum.value if isinstance(reason_enum, FuseReason) else reason_enum
    fusetap_meta = {
        "session_id": breaker.session_id,
        "tripped": breaker.state.tripped,
        "capability": breaker.state.capability,
        "reason": reason_val,
        "total_cost_usd": round(breaker.state.total_cost_usd, 6),
        "blocked_count": breaker.state.blocked_count,
        "alerts": [a.to_dict() for a in alerts],
    }

    if not allowed:
        msg = decision.message or breaker.state.message or "Circuit breaker tripped."
        reason_text = msg if msg.startswith("[FuseTap]") else f"[FuseTap] {msg}"
        return {
            "decision": "block",
            "reason": reason_text,
            "continue": False,
            "stopReason": reason_text,
            "hookSpecificOutput": {
                "hookEventName": event_name,
                "permissionDecision": "deny",
                "permissionDecisionReason": reason_text,
            },
            "fusetap": fusetap_meta,
        }

    resp: dict[str, Any] = {
        "decision": "allow",
        "continue": True,
        "fusetap": fusetap_meta,
    }
    sys_msg = _format_hook_system_message(alerts, breaker)
    if sys_msg:
        resp["systemMessage"] = sys_msg
    return resp


def handle_hook_payload(
    payload: Mapping[str, Any] | None,
    *,
    config: FuseConfig | None = None,
    session_id: str | None = None,
    base_dir: Path | None = None,
    now: float | None = None,
) -> dict[str, Any]:
    """Process one Claude Code or Codex hook JSON payload through ``CircuitBreaker``.

    Hydrates session state from the local ledger, incrementally ingests any new
    lines from ``transcript_path``, checks/records tool calls, errors, and
    usage, and returns a Claude Code + Codex compatible allow/block JSON dict.
    """
    data: Mapping[str, Any] = payload if isinstance(payload, Mapping) else {}
    sid = session_id or _extract_session_id(data, "hook")
    breaker = CircuitBreaker(sid, config=config, base_dir=base_dir)
    with breaker.transaction():
        return _handle_locked(data, breaker, now)


def _hook_name(data):
    return str(
        data.get("hook_event_name") or data.get("hookEventName") or data.get("event") or data.get("hook_event") or "PreToolUse"
    )


def _call_key(sid, call_id):
    return hashlib.sha256(json.dumps([sid, "tool", call_id]).encode()).hexdigest()


def _hook_details(breaker, event, link, action):
    """Checkpoint the normalized action and any usage for later transcript matching."""
    cid = event.tool_call_id
    if not cid:
        return {}
    logical = link.get("logical") or _call_key(breaker.session_id, cid)
    old = breaker._tx.get("logical", {}).get(logical, {})
    event.logical_id = logical
    blocks = dict(old, tools=_merge_unique(old.get("tools", []), action))
    if not event.usage.is_empty:
        event.cost = breaker.engine.calculate(event.model, event.usage)
        blocks.update(usage=event.usage.to_dict(), cost=event.cost.to_dict(), model=event.model)
    entry = dict(epoch=breaker.state.reset_count, action=action, logical=logical,
                 pending=link.get("pending", not link))
    return dict(logical=logical, blocks=blocks, tool_links={cid: entry})


def _handle_locked(data, breaker, now):
    raw_event_name = _hook_name(data)
    event_key = raw_event_name.strip().lower()
    is_pre = event_key in _PRE_HOOK_EVENTS
    is_post_failure = event_key in _POST_FAILURE_HOOK_EVENTS
    is_post = event_key in _POST_HOOK_EVENTS
    is_stop = event_key in _STOP_HOOK_EVENTS

    ts = now if now is not None else (_extract_timestamp(data) or time.time())
    call_id = str(data.get("tool_use_id") or data.get("call_id") or "")
    all_alerts: list[AlertEvent] = []

    # 1. Incremental transcript ingestion (if provided)
    last_event = None
    transcript_path = data.get("transcript_path") or data.get("transcriptPath")
    if isinstance(transcript_path, str) and transcript_path.strip():
        # --session can rename the destination ledger. The payload still
        # identifies which session's records belong to this callback.
        source_session = _extract_session_id(data, breaker.session_id)
        for last_event, decision in _ingest(transcript_path.strip(), breaker, "hook", filter_session=source_session):
            all_alerts.extend(decision.alerts)

    if call_id and (is_pre or is_post or is_post_failure):
        kind = "tool_started" if is_pre else "tool_finished"
        if f"{breaker.state.reset_count}:{kind}:{call_id}" in breaker._tx["seen"]:
            decision = breaker.check_before_request(now=ts)
            return _build_hook_response(allowed=decision.allowed, event_name=raw_event_name,
                                        breaker=breaker, decision=decision, alerts=all_alerts)

    # 2. Extract hook event fields
    model = _extract_model(data)
    provider = infer_provider(model)
    tool_calls = _extract_hook_tool_calls(data)
    error_signature = _extract_hook_error_signature(data, is_post_failure=is_post_failure)
    usage, provider = _extract_generic_usage(data, provider)
    link = breaker._tx.get("tool_links", {}).get(call_id, {})
    matched = link.get("epoch") == breaker.state.reset_count
    turn = breaker._tx.get("logical", {}).get(link.get("logical"), {})
    # Older hosts omit IDs. In that case only the tool just ingested in
    # this callback is evidence, never an identical action from history.
    if not call_id and last_event and tool_calls and last_event.tool_calls == tool_calls:
        matched = True
        turn = breaker._tx.get("logical", {}).get(last_event.logical_id, {})
    if any(turn.get("usage", {}).values()):
        usage = UsageRecord()

    fingerprint = str(data.get("request_fingerprint") or "")
    if not fingerprint and tool_calls:
        fingerprint = compute_request_fingerprint(model, None, tool_calls=tool_calls)

    # 3. Evaluate & persist according to hook phase
    if is_pre:
        # Avoid double-counting if transcript ingestion already recorded this exact tool call
        already_recorded = matched and usage.is_empty and not error_signature
        if matched:
            decision = breaker.check_before_request(now=ts, persist=True)
        else:
            decision = breaker.check_before_request(
                fingerprint=fingerprint,
                tool_calls=tool_calls,
                error_signature=error_signature,
                estimated_cost=0.0,
                now=ts,
                persist=True,
            )
        all_alerts.extend(decision.alerts)

        if not decision.allowed:
            breaker.record_blocked(
                provider=provider,
                model=model,
                endpoint=f"hook:{raw_event_name}",
                decision=decision,
                request_fingerprint=fingerprint,
                tool_calls=tool_calls,
                error_signature=error_signature,
                now=ts,
                persist=True,
                source="hook",
            )
            return _build_hook_response(
                allowed=False,
                event_name=raw_event_name,
                breaker=breaker,
                decision=decision,
                alerts=all_alerts,
            )

        # Allowed: record the attempt so subsequent subprocess invocations remember it
        if not already_recorded and (tool_calls or error_signature or not usage.is_empty or fingerprint):
            ev = RequestEvent(
                timestamp=ts,
                session_id=breaker.session_id,
                tool_call_id=call_id,
                tool_phase="start",
                source="hook",
                provider=provider,
                model=model,
                endpoint=f"hook:{raw_event_name}",
                status_code=200,
                usage=usage,
                request_fingerprint="" if matched else fingerprint,
                tool_calls=[] if matched else tool_calls,
                error_signature=error_signature,
            )
            details = _hook_details(breaker, ev, link, tool_calls)
            rec_decision = breaker.record_event(ev, now=ts, persist=True, **details)
            all_alerts.extend(rec_decision.alerts)
            if not rec_decision.allowed:
                breaker.record_blocked(
                    provider=provider,
                    model=model,
                    endpoint=f"hook:{raw_event_name}",
                    decision=rec_decision,
                    request_fingerprint=fingerprint,
                    tool_calls=tool_calls,
                    error_signature=error_signature,
                    now=ts,
                    persist=True,
                    source="hook",
                )
                return _build_hook_response(
                    allowed=False,
                    event_name=raw_event_name,
                    breaker=breaker,
                    decision=rec_decision,
                    alerts=all_alerts,
                )
            decision = rec_decision

        return _build_hook_response(
            allowed=True,
            event_name=raw_event_name,
            breaker=breaker,
            decision=decision,
            alerts=all_alerts,
        )

    # PostToolUse / PostToolUseFailure / Stop / other hook events
    if is_post or is_post_failure or error_signature or not usage.is_empty:
        # Only the outcome advances on completion. Pair it with the original
        # action even when callbacks are interleaved or omit the tool input.
        ev = RequestEvent(
            timestamp=ts,
            session_id=breaker.session_id,
            tool_call_id=call_id,
            tool_phase="finish" if is_post or is_post_failure else "",
            source="hook",
            provider=provider,
            model=model,
            endpoint=f"hook:{raw_event_name}",
            status_code=200,
            usage=usage,
            error_signature=error_signature,
        )
        action = link.get("action", tool_calls) if matched else tool_calls
        result = _hook_result(data, error_signature) if is_post or is_post_failure else ""
        details = _hook_details(breaker, ev, link, action) if not usage.is_empty else {}
        decision = breaker.record_event(ev, now=ts, result=result, completed_action=action, **details)
        all_alerts.extend(decision.alerts)
    elif is_post or is_stop:
        decision = breaker.check_before_request(now=ts, persist=True)
        all_alerts.extend(decision.alerts)
    else:
        # Unknown hook event: still enforce existing trip/spend state and record if meaningful
        decision = breaker.check_before_request(
            fingerprint=fingerprint,
            tool_calls=tool_calls,
            error_signature=error_signature,
            now=ts,
            persist=True,
        )
        all_alerts.extend(decision.alerts)
        if decision.allowed and (tool_calls or error_signature or not usage.is_empty):
            ev = RequestEvent(
                timestamp=ts,
                session_id=breaker.session_id,
                tool_call_id=call_id,
                source="hook",
                provider=provider,
                model=model,
                endpoint=f"hook:{raw_event_name}",
                status_code=200,
                usage=usage,
                request_fingerprint=fingerprint,
                tool_calls=tool_calls,
                error_signature=error_signature,
            )
            decision = breaker.record_event(ev, now=ts, persist=True)
            all_alerts.extend(decision.alerts)

    return _build_hook_response(
        allowed=decision.allowed,
        event_name=raw_event_name,
        breaker=breaker,
        decision=decision,
        alerts=all_alerts,
    )


# --------------------------------------------------------------------------- #
# 6. Hook stdin/stdout runner
# --------------------------------------------------------------------------- #


def run_hook_stdin(
    *,
    config: FuseConfig | None = None,
    session_id: str | None = None,
    base_dir: Path | None = None,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
) -> int:
    """Read a hook JSON payload from ``stdin``, process it, and write JSON to ``stdout``.

    Always returns exit code ``0`` (per Claude Code hook protocol, block/allow
    control is communicated via the JSON payload on stdout).
    """
    in_stream = sys.stdin if stdin is None else stdin
    out_stream = sys.stdout if stdout is None else stdout

    # Preserve the empty-callback decision for malformed input. Read bytes
    # where possible so the limit and UTF-8 validation apply before decoding.
    payload: dict[str, Any] = {}
    try:
        raw = getattr(in_stream, "buffer", in_stream).read(_MAX_HOOK_BYTES + 1)
        if isinstance(raw, str):
            raw = raw.encode("utf-8")
        if raw and len(raw) <= _MAX_HOOK_BYTES:
            parsed = json.loads(raw.decode("utf-8"))
            if isinstance(parsed, dict):
                payload = parsed
    except (OSError, ValueError, RecursionError):
        pass

    result = handle_hook_payload(
        payload,
        config=config,
        session_id=session_id,
        base_dir=base_dir,
    )
    # Stop hooks must not ask the host to resume work by returning "block".
    if _hook_name(payload).strip().lower() in _STOP_HOOK_EVENTS:
        result.pop("hookSpecificOutput", None)
        result.pop("decision", None)
    out_stream.write(json.dumps(result, allow_nan=False) + "\n")
    out_stream.flush()
    return 0


__all__ = [
    "parse_log_line",
    "LogStreamParser",
    "scan_jsonl_file",
    "watch_paths",
    "handle_hook_payload",
    "run_hook_stdin",
]
