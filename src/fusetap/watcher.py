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
import json
import os
import re
import sys
import hashlib
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, TextIO

from .breaker import CircuitBreaker
from .detector import (
    compute_error_signature,
    compute_request_fingerprint,
    normalize_tool_calls,
    short_hash,
)
from .ledger import (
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
    extract_usage,
    extract_usage_from_anthropic,
    extract_usage_from_google,
    extract_usage_from_openai,
)
from .prefix import MAX_BASELINES, PrefixMonitor
from .pricing import PricingEngine, calculate_cost, infer_provider, normalize_model_name

_EXIT_CODE_RE = re.compile(r"(?i)\bexit\s+code:\s*([1-9]\d*)")
_GLOB_CHARS = frozenset("*?[")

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
            return val.strip()
    payload = data.get("payload")
    if isinstance(payload, Mapping):
        if data.get("type") == "session_meta" and isinstance(payload.get("id"), str):
            val = payload["id"].strip()
            if val:
                return val
        for key in ("session_id", "sessionId"):
            val = payload.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    return default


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


def _usage_diff(cur: UsageRecord, prev: UsageRecord | None) -> UsageRecord:
    if prev is None:
        return cur
    return UsageRecord(
        input_tokens=max(0, cur.input_tokens - prev.input_tokens),
        output_tokens=max(0, cur.output_tokens - prev.output_tokens),
        cache_read_tokens=max(0, cur.cache_read_tokens - prev.cache_read_tokens),
        cache_creation_tokens=max(0, cur.cache_creation_tokens - prev.cache_creation_tokens),
        cache_write_1h_tokens=max(0, cur.cache_write_1h_tokens - prev.cache_write_1h_tokens),
        reasoning_tokens=max(0, cur.reasoning_tokens - prev.reasoning_tokens),
    )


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
                    total_usage_rec = extract_usage_from_openai(info["total_token_usage"])
                if isinstance(info.get("last_token_usage"), Mapping):
                    usage_dict = info["last_token_usage"]
                elif isinstance(info.get("usage"), Mapping):
                    usage_dict = info["usage"]
                elif total_usage_rec is not None:
                    used_total_only = True
            elif isinstance(payload.get("usage"), Mapping):
                usage_dict = payload["usage"]
            elif "input_tokens" in payload or "output_tokens" in payload:
                usage_dict = payload

            if usage_dict is not None:
                usage = extract_usage_from_openai(usage_dict)
            elif used_total_only and total_usage_rec is not None:
                usage = _usage_diff(total_usage_rec, prev_codex_total)
            else:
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
        status_code = int(data.get("status_code") or 200)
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

    status_code_raw = data.get("status_code")
    status_code = int(status_code_raw) if isinstance(status_code_raw, int) else 200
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
        for key in ("messages", "input", "contents", "prompt", "content"):
            if key in data:
                conv = data[key]
                break
        if conv is not None or tcalls:
            fp = compute_request_fingerprint(eff_model, conv, tool_calls=tcalls)

    cost = calculate_cost(eff_model, usage, engine=engine) if not usage.is_empty else CostBreakdown()
    latency_raw = data.get("latency_ms", data.get("duration_ms", 0.0))
    try:
        latency_ms = float(latency_raw) if latency_raw is not None else 0.0
    except (TypeError, ValueError):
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
    except ValueError:
        return None
    if not isinstance(data, Mapping):
        return None
    parsed = _parse_json_object(
        data,
        default_session_id=default_session_id,
        source=source,
        engine=engine,
    )
    return parsed.event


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
        self.model: str = default_model
        self.provider: Provider = infer_provider(default_model) if default_model else Provider.UNKNOWN
        self._pending_tool_calls: list[str] = []
        self._pending_error_signature: str | None = None
        self._pending_timestamp: float = 0.0
        self._pending_provider: Provider = Provider.UNKNOWN
        self._prev_codex_total: UsageRecord | None = None
        self._monitor = PrefixMonitor(engine, min_tokens)

    def reset(self) -> None:
        """Clear pending line correlation buffers (e.g. after file truncation)."""
        self._pending_tool_calls.clear()
        self._pending_error_signature = None
        self._pending_timestamp = 0.0
        self._pending_provider = Provider.UNKNOWN
        self._prev_codex_total = None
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
        except ValueError:
            return None
        if not isinstance(data, Mapping):
            return None

        parsed = _parse_json_object(
            data,
            default_session_id=self.session_id or self.default_session_id,
            source=self.source,
            engine=self.engine,
            fallback_model=self.model,
            prev_codex_total=self._prev_codex_total,
        )

        # Update rolling context state
        if parsed.session_id and (not self.session_id or parsed.session_id != self.default_session_id):
            self.session_id = parsed.session_id
        if parsed.model:
            self.model = parsed.model
            inferred = infer_provider(parsed.model)
            if inferred is not Provider.UNKNOWN:
                self.provider = inferred
        elif parsed.provider is not Provider.UNKNOWN and self.provider is Provider.UNKNOWN:
            self.provider = parsed.provider
        if parsed.codex_total_usage is not None:
            self._prev_codex_total = parsed.codex_total_usage

        # Split-line partial records (e.g. Codex function_call / Claude tool_result error)
        if parsed.is_partial:
            if parsed.tool_calls:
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
    total = breaker.state.total_cost_usd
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

    if persist:
        pairs = _ingest(file_path, breaker, "watch")
        for ev, decision in pairs:
            _emit_status(status_stream, ev, decision, breaker)
        return summarize_session(breaker.session_id, breaker.base_dir), [ev for ev, _ in pairs]

    parser = LogStreamParser(
        default_session_id=breaker.session_id,
        source="watch",
        engine=breaker.engine,
        min_tokens=breaker.config.cache_avalanche_min_tokens,
    )
    events: list[RequestEvent] = []

    with open(file_path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            ev = parser.parse_line(line)
            if ev is None:
                continue
            decision = breaker.record_event(ev, persist=persist)
            events.append(ev)
            _emit_status(status_stream, ev, decision, breaker)

    if not events:
        tail_ev = parser.flush()
        if tail_ev is not None:
            decision = breaker.record_event(tail_ev, persist=persist)
            events.append(tail_ev)
            _emit_status(status_stream, tail_ev, decision, breaker)

    summary = summarize_events(breaker.session_id, events, fuse_state=breaker.state)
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


def _ingest(path, breaker, source, baseline=False, filter_session=False):
    """Commit each complete line with its parser context and observation."""
    pairs = []
    path = Path(path).expanduser()
    if not path.is_file() or path.resolve().is_relative_to(get_sessions_dir(breaker.base_dir).resolve()):
        return pairs
    with breaker.transaction() as state, path.open("rb") as log:
        stat = os.fstat(log.fileno())
        key = f"log:{stat.st_dev}:{stat.st_ino}"
        cursor = state["cursors"].get(key, {})
        if cursor.get("offset", 0) > stat.st_size:
            cursor = {}
        log.seek(cursor.get("offset", 0))
        contexts = cursor.get("contexts", {})
        # Rebuild fingerprints from the log. Only positions, group identifiers
        # and normalized per-turn cache reads survive a poll or hook process.
        offsets = cursor.get("prefix_offsets", {})
        monitor = PrefixMonitor(breaker.engine, breaker.config.cache_avalanche_min_tokens)
        pending = set(offsets)
        sid = cursor.get("sid", breaker.session_id)
        for line in log:
            if not line.endswith(b"\n"):
                break
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if not isinstance(row, dict) or _is_fusetap_event_dict(row) or "schema_version" in row and "checksum" in row:
                continue
            sid = _extract_session_id(row, sid)
            if filter_session and sid != breaker.session_id:
                continue
            parser = LogStreamParser(default_session_id=sid, source=source, engine=breaker.engine)
            for name, value in contexts.get(sid, {}).items():
                if name == "_prev_codex_total" and value:
                    value = UsageRecord.from_dict(value)
                elif name in ("provider", "_pending_provider"):
                    value = Provider(value)
                setattr(parser, name, value)
            ev = parser.parse_line(line.decode("utf8", "replace"), monitor_prefix=False)
            contexts[sid] = {k: v.to_dict() if isinstance(v, UsageRecord) else v
                             for k, v in vars(parser).items() if k not in ("engine", "source", "_monitor")}
            end = log.tell()
            details = dict(source=key, cursor=dict(offset=end, sid=sid, contexts=contexts,
                                                   prefix_offsets=offsets))
            msg = row.get("message")
            continuation = False
            if ev and isinstance(msg, dict) and msg.get("id") and row.get("requestId"):
                identity = json.dumps([sid, msg["id"], row["requestId"]])
                logical = hashlib.sha256(identity.encode()).hexdigest()
                old = state.get("logical", {}).get(logical, {})
                ev.logical_id = logical
                previous = old.get("tools", [])
                # Legacy checkpoints only know whether the block was charged.
                prior = ev.usage if old.get("charged") else UsageRecord.from_dict(old.get("usage"))
                continuation = bool(prior.total_prompt_tokens)
                cumulative = prior.merge_max(ev.usage)
                ev.usage, ev.cost = _usage_diff(cumulative, prior), CostBreakdown()
                ev.tool_calls = [t for t in ev.tool_calls if t not in previous]
                details.update(logical=logical, blocks={
                    "tools": previous + ev.tool_calls,
                    "usage": cumulative.to_dict(),
                })
                if not ev.tool_calls and ev.usage.is_empty:
                    ev = None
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
                pairs.append((ev, breaker.record_event(ev, **details)))
            else:
                breaker.commit("cursor", **details)
    return pairs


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
                stat = path.stat()
                generation = (stat.st_dev, stat.st_ino)
                offset, ids = discovered.get(generation, (0, set()))
                if stat.st_size < offset:
                    offset, ids = 0, set()
                if offset == stat.st_size and ids:
                    continue
                if session_id:
                    ids = {session_id}
                    offset = stat.st_size
                else:
                    with path.open("rb") as log:
                        log.seek(offset)
                        for line in log:
                            if not line.endswith(b"\n"):
                                break
                            offset = log.tell()
                            try:
                                row = json.loads(line)
                            except ValueError:
                                continue
                            if isinstance(row, dict) and (sid := _extract_session_id(row)):
                                ids.add(sid)
                    if not ids:
                        ids.add(path.stem)
                discovered[generation] = offset, ids
                for sid in sorted(ids):
                    if sid not in breakers:
                        breakers[sid] = CircuitBreaker(sid, config, base_dir)
                    br = breakers[sid]
                    for event, decision in _ingest(path, br, "watch", first and from_end,
                                                   not session_id and len(ids) > 1):
                        _emit_status(status_stream, event, decision, br)
                        if on_event:
                            on_event(event, decision)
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
            if resp.get("is_error") is True or resp.get("isError") is True or resp.get("error"):
                err_obj = resp.get("error") or resp.get("stderr") or resp.get("content") or resp
            else:
                exit_code = resp.get("exit_code", resp.get("exitCode"))
                if isinstance(exit_code, int) and exit_code != 0:
                    err_obj = resp.get("stderr") or resp.get("output") or f"exit_code:{exit_code}"
        elif is_post_failure and resp:
            err_obj = resp
    if not err_obj and is_post_failure:
        err_obj = payload.get("tool_name") or "tool_failure"
    if not err_obj:
        return None
    return compute_error_signature(error=err_obj)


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
    ingested_events: list[RequestEvent] = []
    transcript_path = data.get("transcript_path") or data.get("transcriptPath")
    if isinstance(transcript_path, str) and transcript_path.strip():
        for event, decision in _ingest(transcript_path.strip(), breaker, "hook"):
            ingested_events.append(event)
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

    fingerprint = str(data.get("request_fingerprint") or "")
    if not fingerprint and tool_calls:
        fingerprint = compute_request_fingerprint(model, None, tool_calls=tool_calls)

    # 3. Evaluate & persist according to hook phase
    if is_pre:
        # Avoid double-counting if transcript ingestion already recorded this exact tool call
        already_recorded = bool(
            ingested_events
            and tool_calls
            and ingested_events[-1].tool_calls == tool_calls
            and not error_signature
            and usage.is_empty
        )
        if already_recorded:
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
                request_fingerprint=fingerprint,
                tool_calls=tool_calls,
                error_signature=error_signature,
            )
            rec_decision = breaker.record_event(ev, now=ts, persist=True)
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
        # When paired with PreToolUse, omit tool_calls on error-only failure hooks so
        # tool_calls aren't double-counted while error_signature still tracks error loops.
        rec_tool_calls = []
        rec_fp = fingerprint if rec_tool_calls else ""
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
            request_fingerprint=rec_fp,
            tool_calls=rec_tool_calls,
            error_signature=error_signature,
        )
        decision = breaker.record_event(ev, now=ts, persist=True)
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

    raw = in_stream.read()
    payload: dict[str, Any] = {}
    if raw and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                payload = parsed
        except ValueError:
            payload = {}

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
    out_stream.write(json.dumps(result, ensure_ascii=False) + "\n")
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
