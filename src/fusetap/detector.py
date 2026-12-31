"""Anomaly detectors: prompt-cache avalanches and agent loops.

Both detectors are pure in-memory state machines (no I/O). The breaker feeds
them one request at a time and turns their ``AlertEvent``s into trips.

Helpers exported for the proxy / watcher / hooks:

* ``compute_request_fingerprint(model, messages_or_input, tool_calls=None, tail=2)``
* ``normalize_tool_calls(raw) -> list[str]`` — ``"<tool_name>:<args_hash>"`` signatures
* ``tool_call_signature(tool_calls) -> str``
* ``compute_error_signature(status_code=None, error=None) -> str``
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from copy import deepcopy
from fractions import Fraction
from typing import TYPE_CHECKING, Any, Iterable, Mapping

from .models import (
    ALERT_CACHE_AVALANCHE,
    ALERT_LOOP_DETECTED,
    SEVERITY_WARNING,
    AlertEvent,
    FuseConfig,
    UsageRecord,
)
from .pricing import normalize_model_name

if TYPE_CHECKING:  # pragma: no cover
    from .pricing import PricingEngine

#: Keys that differ between otherwise-identical requests and must not affect
#: fingerprints (ids, cache breakpoints, thinking signatures, timestamps...).
VOLATILE_KEYS = frozenset(
    {
        "id",
        "tool_use_id",
        "tool_call_id",
        "call_id",
        "item_id",
        "cache_control",
        "signature",
        "encrypted_content",
        "timestamp",
        "created",
        "created_at",
        "response_id",
        "previous_response_id",
        "metadata",
    }
)


# --------------------------------------------------------------------------- #
# Hashing helpers
# --------------------------------------------------------------------------- #


def stable_json(obj: Any) -> str:
    """Deterministic compact JSON (sorted keys, non-JSON values stringified)."""
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)


def short_hash(text: str, length: int = 16) -> str:
    """Hex sha256 prefix of ``text``."""
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:length]


#: Keys holding user/tool payloads that are kept verbatim (never scrubbed), so
#: e.g. ``get_issue({"id": 1})`` and ``get_issue({"id": 2})`` stay distinct.
_PAYLOAD_KEYS = frozenset({"input", "arguments", "args", "tool_input", "parameters"})


_RESULT_NOISE = frozenset({"duration_ms", "duration_s", "elapsed_ms", "elapsed_s", "attempt"})
_ATTEMPT = re.compile(r"\battempt\s*#?\d+\b", re.I)


def _scrub(obj: Any, result: bool = False, assistant: bool = False, function: bool = False) -> Any:
    """Recursively drop ``VOLATILE_KEYS`` from dicts (tool payloads kept verbatim)."""
    if isinstance(obj, Mapping):
        assistant = assistant or obj.get("role") in ("assistant", "model")
        result = (result or obj.get("role") in ("tool", "function")
                  or obj.get("type") in ("tool_result", "function_call_output", "custom_tool_call_output"))
        cleaned = {}
        for k, v in obj.items():
            if k in VOLATILE_KEYS or (result and k in _RESULT_NOISE):
                continue
            if k == "arguments" and (function or obj.get("type") == "function_call"):
                # Canonicalize JSON syntax without stripping IDs inside arguments.
                v = _maybe_json(v)
            elif k not in _PAYLOAD_KEYS:
                v = _scrub(v, result or k == "functionResponse", assistant,
                           function=k in ("function", "function_call"))
            cleaned[str(k)] = v
        return cleaned
    if isinstance(obj, (list, tuple)):
        return [_scrub(v, result, assistant) for v in obj]
    if isinstance(obj, str):
        if result:
            return normalize_tool_text(obj)
        if assistant:
            return _ATTEMPT.sub("Attempt #", obj)
    return obj


def _extract_conversation(messages_or_input: Any) -> Any:
    """Accept a message list, a Responses ``input`` (str/list) or a whole request body."""
    if isinstance(messages_or_input, Mapping):
        for key in ("messages", "input", "contents", "prompt"):
            if key in messages_or_input:
                return messages_or_input[key]
    return messages_or_input


def _maybe_json(value: Any) -> Any:
    if isinstance(value, str):
        s = value.strip()
        if s[:1] in ("{", "["):
            try:
                return json.loads(s)
            except ValueError:
                return value
    return value


def _one_tool_signature(item: Any) -> str | None:
    if item is None:
        return None
    if isinstance(item, str):
        return item.strip() or None
    if not isinstance(item, Mapping):
        return f"tool:{short_hash(stable_json(item), 12)}"
    if isinstance(item.get("functionCall"), Mapping):  # Gemini part
        item = item["functionCall"]
    fn = item.get("function") if isinstance(item.get("function"), Mapping) else {}
    name = item.get("name") or item.get("tool_name") or fn.get("name") or "tool"
    args: Any = None
    for key in ("input", "arguments", "args", "tool_input", "parameters"):
        if key in item:
            args = item[key]
            break
    if args is None and "arguments" in fn:
        args = fn["arguments"]
    args = _maybe_json(args)
    return f"{name}:{short_hash(stable_json(args), 12)}"


def normalize_tool_calls(raw: Any) -> list[str]:
    """Normalize tool calls into stable ``"<name>:<args_hash12>"`` signatures.

    Accepts ``None``, a single item or a list of: already-normalized strings,
    Anthropic ``tool_use`` blocks (``name``/``input``), OpenAI Chat
    ``tool_calls`` (``function.name``/``function.arguments`` JSON string),
    Responses ``function_call`` items (``name``/``arguments``), Gemini
    ``functionCall`` parts (``name``/``args``) and Claude Code hook payloads
    (``tool_name``/``tool_input``). Order is preserved.
    """
    if raw is None:
        return []
    items: Iterable[Any] = raw if isinstance(raw, (list, tuple)) else [raw]
    out: list[str] = []
    for item in items:
        sig = _one_tool_signature(item)
        if sig:
            out.append(sig)
    return out


def tool_call_signature(tool_calls: Any) -> str:
    """Single string signature for a turn's tool calls ("" when none)."""
    return "|".join(normalize_tool_calls(tool_calls))


def compute_request_fingerprint(
    model: str | None,
    messages_or_input: Any,
    tool_calls: Any = None,
    tail: int | None = 2,
) -> str:
    """Stable 16-hex fingerprint of a request, for loop / retry-storm detection.

    Only the last ``tail`` messages are hashed by default (agent loops resend
    an ever-growing history, but the *tail* — last assistant action + its
    result — repeats verbatim). Pass ``tail=None`` to hash the whole input.
    Volatile keys (ids, ``cache_control``, signatures, ...) are ignored and
    the model name is normalized. Returns ``""`` when there is nothing to hash.
    """
    conv = _extract_conversation(messages_or_input)
    if isinstance(conv, (list, tuple)) and tail is not None and tail > 0:
        conv = list(conv)[-tail:]
    tools = normalize_tool_calls(tool_calls)
    if conv in (None, "", [], {}) and not tools:
        return ""
    payload = {"model": normalize_model_name(model), "input": _scrub(conv), "tool_calls": tools}
    return short_hash(stable_json(payload), 16)


_VOLATILE_TEXT_RE = re.compile(
    r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"  # uuid
    r"|\b[0-9a-f]{16,}\b"  # long hex ids
    r"|\b(?:req|msg|call|toolu|chatcmpl|resp)_[A-Za-z0-9]+"  # api ids
    r"|\b(?:\d{4}-\d{2}-\d{2}[T ])?\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?\b"
    r"|\battempt\s*#?\d+\b"
    r"|\b\d+(?:\.\d+)?\s*(?:ms|s|seconds?)\b",
    re.IGNORECASE,
)


def normalize_tool_text(text: str) -> str:
    return _VOLATILE_TEXT_RE.sub("#", text)


def normalize_tool_data(data: Mapping[str, Any]) -> str:
    """Use the same volatile-field policy for structured results and request tails."""
    return stable_json(_scrub(data, result=True))


def compute_error_signature(status_code: int | None = None, error: Any = None) -> str:
    """Stable signature for an error so repeated failures can be counted.

    ``error`` may be an API error body (``{"error": {"type", "message"}}``),
    an error dict, an exception or a string (e.g. a failing tool result).
    Volatile substrings (ids, clocks, durations) are masked before hashing. Returns
    ``""`` for success (status < 400 and no error).
    Format: ``"<status|na>:<error_type>:<hash10>"``.
    """
    if (status_code is None or status_code < 400) and not error:
        return ""
    etype = "error"
    message = ""
    if isinstance(error, Mapping):
        inner = error.get("error") if isinstance(error.get("error"), Mapping) else error
        etype = str(inner.get("type") or inner.get("code") or inner.get("status") or etype)
        detail = inner.get("message") or inner.get("detail") or inner
        if isinstance(detail, (Mapping, list, tuple)):
            message = stable_json(_scrub(detail, result=True))
        else:
            message = str(detail)
    elif isinstance(error, BaseException):
        etype = type(error).__name__
        message = str(error)
    elif error is not None:
        message = str(error)
    masked = _VOLATILE_TEXT_RE.sub("#", message.strip().lower())[:2000]
    status = str(status_code) if status_code is not None else "na"
    return f"{status}:{etype}:{short_hash(masked, 10)}"


# --------------------------------------------------------------------------- #
# Loop detector
# --------------------------------------------------------------------------- #


class LoopDetector:
    """Counts consecutive identical values in three independent dimensions:

    * ``fingerprint`` — request fingerprints
    * ``tool_calls``  — tool-call signatures of a turn
    * ``error``       — non-empty error signatures

    An empty value resets that dimension's streak. A loop is reported when any
    streak reaches ``threshold`` = ``max(2, max_loop)`` (``max_loop <= 0``
    disables detection).
    """

    DIMENSIONS = ("fingerprint", "tool_calls", "error")
    _LABELS = {
        "fingerprint": "request",
        "tool_calls": "tool call",
        "error": "error",
    }

    def __init__(self, max_loop: int = 3) -> None:
        self.max_loop = int(max_loop)
        self._pending_text = ""
        self._history = {d: [] for d in self.DIMENSIONS}
        self._period_length = {d: 0 for d in self.DIMENSIONS}
        self._last: dict[str, str] = {d: "" for d in self.DIMENSIONS}
        self._streak: dict[str, int] = {d: 0 for d in self.DIMENSIONS}

    @property
    def threshold(self) -> int:
        """Effective consecutive-occurrence threshold (0 = disabled)."""
        return 0 if self.max_loop <= 0 else max(2, self.max_loop)

    @property
    def streaks(self) -> dict[str, int]:
        """Current streak per dimension (copy)."""
        return dict(self._streak)

    @staticmethod
    def _values(
        fingerprint: str | None, tool_calls: Any, error_signature: str | None
    ) -> dict[str, str]:
        return {
            "fingerprint": fingerprint or "",
            "tool_calls": tool_call_signature(tool_calls),
            "error": error_signature or "",
        }

    def _next(self, values: Mapping[str, str]) -> dict[str, int]:
        nxt: dict[str, int] = {}
        for dim in self.DIMENSIONS:
            v = values[dim]
            if not v:
                nxt[dim] = 0
            elif v == self._last[dim]:
                nxt[dim] = self._streak[dim] + 1
            else:
                nxt[dim] = 1
        return nxt

    def _alternating(self, dim, value):
        history = self._history.get(dim, [])
        if not value:
            return 0
        if not history or not history[-1] or value == history[-1]:
            return 1
        if len(history) >= 2 and value == history[-2]:
            return max(2, self._period_length[dim]) + 1
        return 2

    def _alert(
        self, values: Mapping[str, str], streaks: Mapping[str, int], timestamp: float | None, result: str = ""
    ) -> AlertEvent | None:
        t = self.threshold
        if t <= 0:
            return None
        hits = [(streaks[d], d) for d in self.DIMENSIONS if streaks[d] >= t]
        if not hits:
            for dim, value in values.items():
                # Proxy actions with changing input need the result-pair
                # check in observe; raw tool names alone are ambiguous.
                if dim == "tool_calls" and (values["fingerprint"] or result):
                    continue
                if self._alternating(dim, value) >= max(4, t):
                    return AlertEvent(kind=ALERT_LOOP_DETECTED, severity=SEVERITY_WARNING,
                                      message=f"Loop detected: alternating {dim} (A-B-A-B).",
                                      timestamp=time.time() if timestamp is None else timestamp,
                                      details={"dimension": dim, "period": 2})
            return None
        count, dim = max(hits)
        label = self._LABELS[dim]
        return AlertEvent(
            kind=ALERT_LOOP_DETECTED,
            severity=SEVERITY_WARNING,
            message=f"Loop detected: identical {label} repeated {count}x in a row (threshold {t}).",
            timestamp=time.time() if timestamp is None else timestamp,
            details={
                "dimension": dim,
                "signature": values[dim],
                "count": count,
                "threshold": t,
                "streaks": dict(streaks),
            },
        )

    def peek(
        self,
        fingerprint: str | None = "",
        tool_calls: Any = None,
        error_signature: str | None = None,
        timestamp: float | None = None,
        phase: str = "",
        logical_id: str = "",
        result: str = "",
    ) -> AlertEvent | None:
        """Would this upcoming request complete a loop? Does NOT update state."""
        # Histories hold at most two entries per dimension. Run the same
        # transition on a copy so gaps, outcomes and cycles agree with observe.
        return deepcopy(self).observe(fingerprint, tool_calls, error_signature, timestamp,
                                      phase, logical_id, result)

    def observe(
        self,
        fingerprint: str | None = "",
        tool_calls: Any = None,
        error_signature: str | None = None,
        timestamp: float | None = None,
        phase: str = "",
        logical_id: str = "",
        result: str = "",
    ) -> AlertEvent | None:
        """Record one completed request; returns a loop alert if a streak hit the threshold."""
        values = self._values(fingerprint, tool_calls, error_signature)
        action = values["tool_calls"]
        if phase == "finish":
            # The pre-hook already counted this action. Its result is new.
            values["tool_calls"] = ""
        # A Claude text block is a gap only if the next turn starts
        # without a tool block for this message. Persist across watch polls.
        if self._pending_text and self._pending_text != logical_id:
            self._history["tool_calls"] = []
            self._streak["tool_calls"] = self._period_length["tool_calls"] = 0
            self._last["tool_calls"] = ""
        self._pending_text = logical_id if not values["tool_calls"] else ""
        # Completed successes and changed outcomes interrupt blind retries.
        # Keep the error stream independent so A/B failures still trip.
        changed = values["error"] != self._last["error"]
        prior = self._history.get("cycle")
        if result.startswith("ok:") and (not prior or prior[-1][1] != result):
            changed = True
        if (phase == "finish" and not values["error"]) or (phase != "start" and changed):
            for dim in ("tool_calls", "fingerprint"):
                self._streak[dim] = self._period_length[dim] = 0
                self._history[dim] = []
                self._last[dim] = ""
        streaks = self._next(values)
        ignored = {"error"} if phase == "start" else (
            {"tool_calls", "fingerprint"} if phase == "finish" else set())
        if self._pending_text:
            ignored.add("tool_calls")
        alert = self._alert(values, streaks, timestamp, result)
        for dim, value in values.items():
            if dim not in ignored:
                self._period_length[dim] = self._alternating(dim, value)
                self._history[dim] = (self._history[dim] + [value])[-2:]
                self._last[dim] = value
                self._streak[dim] = streaks[dim]
        # Hook finishes can be separated by transcript observations of the
        # same actions. Keep their completed pairs independent of proxy pairs.
        if phase == "start":
            return alert
        dimension = "hook_cycle" if phase == "finish" else "cycle"
        pair = [action, result] if result and action else []
        length = self._alternating(dimension, pair)
        self._period_length[dimension] = length
        cycle = (self._history.get(dimension, []) + [pair])[-2:] if pair else []
        self._history[dimension] = cycle
        if (not alert and self.threshold and length >= max(4, self.threshold)
                and not all(row[1].startswith("ok:") for row in cycle)):
            return AlertEvent(kind=ALERT_LOOP_DETECTED, severity=SEVERITY_WARNING,
                              message="Loop detected: alternating tool results (A-B-A-B).",
                              timestamp=time.time() if timestamp is None else timestamp,
                              details={"dimension": "tool_calls", "period": 2})
        return alert

    def reset(self) -> None:
        self._pending_text = ""
        self._history = {d: [] for d in self.DIMENSIONS}
        self._period_length = {d: 0 for d in self.DIMENSIONS}
        self._last = {d: "" for d in self.DIMENSIONS}
        self._streak = {d: 0 for d in self.DIMENSIONS}


# --------------------------------------------------------------------------- #
# Cache avalanche detector
# --------------------------------------------------------------------------- #


def missed_cache_tokens(previous_reads: int, usage: UsageRecord) -> int:
    """Bound the estimated drop by both prior reads and current prompt size."""
    return max(0, min(previous_reads, usage.total_prompt_tokens) - usage.cache_read_tokens)


class CacheAvalancheDetector:
    """Detects prompt-cache collapses, tracked independently per (normalized) model.

    Requests whose ``total_prompt_tokens < min_tokens`` are ignored entirely
    (side calls such as title generation must neither trigger nor reset).

    (a) **Hit-rate cliff** (``details.subtype == "hit_rate_drop"``): the previous
        substantial turn had hit ratio ``prev >= min_prev_ratio`` and the
        current one has ``ratio <= prev * (1 - drop_ratio)`` (relative drop).
    (b) **Rebuild streak** (``details.subtype == "rebuild_streak"``): a turn is
        a *rebuild* when ``cache_creation_tokens >= rebuild_threshold`` (default
        ``min_tokens``) AND ``cache_read_tokens < cache_creation_tokens``. An
        alert fires on every turn once ``rebuild_streak`` consecutive rebuilds
        occur (``rebuild_streak <= 0`` disables).

    Alerts have ``kind == "cache_avalanche"``; when a ``PricingEngine`` is given
    ``details.estimated_extra_cost_usd`` estimates the cost of the miss.
    """

    def __init__(
        self,
        drop_ratio: float = 0.5,
        min_prev_ratio: float = 0.5,
        min_tokens: int = 2000,
        rebuild_streak: int = 2,
        rebuild_threshold: int | None = None,
    ) -> None:
        self.drop_ratio = float(drop_ratio)
        self.min_prev_ratio = float(min_prev_ratio)
        self.min_tokens = int(min_tokens)
        self.rebuild_streak = int(rebuild_streak)
        self.rebuild_threshold = int(rebuild_threshold if rebuild_threshold is not None else min_tokens)
        self._reads = {}
        self._totals: dict[str, int] = {}
        self._prev_ratio: dict[str, float] = {}
        self._rebuilds: dict[str, int] = {}

    @classmethod
    def from_config(cls, config: FuseConfig) -> "CacheAvalancheDetector":
        return cls(
            drop_ratio=config.cache_avalanche_drop_ratio,
            min_prev_ratio=config.cache_avalanche_min_prev_ratio,
            min_tokens=config.cache_avalanche_min_tokens,
            rebuild_streak=config.cache_rebuild_streak,
        )

    @staticmethod
    def _key(model: str | None) -> str:
        return normalize_model_name(model) or "_"

    def previous_ratio(self, model: str | None = "") -> float | None:
        """Last recorded hit ratio for ``model`` (None if no substantial turn yet)."""
        return self._prev_ratio.get(self._key(model))

    def rebuild_count(self, model: str | None = "") -> int:
        """Current consecutive-rebuild streak for ``model``."""
        return self._rebuilds.get(self._key(model), 0)

    def observe(
        self,
        usage: UsageRecord,
        model: str | None = "",
        timestamp: float | None = None,
        engine: "PricingEngine | None" = None,
        bucket: str = "",
    ) -> list[AlertEvent]:
        """Feed one completed request; returns 0-2 ``cache_avalanche`` alerts."""
        total = usage.total_prompt_tokens
        if total < max(1, self.min_tokens):
            return []
        ts = time.time() if timestamp is None else timestamp
        key = bucket + self._key(model)
        ratio = usage.cache_hit_ratio
        alerts: list[AlertEvent] = []

        # (a) hit-rate cliff
        prev = self._prev_ratio.get(key)
        previous_reads = self._reads.get(key, 0)
        previous_total = self._totals.get(key)
        # Older checkpoints only have the rounded floating-point ratio.
        previous = (Fraction(previous_reads, previous_total) if previous_total
                    else Fraction(str(prev or 0)))
        self._reads[key] = usage.cache_read_tokens
        self._totals[key] = total
        if (
            prev is not None
            and previous >= Fraction(str(self.min_prev_ratio))
            and prev > 0
            and previous_reads > usage.cache_read_tokens
            and Fraction(usage.cache_read_tokens, total) <= previous * (1 - Fraction(str(self.drop_ratio)))
        ):
            missed = missed_cache_tokens(previous_reads, usage)
            details: dict[str, Any] = {
                "subtype": "hit_rate_drop",
                "model": model or "",
                "previous_hit_ratio": round(prev, 4),
                "current_hit_ratio": round(ratio, 4),
                "prompt_tokens": total,
                "cache_read_tokens": usage.cache_read_tokens,
                "cache_creation_tokens": usage.cache_creation_tokens,
                "missed_cache_tokens": missed,
            }
            if engine is not None:
                details["estimated_extra_cost_usd"] = engine.cache_miss_cost(model, missed)
            alerts.append(
                AlertEvent(
                    kind=ALERT_CACHE_AVALANCHE,
                    severity=SEVERITY_WARNING,
                    message=(
                        f"Cache avalanche: hit rate fell from {prev:.0%} to {ratio:.0%} "
                        f"on a {total:,}-token prompt (~{missed:,} tokens re-billed)."
                    ),
                    timestamp=ts,
                    details=details,
                )
            )
        self._prev_ratio[key] = ratio

        # (b) consecutive large rebuilds
        is_rebuild = (
            usage.cache_creation_tokens >= max(1, self.rebuild_threshold)
            and usage.cache_read_tokens < usage.cache_creation_tokens
        )
        streak = self._rebuilds.get(key, 0) + 1 if is_rebuild else 0
        self._rebuilds[key] = streak
        if is_rebuild and self.rebuild_streak > 0 and streak >= self.rebuild_streak:
            details = {
                "subtype": "rebuild_streak",
                "model": model or "",
                "streak": streak,
                "threshold": self.rebuild_streak,
                "cache_creation_tokens": usage.cache_creation_tokens,
                "cache_read_tokens": usage.cache_read_tokens,
                "prompt_tokens": total,
            }
            if engine is not None:
                writes = engine.calculate(model, usage).cache_write_cost
                # Price just the replacement reads at the same prompt length.
                reads = UsageRecord(input_tokens=total - usage.cache_creation_tokens,
                                    cache_read_tokens=usage.cache_creation_tokens)
                details["estimated_extra_cost_usd"] = max(
                    0.0, writes - engine.calculate(model, reads).cache_read_cost)
            alerts.append(
                AlertEvent(
                    kind=ALERT_CACHE_AVALANCHE,
                    severity=SEVERITY_WARNING,
                    message=(
                        f"Cache avalanche: prompt cache rebuilt {streak} turns in a row "
                        f"({usage.cache_creation_tokens:,} tokens written this turn)."
                    ),
                    timestamp=ts,
                    details=details,
                )
            )
        return alerts

    def reset(self, clear_history: bool = False) -> None:
        """Clear rebuild streaks (and hit-ratio history when ``clear_history``)."""
        self._rebuilds.clear()
        if clear_history:
            self._prev_ratio.clear()
            self._reads.clear()
            self._totals.clear()


__all__ = [
    "VOLATILE_KEYS",
    "stable_json",
    "short_hash",
    "normalize_tool_calls",
    "tool_call_signature",
    "compute_request_fingerprint",
    "compute_error_signature",
    "LoopDetector",
    "CacheAvalancheDetector",
]
