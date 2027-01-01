"""Core data models for FuseTap.

Everything here is a plain dataclass or enum with lossless ``to_dict()`` /
``from_dict()`` JSON round-tripping. No I/O happens in this module.

Conventions
-----------
* **Timestamps** are ``float`` UNIX epoch seconds (``time.time()``).
* **Money** is ``float`` USD.
* ``UsageRecord.input_tokens`` is ALWAYS the *uncached* input token count, so::

      total_prompt_tokens = input_tokens + cache_read_tokens + cache_creation_tokens

* ``UsageRecord.output_tokens`` INCLUDES reasoning/thinking tokens (they are
  billed as output). ``reasoning_tokens`` is an informational subset of it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, fields
from enum import Enum
from typing import Any, Mapping


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _known_kwargs(cls: type, data: Mapping[str, Any]) -> dict[str, Any]:
    """Return only the keys of ``data`` that are dataclass fields of ``cls``."""
    names = {f.name for f in fields(cls)}
    return {k: v for k, v in data.items() if k in names}


def _as_int(value: Any) -> int:
    """Coerce a possibly-missing / possibly-None / possibly-str number to int >= 0."""
    if value is None or isinstance(value, bool):
        return 0
    try:
        return max(0, int(value))
    except (TypeError, ValueError, OverflowError):
        try:
            return max(0, int(float(value)))
        except (TypeError, ValueError, OverflowError):
            return 0


def _as_float(value: Any, default: float = 0.0) -> float:
    if value is None or isinstance(value, bool):
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _get(d: Any, *keys: str) -> Any:
    """Safe nested ``dict`` lookup: ``_get(d, "a", "b")`` == ``d["a"]["b"]`` or None."""
    cur = d
    for k in keys:
        if not isinstance(cur, Mapping):
            return None
        cur = cur.get(k)
    return cur


# --------------------------------------------------------------------------- #
# Enums
# --------------------------------------------------------------------------- #


class Provider(str, Enum):
    """Upstream LLM API provider family."""

    ANTHROPIC = "anthropic"
    OPENAI = "openai"
    GOOGLE = "google"
    UNKNOWN = "unknown"

    @classmethod
    def _missing_(cls, value: object) -> "Provider":
        if isinstance(value, str):
            low = value.strip().lower()
            for member in cls:
                if member.value == low:
                    return member
        return cls.UNKNOWN

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self.value


class FuseReason(str, Enum):
    """Why the fuse tripped."""

    BUDGET_EXCEEDED = "budget_exceeded"
    BURN_RATE_EXCEEDED = "burn_rate_exceeded"
    LOOP_DETECTED = "loop_detected"
    CACHE_AVALANCHE = "cache_avalanche"

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self.value


def _reason_or_none(value: Any) -> FuseReason | None:
    if value is None or value == "":
        return None
    if isinstance(value, FuseReason):
        return value
    try:
        return FuseReason(value)
    except ValueError:
        return None


# --------------------------------------------------------------------------- #
# Usage
# --------------------------------------------------------------------------- #


@dataclass
class UsageRecord:
    """Token usage for one request.

    ``input_tokens`` is UNCACHED input only. ``output_tokens`` includes
    reasoning tokens; ``reasoning_tokens`` is an informational subset.
    """

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0
    cache_write_1h_tokens: int = 0
    reasoning_tokens: int = 0
    # Disjoint subsets of cache_creation_tokens, like Anthropic's 1h writes.
    cache_write_30m_tokens: int = 0
    cache_write_12h_tokens: int = 0

    @property
    def total_prompt_tokens(self) -> int:
        """All prompt-side tokens: uncached + cache read + cache creation."""
        return self.input_tokens + self.cache_read_tokens + self.cache_creation_tokens

    @property
    def total_tokens(self) -> int:
        """Prompt-side tokens + output tokens."""
        return self.total_prompt_tokens + self.output_tokens

    @property
    def cache_hit_ratio(self) -> float:
        """Fraction of prompt tokens served from cache (0.0 when no prompt)."""
        total = self.total_prompt_tokens
        return (self.cache_read_tokens / total) if total > 0 else 0.0

    @property
    def is_empty(self) -> bool:
        return self.total_tokens == 0

    def __add__(self, other: "UsageRecord") -> "UsageRecord":
        if not isinstance(other, UsageRecord):
            return NotImplemented
        return UsageRecord(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cache_read_tokens=self.cache_read_tokens + other.cache_read_tokens,
            cache_creation_tokens=self.cache_creation_tokens + other.cache_creation_tokens,
            cache_write_1h_tokens=self.cache_write_1h_tokens + other.cache_write_1h_tokens,
            reasoning_tokens=self.reasoning_tokens + other.reasoning_tokens,
            cache_write_30m_tokens=self.cache_write_30m_tokens + other.cache_write_30m_tokens,
            cache_write_12h_tokens=self.cache_write_12h_tokens + other.cache_write_12h_tokens,
        )

    def merge_max(self, other: "UsageRecord") -> "UsageRecord":
        """Field-wise max. Useful for streaming where usage arrives cumulatively
        in several events (e.g. Anthropic ``message_start`` + ``message_delta``)."""
        return UsageRecord(
            input_tokens=max(self.input_tokens, other.input_tokens),
            output_tokens=max(self.output_tokens, other.output_tokens),
            cache_read_tokens=max(self.cache_read_tokens, other.cache_read_tokens),
            cache_creation_tokens=max(self.cache_creation_tokens, other.cache_creation_tokens),
            cache_write_1h_tokens=max(self.cache_write_1h_tokens, other.cache_write_1h_tokens),
            reasoning_tokens=max(self.reasoning_tokens, other.reasoning_tokens),
            cache_write_30m_tokens=max(self.cache_write_30m_tokens, other.cache_write_30m_tokens),
            cache_write_12h_tokens=max(self.cache_write_12h_tokens, other.cache_write_12h_tokens),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "cache_creation_tokens": self.cache_creation_tokens,
            "cache_write_1h_tokens": self.cache_write_1h_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "cache_write_30m_tokens": self.cache_write_30m_tokens,
            "cache_write_12h_tokens": self.cache_write_12h_tokens,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "UsageRecord":
        data = data or {}
        return cls(
            input_tokens=_as_int(data.get("input_tokens")),
            output_tokens=_as_int(data.get("output_tokens")),
            cache_read_tokens=_as_int(data.get("cache_read_tokens")),
            cache_creation_tokens=_as_int(data.get("cache_creation_tokens")),
            cache_write_1h_tokens=_as_int(data.get("cache_write_1h_tokens")),
            reasoning_tokens=_as_int(data.get("reasoning_tokens")),
            cache_write_30m_tokens=_as_int(data.get("cache_write_30m_tokens")),
            cache_write_12h_tokens=_as_int(data.get("cache_write_12h_tokens")),
        )


_USAGE_KEYS = ("usage", "usageMetadata", "usage_metadata")


def _unwrap_usage(data: Any, *wrappers: str) -> Mapping[str, Any]:
    """Find the ``usage`` mapping inside a response/event/usage dict."""
    if not isinstance(data, Mapping):
        return {}
    for w in wrappers:
        inner = data.get(w)
        if isinstance(inner, Mapping) and any(key in inner for key in _USAGE_KEYS):
            data = inner
            break
    for key in _USAGE_KEYS:
        inner = data.get(key)
        if isinstance(inner, Mapping):
            return inner
    return {} if any(key in data for key in _USAGE_KEYS) else data


def extract_usage_from_anthropic(data: Mapping[str, Any] | None) -> UsageRecord:
    """Extract usage from an Anthropic Messages API payload.

    Accepts a full response (``{"usage": {...}}``), a streaming
    ``message_start`` event (``{"message": {"usage": {...}}}``), a
    ``message_delta`` event, or the bare usage dict itself. Anthropic's
    ``input_tokens`` is already uncached, so it is used as-is.
    """
    u = _unwrap_usage(data, "message")
    cache_creation = _as_int(u.get("cache_creation_input_tokens"))
    if cache_creation == 0 and isinstance(u.get("cache_creation"), Mapping):
        cache_creation = sum(_as_int(v) for v in u["cache_creation"].values())
    return UsageRecord(
        input_tokens=_as_int(u.get("input_tokens")),
        output_tokens=_as_int(u.get("output_tokens")),
        cache_read_tokens=_as_int(u.get("cache_read_input_tokens")),
        cache_creation_tokens=cache_creation,
        cache_write_1h_tokens=_as_int(_get(u, "cache_creation", "ephemeral_1h_input_tokens")),
        reasoning_tokens=0,
    )


def extract_usage_from_openai(data: Mapping[str, Any] | None) -> UsageRecord:
    """Extract usage from an OpenAI(-compatible) payload.

    Handles Chat Completions (``prompt_tokens`` / ``completion_tokens`` /
    ``prompt_tokens_details.cached_tokens``), the Responses API
    (``input_tokens`` / ``output_tokens`` / ``input_tokens_details.cached_tokens``,
    also wrapped in ``{"response": {...}}`` streaming events), Codex CLI
    ``token_count`` records (``cached_input_tokens``), DeepSeek-style
    ``prompt_cache_hit_tokens`` and relays that pass through Anthropic-style
    ``cache_read_input_tokens`` / ``cache_creation_input_tokens``.

    OpenAI reports prompt tokens INCLUDING cached ones; the cached count is
    subtracted so that ``input_tokens`` is uncached (never negative).
    """
    try:
        return _openai_usage(_unwrap_usage(data, "response"))
    except ValueError:
        # Tolerant transcript extraction cannot substantiate these counters.
        return UsageRecord()


def _openai_usage(u: Mapping[str, Any]) -> UsageRecord:
    if "prompt_tokens" in u:
        prompt = _as_int(u.get("prompt_tokens"))
        output = _as_int(u.get("completion_tokens", u.get("output_tokens")))
    else:
        prompt = _as_int(u.get("input_tokens"))
        output = _as_int(u.get("output_tokens", u.get("completion_tokens")))

    cached = 0
    for path in (
        ("prompt_tokens_details", "cached_tokens"),
        ("input_tokens_details", "cached_tokens"),
        ("cached_input_tokens",),
        ("prompt_cache_hit_tokens",),
        ("cache_read_input_tokens",),
    ):
        val = _as_int(_get(u, *path))
        if val:
            cached = val
            break

    details = u.get("input_tokens_details") or u.get("prompt_tokens_details")
    writes = _get(details, "cache_write_tokens_details")
    short = _as_int(_get(writes, "ttl_30m_tokens"))
    long = _as_int(_get(writes, "ttl_12h_tokens"))
    cache_creation = (_as_int(_get(details, "cache_write_tokens"))
                      or short + long or _as_int(u.get("cache_creation_input_tokens")))
    if (writes and _get(details, "cache_write_tokens") is not None
            and short + long != _as_int(details["cache_write_tokens"])):
        raise ValueError("inconsistent cache write lifetimes")

    reasoning = 0
    for path in (
        ("completion_tokens_details", "reasoning_tokens"),
        ("output_tokens_details", "reasoning_tokens"),
        ("reasoning_output_tokens",),
    ):
        val = _as_int(_get(u, *path))
        if val:
            reasoning = val
            break

    uncached = prompt - cached - cache_creation
    relay = "cache_read_input_tokens" in u or "cache_creation_input_tokens" in u
    native = details or u.get("cached_input_tokens") or u.get("prompt_cache_hit_tokens")
    if uncached < 0 and relay and not native:
        # Only explicit Anthropic relay counters can be exclusive of the prompt.
        uncached = prompt
    elif uncached < 0:
        raise ValueError("cache tokens exceed prompt")
    if reasoning > output:
        raise ValueError("reasoning tokens exceed output")
    if "total_tokens" in u and _as_int(u["total_tokens"]) != uncached + cached + cache_creation + output:
        raise ValueError("inconsistent total tokens")
    return UsageRecord(
        input_tokens=uncached,
        output_tokens=output,
        cache_read_tokens=cached,
        cache_creation_tokens=cache_creation,
        reasoning_tokens=reasoning,
        cache_write_30m_tokens=short,
        cache_write_12h_tokens=long,
    )


def extract_usage_from_google(data: Mapping[str, Any] | None) -> UsageRecord:
    """Extract usage from a Gemini ``generateContent`` payload (``usageMetadata``).

    ``promptTokenCount`` includes cached tokens. Tool-use prompts are additional
    input, and thinking tokens are additional output.
    """
    u = _unwrap_usage(data, "response")
    prompt = _as_int(u.get("promptTokenCount", u.get("prompt_token_count")))
    cached = _as_int(u.get("cachedContentTokenCount", u.get("cached_content_token_count")))
    tools = _as_int(u.get("toolUsePromptTokenCount", u.get("tool_use_prompt_token_count")))
    candidates = _as_int(u.get("candidatesTokenCount", u.get("candidates_token_count")))
    thoughts = _as_int(u.get("thoughtsTokenCount", u.get("thoughts_token_count")))
    return UsageRecord(
        input_tokens=max(0, prompt - cached) + tools,
        output_tokens=candidates + thoughts,
        cache_read_tokens=cached,
        cache_creation_tokens=0,
        reasoning_tokens=thoughts,
    )


# Only accumulate known counters. An empty usage container, or metadata such
# as a service tier, is not evidence that the provider billed zero tokens.
_WRITE_TTLS = {"ttl_30m_tokens": None, "ttl_12h_tokens": None}
_INPUT_DETAILS = {"cached_tokens": None, "cache_write_tokens": None,
                  "cache_write_tokens_details": _WRITE_TTLS}
_OUTPUT_DETAILS = {"reasoning_tokens": None}
_ANTHROPIC_COUNTERS = {
    "input_tokens": None, "output_tokens": None, "cache_read_input_tokens": None,
    "cache_creation_input_tokens": None,
    "cache_creation": {"ephemeral_5m_input_tokens": None, "ephemeral_1h_input_tokens": None},
}
_OPENAI_COUNTERS = {
    "input_tokens": None, "output_tokens": None, "prompt_tokens": None, "completion_tokens": None,
    "cached_input_tokens": None, "prompt_cache_hit_tokens": None, "reasoning_output_tokens": None,
    "cache_read_input_tokens": None, "cache_creation_input_tokens": None,
    "input_tokens_details": _INPUT_DETAILS, "prompt_tokens_details": _INPUT_DETAILS,
    "output_tokens_details": _OUTPUT_DETAILS, "completion_tokens_details": _OUTPUT_DETAILS,
}
_GOOGLE_ALIASES = {
    "prompt_token_count": "promptTokenCount", "cached_content_token_count": "cachedContentTokenCount",
    "tool_use_prompt_token_count": "toolUsePromptTokenCount", "candidates_token_count": "candidatesTokenCount",
    "thoughts_token_count": "thoughtsTokenCount",
}
_GOOGLE_COUNTERS = dict.fromkeys(_GOOGLE_ALIASES.values())


def _merge_counters(previous, incoming, schema):
    merged = previous.copy()
    for key, child in schema.items():
        if key not in incoming:
            continue
        value = incoming[key]
        if child is None:
            if type(value) is not int or value < 0:
                raise ValueError(f"invalid usage counter {key}")
            merged[key] = max(previous.get(key, 0), value)
        elif value is not None:
            if not isinstance(value, Mapping):
                raise ValueError(f"invalid usage details {key}")
            nested = _merge_counters(previous.get(key, {}), value, child)
            if nested:
                merged[key] = nested
    return merged


class _UsageSnapshots:
    """Merge cumulative provider counters before splitting inclusive totals."""

    def __init__(self, provider):
        self.provider = provider
        self.counters = {}
        self.usage = UsageRecord()

    def add(self, obj) -> bool:
        raw = _unwrap_usage(obj, "message" if self.provider == Provider.ANTHROPIC else "response")
        if self.provider == Provider.GOOGLE:
            raw = {_GOOGLE_ALIASES.get(k, k): v for k, v in raw.items()}
            schema = _GOOGLE_COUNTERS
        elif self.provider == Provider.ANTHROPIC:
            schema = _ANTHROPIC_COUNTERS
        else:
            schema = _OPENAI_COUNTERS
        if raw.keys().isdisjoint(schema):
            return False
        merged = _merge_counters(self.counters, raw, schema)
        if not merged:
            return False
        if self.provider == Provider.OPENAI:
            # Test subsets against this frame's own totals when present, even
            # if an earlier snapshot reported a larger cumulative number.
            if self.counters and raw.keys() & {"prompt_tokens_details", "input_tokens_details",
                                               "completion_tokens_details", "output_tokens_details"}:
                _openai_usage({**self.counters, **raw})
            usage = _openai_usage(merged)
            if usage.is_empty and merged.keys().isdisjoint((
                    "prompt_tokens", "input_tokens", "completion_tokens", "output_tokens")):
                return False
        else:
            usage = extract_usage(self.provider, merged)
        for key in ("total_tokens", "totalTokenCount", "total_token_count"):
            if key in raw and (type(raw[key]) is not int or raw[key] != usage.total_tokens):
                raise ValueError(f"inconsistent {key}")
        self.counters, self.usage = merged, usage
        return True


def extract_usage(provider: Provider | str, data: Mapping[str, Any] | None) -> UsageRecord:
    """Dispatch to the right extractor for ``provider``.

    For ``Provider.UNKNOWN`` the payload shape is sniffed.
    """
    p = Provider(provider) if not isinstance(provider, Provider) else provider
    if p is Provider.ANTHROPIC:
        return extract_usage_from_anthropic(data)
    if p is Provider.OPENAI:
        return extract_usage_from_openai(data)
    if p is Provider.GOOGLE:
        return extract_usage_from_google(data)
    u = _unwrap_usage(data, "message", "response")
    if "promptTokenCount" in u or "prompt_token_count" in u:
        return extract_usage_from_google(data)
    if "prompt_tokens" in u or "input_tokens_details" in u or "cached_input_tokens" in u:
        return extract_usage_from_openai(data)
    return extract_usage_from_anthropic(data)


# --------------------------------------------------------------------------- #
# Cost
# --------------------------------------------------------------------------- #


@dataclass
class CostBreakdown:
    """USD cost of one request (already multiplied by ``multiplier``).

    ``cache_savings`` is NET savings vs. a hypothetical no-cache world where
    every prompt token is billed at the base input rate::

        cache_read_tokens * (input - cache_read) - cache_creation_tokens * (cache_write - input)

    It is negative when cache-write premiums exceed read discounts (e.g. a
    cache avalanche). ``fallback`` is True when the model was unknown and a
    default rate was used.
    """

    input_cost: float = 0.0
    output_cost: float = 0.0
    cache_read_cost: float = 0.0
    cache_write_cost: float = 0.0
    total_cost: float = 0.0
    cache_savings: float = 0.0
    pricing_model: str = ""
    multiplier: float = 1.0
    fallback: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_cost": self.input_cost,
            "output_cost": self.output_cost,
            "cache_read_cost": self.cache_read_cost,
            "cache_write_cost": self.cache_write_cost,
            "total_cost": self.total_cost,
            "cache_savings": self.cache_savings,
            "pricing_model": self.pricing_model,
            "multiplier": self.multiplier,
            "fallback": self.fallback,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "CostBreakdown":
        data = data or {}
        return cls(
            input_cost=_as_float(data.get("input_cost")),
            output_cost=_as_float(data.get("output_cost")),
            cache_read_cost=_as_float(data.get("cache_read_cost")),
            cache_write_cost=_as_float(data.get("cache_write_cost")),
            total_cost=_as_float(data.get("total_cost")),
            cache_savings=_as_float(data.get("cache_savings")),
            pricing_model=str(data.get("pricing_model") or ""),
            multiplier=_as_float(data.get("multiplier"), 1.0),
            fallback=bool(data.get("fallback", False)),
        )


# --------------------------------------------------------------------------- #
# Alerts & events
# --------------------------------------------------------------------------- #

#: Alert kinds emitted by the core engine.
ALERT_CACHE_AVALANCHE = "cache_avalanche"
ALERT_LOOP_DETECTED = "loop_detected"
ALERT_BUDGET_WARNING = "budget_warning"
ALERT_FUSE_TRIPPED = "fuse_tripped"

SEVERITY_INFO = "info"
SEVERITY_WARNING = "warning"
SEVERITY_CRITICAL = "critical"


@dataclass
class AlertEvent:
    """A notable condition detected by the engine.

    ``kind`` is one of ``cache_avalanche``, ``loop_detected``,
    ``budget_warning``, ``fuse_tripped`` (free-form strings are tolerated).
    ``severity`` is ``info`` | ``warning`` | ``critical``.
    """

    kind: str
    severity: str = SEVERITY_WARNING
    message: str = ""
    timestamp: float = 0.0
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "severity": self.severity,
            "message": self.message,
            "timestamp": self.timestamp,
            "details": dict(self.details),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AlertEvent":
        return cls(
            kind=str(data.get("kind", "")),
            severity=str(data.get("severity", SEVERITY_WARNING)),
            message=str(data.get("message", "")),
            timestamp=_as_float(data.get("timestamp")),
            details=dict(data.get("details") or {}),
        )


@dataclass
class RequestEvent:
    """One upstream or blocked request observed by the ledger.

    ``source`` is ``"proxy"`` | ``"watcher"`` | ``"hook"`` (free-form).
    ``tool_calls`` is a list of normalized tool-call signatures
    (see ``fusetap.detector.normalize_tool_calls``) found in the *response*.
    ``block_reason`` is a ``FuseReason`` value string when ``blocked``.
    """

    request_id: str = ""
    metering_status: str = "COMPLETE"
    termination: str = ""
    tool_call_id: str = ""
    tool_phase: str = ""
    logical_id: str = ""
    agent_key: str = ""
    timestamp: float = 0.0
    session_id: str = ""
    source: str = "proxy"
    provider: Provider = Provider.UNKNOWN
    model: str = ""
    endpoint: str = ""
    status_code: int = 200
    streaming: bool = False
    latency_ms: float = 0.0
    usage: UsageRecord = field(default_factory=UsageRecord)
    cost: CostBreakdown = field(default_factory=CostBreakdown)
    request_fingerprint: str = ""
    tool_calls: list[str] = field(default_factory=list)
    error_signature: str | None = None
    blocked: bool = False
    block_reason: str | None = None
    estimated_saved_usd: float = 0.0
    alerts: list[AlertEvent] = field(default_factory=list)
    prefix_diff: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "prefix_diff": dict(self.prefix_diff),
            "request_id": self.request_id,
            "metering_status": self.metering_status,
            "termination": self.termination,
            "tool_call_id": self.tool_call_id,
            "tool_phase": self.tool_phase,
            "logical_id": self.logical_id,
            "agent_key": self.agent_key,
            "timestamp": self.timestamp,
            "session_id": self.session_id,
            "source": self.source,
            "provider": Provider(self.provider).value,
            "model": self.model,
            "endpoint": self.endpoint,
            "status_code": self.status_code,
            "streaming": self.streaming,
            "latency_ms": self.latency_ms,
            "usage": self.usage.to_dict(),
            "cost": self.cost.to_dict(),
            "request_fingerprint": self.request_fingerprint,
            "tool_calls": list(self.tool_calls),
            "error_signature": self.error_signature,
            "blocked": self.blocked,
            "block_reason": (
                self.block_reason.value
                if isinstance(self.block_reason, FuseReason)
                else self.block_reason
            ),
            "estimated_saved_usd": self.estimated_saved_usd,
            "alerts": [a.to_dict() for a in self.alerts],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RequestEvent":
        block_reason = data.get("block_reason")
        usage = UsageRecord.from_dict(data.get("usage"))
        # A late cache split transfers previously counted input to reads or
        # writes. Only logical deltas can contain this signed component.
        if data.get("logical_id") and data.get("usage"):
            delta = data["usage"].get("input_tokens")
            if type(delta) is int and -usage.total_prompt_tokens <= delta < 0:
                usage.input_tokens = delta
        return cls(
            prefix_diff=dict(data.get("prefix_diff", {})),
            request_id=data.get("request_id", ""),
            metering_status=data.get("metering_status", "COMPLETE"),
            termination=data.get("termination", ""),
            tool_call_id=data.get("tool_call_id", ""),
            tool_phase=data.get("tool_phase", ""),
            logical_id=data.get("logical_id", ""),
            agent_key=data.get("agent_key", ""),
            timestamp=_as_float(data.get("timestamp")),
            session_id=str(data.get("session_id", "")),
            source=str(data.get("source", "proxy")),
            provider=Provider(data.get("provider", "unknown")),
            model=str(data.get("model", "") or ""),
            endpoint=str(data.get("endpoint", "") or ""),
            status_code=_as_int(data.get("status_code", 200)),
            streaming=bool(data.get("streaming", False)),
            latency_ms=_as_float(data.get("latency_ms")),
            usage=usage,
            cost=CostBreakdown.from_dict(data.get("cost")),
            request_fingerprint=str(data.get("request_fingerprint", "") or ""),
            tool_calls=[str(t) for t in (data.get("tool_calls") or [])],
            error_signature=data.get("error_signature") or None,
            blocked=bool(data.get("blocked", False)),
            block_reason=str(block_reason) if block_reason else None,
            estimated_saved_usd=_as_float(data.get("estimated_saved_usd")),
            alerts=[AlertEvent.from_dict(a) for a in (data.get("alerts") or [])],
        )


# --------------------------------------------------------------------------- #
# Fuse configuration / state / decision
# --------------------------------------------------------------------------- #


@dataclass
class FuseConfig:
    """Circuit-breaker thresholds.

    * ``max_cost`` — session budget in USD (``<= 0`` disables the budget fuse).
    * ``max_rate_per_min`` — USD per minute burn-rate cap (``<= 0`` disables).
      The cap over the sliding window is ``max_rate_per_min * rate_window_sec / 60``
      and requires at least 2 requests inside the window to trip.
    * ``max_loop`` — consecutive identical fingerprints / tool-call signatures /
      error signatures that count as a loop (``<= 0`` disables; min effective 2).
    * ``cache_avalanche_*`` / ``cache_rebuild_streak`` — see
      ``fusetap.detector.CacheAvalancheDetector``.
    * ``warn_only`` — never block; still record alerts and mark the state.
    * ``trip_on_cache_avalanche`` — make a cache avalanche trip the fuse
      (by default it only raises an alert).
    * ``budget_warn_ratio`` — emit one ``budget_warning`` alert when spend
      crosses this fraction of ``max_cost`` (``<= 0`` disables).
    """

    max_cost: float = 5.0
    max_rate_per_min: float = 1.0
    rate_window_sec: float = 60.0
    max_loop: int = 3
    cache_avalanche_drop_ratio: float = 0.5
    cache_avalanche_min_prev_ratio: float = 0.5
    cache_avalanche_min_tokens: int = 2000
    cache_rebuild_streak: int = 2
    warn_only: bool = False
    trip_on_cache_avalanche: bool = False
    budget_warn_ratio: float = 0.8

    def to_dict(self) -> dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "FuseConfig":
        return cls(**_known_kwargs(cls, data or {}))


@dataclass
class FuseState:
    """Persisted fuse state for one session.

    ``blocked_count``, ``estimated_stop_loss_usd`` and ``total_cost_usd`` are
    cumulative and survive resets. ``last_reset_at`` marks the point after
    which detector history / burn-rate window are rebuilt on rehydration.
    """

    session_id: str
    tripped: bool = False
    reason: FuseReason | None = None
    message: str | None = None
    tripped_at: float | None = None
    warn_only: bool = False
    total_cost_usd: float = 0.0
    blocked_count: int = 0
    estimated_stop_loss_usd: float = 0.0
    reset_count: int = 0
    last_reset_at: float | None = None
    in_flight_usd: float = 0.0
    unsettled_risk_usd: float = 0.0
    capability: str = "OBSERVING"
    cache_cause: str = ""
    updated_at: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "in_flight_usd": self.in_flight_usd,
            "unsettled_risk_usd": self.unsettled_risk_usd,
            "capability": self.capability,
            "cache_cause": self.cache_cause,
            "session_id": self.session_id,
            "tripped": self.tripped,
            "reason": self.reason.value if isinstance(self.reason, FuseReason) else self.reason,
            "message": self.message,
            "tripped_at": self.tripped_at,
            "warn_only": self.warn_only,
            "total_cost_usd": self.total_cost_usd,
            "blocked_count": self.blocked_count,
            "estimated_stop_loss_usd": self.estimated_stop_loss_usd,
            "reset_count": self.reset_count,
            "last_reset_at": self.last_reset_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "FuseState":
        # A journal without any fuse projection supplies {}. A supplied state
        # must carry its latch and reset metadata explicitly (also used by RPC).
        if not isinstance(data, Mapping):
            raise ValueError("expected a fuse state object")
        if not data:
            return cls(session_id="")
        tripped_at = data.get("tripped_at")
        last_reset_at = data.get("last_reset_at")
        count = data.get("reset_count")
        if (not isinstance(data.get("session_id"), str) or type(data.get("tripped")) is not bool
                or type(count) is not int or count < 0 or "last_reset_at" not in data
                or (last_reset_at is None) != (count == 0)
                or (last_reset_at is not None and (type(last_reset_at) not in (float, int)
                                                   or not 0 <= last_reset_at < math.inf))):
            raise ValueError("invalid fuse latch or reset metadata")
        updated_at = data.get("updated_at")
        return cls(
            in_flight_usd=data.get("in_flight_usd", 0.0),
            unsettled_risk_usd=data.get("unsettled_risk_usd", 0.0),
            capability=data.get("capability", "OBSERVING"),
            cache_cause=data.get("cache_cause", ""),
            session_id=data["session_id"],
            tripped=data["tripped"],
            reason=_reason_or_none(data.get("reason")),
            message=data.get("message"),
            tripped_at=_as_float(tripped_at) if tripped_at is not None else None,
            warn_only=bool(data.get("warn_only", False)),
            total_cost_usd=_as_float(data.get("total_cost_usd")),
            blocked_count=_as_int(data.get("blocked_count")),
            estimated_stop_loss_usd=_as_float(data.get("estimated_stop_loss_usd")),
            reset_count=count,
            last_reset_at=last_reset_at,
            updated_at=_as_float(updated_at) if updated_at is not None else None,
        )


@dataclass
class BreakerDecision:
    """Result of a breaker check.

    ``allowed`` — whether the request may proceed (always True in warn-only).
    ``tripped`` — whether the fuse is (or would be, in warn-only) open.
    """

    allowed: bool
    tripped: bool
    reason: FuseReason | None = None
    message: str | None = None
    alerts: list[AlertEvent] = field(default_factory=list)
    state: FuseState | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "allowed": self.allowed,
            "tripped": self.tripped,
            "reason": self.reason.value if isinstance(self.reason, FuseReason) else self.reason,
            "message": self.message,
            "alerts": [a.to_dict() for a in self.alerts],
            "state": self.state.to_dict() if self.state is not None else None,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "BreakerDecision":
        state = data.get("state")
        return cls(
            allowed=bool(data.get("allowed", True)),
            tripped=bool(data.get("tripped", False)),
            reason=_reason_or_none(data.get("reason")),
            message=data.get("message"),
            alerts=[AlertEvent.from_dict(a) for a in (data.get("alerts") or [])],
            state=FuseState.from_dict(state) if isinstance(state, Mapping) else None,
        )


# --------------------------------------------------------------------------- #
# Session summary
# --------------------------------------------------------------------------- #


WASTED_USD_BASIS = "lower_bound_excluding_cache_write_premium"


@dataclass
class SessionSummary:
    """Aggregate view of a session, produced by ``ledger.summarize_session``.

    * request_count counts completed successful model events; ``blocked_count`` blocked ones.
    * ``cache_hit_rate`` = cache_read / (input + cache_read + cache_creation).
    * ``cache_savings_usd`` = sum of per-event NET ``cost.cache_savings``.
    * ``cache_avalanche_count`` = number of events carrying >= 1 ``cache_avalanche`` alert.
    * ``model_breakdown`` = ``{model: {"requests", "cost_usd", "input_tokens",
      "output_tokens", "cache_read_tokens", "cache_creation_tokens", "cache_savings_usd"}}``.
    * ``top_turns`` = up to 5 most expensive events as dicts with keys
      ``index, timestamp, model, cost_usd, input_tokens, output_tokens,
      cache_read_tokens, cache_creation_tokens, cache_hit_rate, alerts``
      (``alerts`` = list of alert kinds).
    """

    session_id: str
    started_at: float | None = None
    ended_at: float | None = None
    duration_sec: float = 0.0
    request_count: int = 0
    blocked_count: int = 0
    total_cost_usd: float = 0.0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cache_read_tokens: int = 0
    total_cache_creation_tokens: int = 0
    cache_hit_rate: float = 0.0
    cache_savings_usd: float = 0.0
    cache_avalanche_count: int = 0
    estimated_stop_loss_usd: float = 0.0
    model_breakdown: dict[str, dict[str, Any]] = field(default_factory=dict)
    top_turns: list[dict[str, Any]] = field(default_factory=list)
    alerts: list[AlertEvent] = field(default_factory=list)
    fuse_state: FuseState | None = None
    counts: dict[str, int] = field(default_factory=dict)
    prefix_diffs: list[dict[str, Any]] = field(default_factory=list)
    wasted_tokens: int = 0
    wasted_usd: float = 0.0
    storage: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "counts": self.counts,
            "prefix_diffs": [dict(diff) for diff in self.prefix_diffs],
            "wasted_tokens": self.wasted_tokens,
            "wasted_usd": self.wasted_usd,
            "wasted_usd_basis": WASTED_USD_BASIS,
            "storage": dict(self.storage),
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "duration_sec": self.duration_sec,
            "request_count": self.request_count,
            "blocked_count": self.blocked_count,
            "total_cost_usd": self.total_cost_usd,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_cache_read_tokens": self.total_cache_read_tokens,
            "total_cache_creation_tokens": self.total_cache_creation_tokens,
            "cache_hit_rate": self.cache_hit_rate,
            "cache_savings_usd": self.cache_savings_usd,
            "cache_avalanche_count": self.cache_avalanche_count,
            "estimated_stop_loss_usd": self.estimated_stop_loss_usd,
            "model_breakdown": {k: dict(v) for k, v in self.model_breakdown.items()},
            "top_turns": [dict(t) for t in self.top_turns],
            "alerts": [a.to_dict() for a in self.alerts],
            "fuse_state": self.fuse_state.to_dict() if self.fuse_state is not None else None,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SessionSummary":
        fs = data.get("fuse_state")
        started = data.get("started_at")
        ended = data.get("ended_at")
        return cls(
            session_id=str(data.get("session_id", "")),
            counts=dict(data.get("counts", {})),
            prefix_diffs=[dict(diff) for diff in data.get("prefix_diffs", [])],
            wasted_tokens=_as_int(data.get("wasted_tokens")),
            wasted_usd=_as_float(data.get("wasted_usd")),
            storage=dict(data.get("storage", {})),
            started_at=_as_float(started) if started is not None else None,
            ended_at=_as_float(ended) if ended is not None else None,
            duration_sec=_as_float(data.get("duration_sec")),
            request_count=_as_int(data.get("request_count")),
            blocked_count=_as_int(data.get("blocked_count")),
            total_cost_usd=_as_float(data.get("total_cost_usd")),
            total_input_tokens=_as_int(data.get("total_input_tokens")),
            total_output_tokens=_as_int(data.get("total_output_tokens")),
            total_cache_read_tokens=_as_int(data.get("total_cache_read_tokens")),
            total_cache_creation_tokens=_as_int(data.get("total_cache_creation_tokens")),
            cache_hit_rate=_as_float(data.get("cache_hit_rate")),
            cache_savings_usd=_as_float(data.get("cache_savings_usd")),
            cache_avalanche_count=_as_int(data.get("cache_avalanche_count")),
            estimated_stop_loss_usd=_as_float(data.get("estimated_stop_loss_usd")),
            model_breakdown={k: dict(v) for k, v in (data.get("model_breakdown") or {}).items()},
            top_turns=[dict(t) for t in (data.get("top_turns") or [])],
            alerts=[AlertEvent.from_dict(a) for a in (data.get("alerts") or [])],
            fuse_state=FuseState.from_dict(fs) if isinstance(fs, Mapping) else None,
        )


__all__ = [
    "Provider",
    "FuseReason",
    "UsageRecord",
    "CostBreakdown",
    "AlertEvent",
    "RequestEvent",
    "FuseConfig",
    "FuseState",
    "BreakerDecision",
    "SessionSummary",
    "extract_usage",
    "extract_usage_from_anthropic",
    "extract_usage_from_openai",
    "extract_usage_from_google",
    "ALERT_CACHE_AVALANCHE",
    "ALERT_LOOP_DETECTED",
    "ALERT_BUDGET_WARNING",
    "ALERT_FUSE_TRIPPED",
    "SEVERITY_INFO",
    "SEVERITY_WARNING",
    "SEVERITY_CRITICAL",
]
