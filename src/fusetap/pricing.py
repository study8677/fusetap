"""Model pricing for FuseTap.

All prices are USD per 1M tokens with four rates: ``input`` (uncached),
``output``, ``cache_read`` and ``cache_write`` (cache creation).

Override precedence (lowest -> highest)::

    built-in table
      < pricing file   (FUSETAP_PRICING_FILE, else ~/.fusetap/pricing.json
                        — or $FUSETAP_HOME/pricing.json)
      < FUSETAP_PRICING_JSON (inline JSON, same schema)
      < PricingEngine(overrides=...)

Override JSON schema (every key optional)::

    {
      "multiplier": 1.5,                    # global relay multiplier
      "default": {"input": 3, "output": 15},  # fallback rate for unknown models
      "models": {
        "my-custom-model": {"input": 1, "output": 2, "cache_read": 0.1,
                            "cache_write": 1.25, "multiplier": 2.0},
        "claude-sonnet-4-5": {"multiplier": 0.3}   # partial = merge onto built-in
      }
    }

Top-level keys that look like model entries (dicts with any of the rate keys
or ``multiplier``) are also accepted without the ``models`` wrapper.

Global multiplier precedence: ``FUSETAP_PRICE_MULTIPLIER`` env >
``PricingEngine(multiplier=...)`` > inline JSON > file > 1.0. A per-model
``multiplier`` overrides the global one for that model.
"""

from __future__ import annotations

import json
import os
import re
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping

from .ledger import NANO
from .models import CostBreakdown, Provider, UsageRecord

PER_MILLION = 1_000_000.0
RATE_KEYS = ("input", "output", "cache_read", "cache_write")


@dataclass(frozen=True)
class ModelPricing:
    """USD per 1M tokens. ``multiplier`` None means "use the global multiplier"."""

    input: float
    output: float
    cache_read: float
    cache_write: float
    multiplier: float | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "input": self.input,
            "output": self.output,
            "cache_read": self.cache_read,
            "cache_write": self.cache_write,
        }
        if self.multiplier is not None:
            d["multiplier"] = self.multiplier
        return d


def _p(inp: float, out: float, cr: float, cw: float) -> ModelPricing:
    return ModelPricing(input=inp, output=out, cache_read=cr, cache_write=cw)


# --------------------------------------------------------------------------- #
# Built-in table. Keys are written human-style; they are normalized at load
# time (dots -> dashes, lowercase) so "gpt-4.1" and "gpt-4-1" both match.
# Anthropic cache_write = 5-minute TTL write (1.25x input).
# OpenAI write lifetime premiums are applied to their explicit token subsets.
# --------------------------------------------------------------------------- #

BUILTIN_PRICING: dict[str, ModelPricing] = {
    # ---- Anthropic ----
    "claude-opus-4-7": _p(5.00, 25.00, 0.50, 6.25),
    "claude-opus-4-6": _p(5.00, 25.00, 0.50, 6.25),
    "claude-opus-4-5": _p(5.00, 25.00, 0.50, 6.25),
    "claude-opus-4-1": _p(15.00, 75.00, 1.50, 18.75),
    "claude-opus-4": _p(15.00, 75.00, 1.50, 18.75),
    "claude-sonnet-4-6": _p(3.00, 15.00, 0.30, 3.75),
    "claude-sonnet-4-5": _p(3.00, 15.00, 0.30, 3.75),
    "claude-sonnet-4": _p(3.00, 15.00, 0.30, 3.75),
    "claude-3-7-sonnet": _p(3.00, 15.00, 0.30, 3.75),
    "claude-3-5-sonnet": _p(3.00, 15.00, 0.30, 3.75),
    "claude-haiku-4-5": _p(1.00, 5.00, 0.10, 1.25),
    "claude-3-5-haiku": _p(0.80, 4.00, 0.08, 1.00),
    "claude-3-haiku": _p(0.25, 1.25, 0.03, 0.30),
    "claude-3-opus": _p(15.00, 75.00, 1.50, 18.75),
    # ---- OpenAI ----
    "gpt-5": _p(1.25, 10.00, 0.125, 1.25),
    "gpt-5-mini": _p(0.25, 2.00, 0.025, 0.25),
    "gpt-5-nano": _p(0.05, 0.40, 0.005, 0.05),
    "gpt-5-codex": _p(1.25, 10.00, 0.125, 1.25),
    "gpt-5-codex-mini": _p(0.25, 2.00, 0.025, 0.25),
    "gpt-5.1": _p(1.25, 10.00, 0.125, 1.25),
    "gpt-5.1-codex": _p(1.25, 10.00, 0.125, 1.25),
    "gpt-5.1-codex-mini": _p(0.25, 2.00, 0.025, 0.25),
    "gpt-5.2": _p(1.75, 14.00, 0.175, 1.75),
    "gpt-5.4": _p(2.50, 15.00, 0.25, 2.50),
    "gpt-4.1": _p(2.00, 8.00, 0.50, 2.00),
    "gpt-4.1-mini": _p(0.40, 1.60, 0.10, 0.40),
    "gpt-4.1-nano": _p(0.10, 0.40, 0.025, 0.10),
    "gpt-4o": _p(2.50, 10.00, 1.25, 2.50),
    "gpt-4o-mini": _p(0.15, 0.60, 0.075, 0.15),
    "o1-mini": _p(1.10, 4.40, 0.55, 1.10),
    "o1": _p(15.00, 60.00, 7.50, 15.00),
    "o3": _p(2.00, 8.00, 0.50, 2.00),
    "o3-pro": _p(20.00, 80.00, 20.00, 20.00),
    "o3-mini": _p(1.10, 4.40, 0.55, 1.10),
    "o4-mini": _p(1.10, 4.40, 0.275, 1.10),
    "codex-mini-latest": _p(1.50, 6.00, 0.375, 1.50),
    # ---- Google ----
    "gemini-3-pro": _p(2.00, 12.00, 0.20, 2.00),
    "gemini-3-flash": _p(0.50, 3.00, 0.05, 0.50),
    "gemini-2.5-pro": _p(1.25, 10.00, 0.125, 1.25),
    "gemini-2.5-flash": _p(0.30, 2.50, 0.03, 0.30),
    "gemini-2.5-flash-lite": _p(0.10, 0.40, 0.01, 0.10),
    "gemini-2.0-flash": _p(0.10, 0.40, 0.025, 0.10),
    "gemini-2.0-flash-lite": _p(0.075, 0.30, 0.01875, 0.075),
}

#: Key used for the ultimate fallback rate (Sonnet-class pricing).
DEFAULT_PRICING_KEY = "claude-sonnet-4-5"
DEFAULT_PRICING: ModelPricing = BUILTIN_PRICING[DEFAULT_PRICING_KEY]

#: Keyword-based family fallbacks for unknown-but-recognizable model names.
#: Checked in order; first match wins.
_FAMILY_FALLBACKS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("opus",), "claude-opus-4-6"),
    (("haiku",), "claude-haiku-4-5"),
    (("sonnet",), "claude-sonnet-4-5"),
    (("claude",), "claude-sonnet-4-5"),
    (("gemini", "flash-lite"), "gemini-2-5-flash-lite"),
    (("gemini", "flash"), "gemini-2-5-flash"),
    (("gemini", "pro"), "gemini-2-5-pro"),
    (("gemini",), "gemini-2-5-flash"),
    (("codex", "mini"), "gpt-5-codex-mini"),
    (("codex",), "gpt-5-codex"),
    (("gpt", "nano"), "gpt-5-nano"),
    (("gpt", "mini"), "gpt-5-mini"),
    (("gpt",), "gpt-5"),
)

_DATE_SUFFIX_RES = (
    re.compile(r"-\d{8}$"),  # -20250514
    re.compile(r"-\d{4}-\d{2}-\d{2}$"),  # -2024-08-06
    re.compile(r"-v\d+:\d+$"),  # bedrock -v1:0
    re.compile(r"-latest$"),
)
_BEDROCK_PREFIX_RE = re.compile(r"^(?:[a-z]{2}\.)?(?:anthropic|openai|google|meta|amazon)\.")


def normalize_model_name(model: str | None) -> str:
    """Canonicalize a model identifier for table lookup.

    * lowercase, trim whitespace
    * strip routing prefixes: ``anthropic/``, ``openrouter/openai/``, ``models/``
    * strip Bedrock prefixes (``us.anthropic.``) and ``-v1:0`` suffixes
    * strip Vertex ``@20250929`` and Claude Code ``[1m]`` suffixes, ``ft:`` prefixes
    * convert dots to dashes (``claude-sonnet-4.5`` -> ``claude-sonnet-4-5``)
    * strip date suffixes (``-20250514``, ``-2024-08-06``) and ``-latest``

    >>> normalize_model_name("anthropic/claude-sonnet-4-20250514")
    'claude-sonnet-4'
    """
    if not model:
        return ""
    name = str(model).strip().lower()
    if name.startswith("ft:"):
        name = name[3:].split(":", 1)[0]
    name = name.rsplit("/", 1)[-1]
    name = re.sub(r"\[.*?\]$", "", name)
    name = name.split("@", 1)[0]
    name = _BEDROCK_PREFIX_RE.sub("", name)
    # keep anything before an Ollama-style ":tag" except bedrock ":0" (handled below)
    if ":" in name and not re.search(r"-v\d+:\d+$", name):
        name = name.split(":", 1)[0]
    name = name.replace(".", "-").replace("_", "-")
    changed = True
    while changed:
        changed = False
        for rx in _DATE_SUFFIX_RES:
            new = rx.sub("", name)
            if new != name:
                name, changed = new, True
    return name.strip("-")


def infer_provider(model: str | None = "", endpoint: str | None = "") -> Provider:
    """Best-effort provider detection from a model name and/or endpoint path."""
    ep = (endpoint or "").lower()
    if "/messages" in ep and "/chat/" not in ep:
        return Provider.ANTHROPIC
    if "/chat/completions" in ep or "/responses" in ep or ep.rstrip("/").endswith("/completions"):
        return Provider.OPENAI
    if "generatecontent" in ep or "/v1beta/" in ep:
        return Provider.GOOGLE
    m = normalize_model_name(model)
    if not m:
        return Provider.UNKNOWN
    if m.startswith("claude") or any(k in m for k in ("opus", "sonnet", "haiku")):
        return Provider.ANTHROPIC
    if m.startswith("gemini") or m.startswith("gemma"):
        return Provider.GOOGLE
    if m.startswith(("gpt", "chatgpt", "codex")) or re.match(r"^o\d", m):
        return Provider.OPENAI
    return Provider.UNKNOWN


def _price_number(value: Any, key: str) -> float:
    try:
        number = float(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"invalid pricing {key}") from exc
    if isinstance(value, bool) or not math.isfinite(number) or number < 0:
        raise ValueError(f"invalid pricing {key}")
    if key == "multiplier" and number == 0:
        raise ValueError("pricing multiplier must be positive")
    return number


def _validate_tokens(*counts: int) -> None:
    if any(type(n) is not int or not 0 <= n < 2**63 for n in counts):
        raise ValueError("token counts must be nonnegative 64-bit integers")


def _parse_pricing_entry(entry: Mapping[str, Any], base: ModelPricing | None) -> ModelPricing | None:
    """Build a ``ModelPricing`` from an override entry, merging onto ``base``."""
    def num(key: str) -> float | None:
        v = entry.get(key)
        return None if v is None else _price_number(v, key)

    inp, out, cr, cw, mult = (num(k) for k in (*RATE_KEYS, "multiplier"))
    if base is None:
        if inp is None and out is None:
            if mult is None:
                return None
            base = DEFAULT_PRICING  # multiplier-only entry for an unknown model
        else:
            inp = inp if inp is not None else 0.0
            out = out if out is not None else 0.0
            base = ModelPricing(
                input=inp,
                output=out,
                cache_read=cr if cr is not None else inp * 0.1,
                cache_write=cw if cw is not None else inp,
            )
    return ModelPricing(
        input=inp if inp is not None else base.input,
        output=out if out is not None else base.output,
        cache_read=cr if cr is not None else base.cache_read,
        cache_write=cw if cw is not None else base.cache_write,
        multiplier=mult if mult is not None else base.multiplier,
    )


def _looks_like_entry(v: Any) -> bool:
    return isinstance(v, Mapping) and any(k in v for k in (*RATE_KEYS, "multiplier"))


def default_pricing_file() -> Path:
    """Path of the pricing override file (may not exist)."""
    env = os.environ.get("FUSETAP_PRICING_FILE")
    if env:
        return Path(env).expanduser()
    home = os.environ.get("FUSETAP_HOME")
    base = Path(home).expanduser() if home else Path.home() / ".fusetap"
    return base / "pricing.json"


class PricingEngine:
    """Resolves model names to prices and computes ``CostBreakdown``s.

    Args:
        overrides: dict in the override JSON schema (highest precedence).
        multiplier: global multiplier (overridden only by ``FUSETAP_PRICE_MULTIPLIER``).
        load_env: read ``FUSETAP_PRICING_FILE`` / ``~/.fusetap/pricing.json`` /
            ``FUSETAP_PRICING_JSON`` / ``FUSETAP_PRICE_MULTIPLIER``. Set False
            for fully deterministic behavior (tests).
        pricing_file: explicit override file path (implies loading it even
            when ``load_env`` is False).
    """

    def __init__(
        self,
        overrides: Mapping[str, Any] | None = None,
        multiplier: float | None = None,
        load_env: bool = True,
        pricing_file: str | Path | None = None,
    ) -> None:
        self.table: dict[str, ModelPricing] = {
            normalize_model_name(k): v for k, v in BUILTIN_PRICING.items()
        }
        self._long_context = {"gemini-2-5-pro": _p(2.50, 15.00, 0.25, 2.50)}
        self.default: ModelPricing = DEFAULT_PRICING
        self.multiplier: float = 1.0
        self.sources: list[str] = ["builtin"]
        self.errors: list[str] = []

        if pricing_file is not None or load_env:
            path = Path(pricing_file).expanduser() if pricing_file else default_pricing_file()
            if path.is_file():
                try:
                    self.apply_overrides(json.loads(path.read_text(encoding="utf-8")))
                    self.sources.append(str(path))
                except (OSError, ValueError) as exc:
                    self.errors.append(f"pricing file {path}: {exc}")
        if load_env:
            inline = os.environ.get("FUSETAP_PRICING_JSON")
            if inline:
                try:
                    self.apply_overrides(json.loads(inline))
                    self.sources.append("FUSETAP_PRICING_JSON")
                except ValueError as exc:
                    self.errors.append(f"FUSETAP_PRICING_JSON: {exc}")
        if overrides:
            self.apply_overrides(overrides)
            self.sources.append("overrides")
        if multiplier is not None:
            self.multiplier = _price_number(multiplier, "multiplier")
        if load_env:
            env_mult = os.environ.get("FUSETAP_PRICE_MULTIPLIER")
            if env_mult:
                try:
                    self.multiplier = float(env_mult)
                    self.sources.append("FUSETAP_PRICE_MULTIPLIER")
                except ValueError:
                    self.errors.append(f"FUSETAP_PRICE_MULTIPLIER: invalid float {env_mult!r}")

        _price_number(self.multiplier, "multiplier")

    def apply_overrides(self, data: Mapping[str, Any]) -> None:
        """Merge an override dict (see module docstring) into this engine."""
        if not isinstance(data, Mapping):
            raise ValueError("pricing overrides must be a JSON object")
        # Stage the complete change so an invalid later entry cannot leave
        # previously processed prices or multipliers installed.
        table, tiers = self.table.copy(), self._long_context.copy()
        multiplier, default_price = self.multiplier, self.default
        if data.get("multiplier") is not None:
            multiplier = _price_number(data["multiplier"], "multiplier")
        default = data.get("default")
        if isinstance(default, Mapping):
            parsed = _parse_pricing_entry(default, self.default)
            if parsed is not None:
                default_price = parsed
        entries: dict[str, Any] = {}
        models = data.get("models")
        if isinstance(models, Mapping):
            entries.update(models)
        for k, v in data.items():
            if k not in ("models", "default", "multiplier") and _looks_like_entry(v):
                entries[k] = v
        for raw_name, entry in entries.items():
            if not isinstance(entry, Mapping):
                continue
            key = normalize_model_name(raw_name)
            if not key:
                continue
            base = table.get(key)
            parsed = _parse_pricing_entry(entry, base)
            if parsed is not None:
                table[key] = parsed
                if key in tiers:
                    tiers[key] = _parse_pricing_entry(entry, tiers[key])
        self.table, self._long_context = table, tiers
        self.multiplier, self.default = multiplier, default_price

    def resolve(self, model: str | None) -> tuple[str, ModelPricing, bool]:
        """Return ``(pricing_key, pricing, is_fallback)`` for ``model``.

        Only exact normalized keys and recognized aliases are authoritative.
        Other versions and variants use family or default pricing estimates.
        """
        name = normalize_model_name(model)
        if name in self.table:
            return name, self.table[name], False
        if name in ("gemini-3-pro-preview", "gemini-3-flash-preview"):
            key = name.removesuffix("-preview")
            return key, self.table[key], False
        modifiers = {"mini", "nano", "flash", "pro", "lite"}
        specs = modifiers.intersection(name.split("-"))

        def compatible(key):
            return specs == modifiers.intersection(key.split("-"))

        for keywords, key in _FAMILY_FALLBACKS:
            if compatible(key) and name and all(k in name for k in keywords) and key in self.table:
                return key, self.table[key], True
        return "default", self.default, True

    def _rates(self, model: str | None, prompt_tokens: int) -> tuple[str, ModelPricing, bool]:
        key, price, fallback = self.resolve(model)
        if prompt_tokens > 200_000:
            price = self._long_context.get(key, price)
        return key, price, fallback

    def get_pricing(self, model: str | None, *, prompt_tokens: int = 0) -> ModelPricing:
        """Return rates for the entire request at the given prompt size."""
        _validate_tokens(prompt_tokens)
        return self._rates(model, prompt_tokens)[1]

    def effective_multiplier(self, model: str | None) -> float:
        """Per-model multiplier if set, else the global multiplier."""
        pricing = self.resolve(model)[1]
        return pricing.multiplier if pricing.multiplier is not None else self.multiplier

    def calculate(self, model: str | None, usage: UsageRecord) -> CostBreakdown:
        """Compute the USD ``CostBreakdown`` for ``usage`` on ``model``."""
        _validate_tokens(*usage.to_dict().values())
        key, p, fallback = self._rates(model, usage.total_prompt_tokens)
        m = p.multiplier if p.multiplier is not None else self.multiplier
        f = m / PER_MILLION
        input_cost = usage.input_tokens * p.input * f
        output_cost = usage.output_tokens * p.output * f
        cache_read_cost = usage.cache_read_tokens * p.cache_read * f
        hour = min(usage.cache_write_1h_tokens, usage.cache_creation_tokens)
        remaining = usage.cache_creation_tokens - hour
        short, long = usage.cache_write_30m_tokens, usage.cache_write_12h_tokens
        if short + long > remaining:
            raise ValueError("cache write lifetimes exceed total writes")
        cache_write_cost = ((remaining - short - long) * p.cache_write
                            + (hour * 2 + short * 1.25 + long * 2.5) * p.input) * f
        total = input_cost + output_cost + cache_read_cost + cache_write_cost
        savings = (
            usage.cache_read_tokens * (p.input - p.cache_read)
            + usage.cache_creation_tokens * p.input
        ) * f - cache_write_cost
        if not 0 <= total * NANO < 2**63 or not math.isfinite(savings):
            raise ValueError("invalid calculated cost")
        return CostBreakdown(
            input_cost=input_cost,
            output_cost=output_cost,
            cache_read_cost=cache_read_cost,
            cache_write_cost=cache_write_cost,
            # Model and turn totals must sum the same per-request amounts
            # that the ledger confirms. Preserve full precision on components.
            total_cost=round(total * NANO) / NANO,
            cache_savings=savings,
            pricing_model=key,
            multiplier=m,
            fallback=fallback,
        )

    def cache_miss_cost(self, model: str | None, tokens: int, *, prompt_tokens: int | None = None) -> float:
        """Lower bound at input minus cache-read rates, excluding cache-write premiums."""
        prompt = tokens if prompt_tokens is None else prompt_tokens
        _validate_tokens(tokens, prompt)
        _, price, fallback = self._rates(model, prompt)
        if fallback or tokens <= 0 or price.input <= price.cache_read:
            return 0.0
        cost = tokens * (price.input - price.cache_read) * self.effective_multiplier(model) / PER_MILLION
        if not math.isfinite(cost):
            raise ValueError("invalid cache miss cost")
        return cost

    def estimate_cost(
        self, model: str | None, input_tokens: int = 0, output_tokens: int = 0
    ) -> float:
        """Rough pre-request estimate assuming all input is uncached."""
        return self.calculate(
            model, UsageRecord(input_tokens=input_tokens, output_tokens=output_tokens)
        ).total_cost

    def with_multiplier(self, multiplier: float) -> "PricingEngine":
        """Return a shallow copy with a different global multiplier."""
        clone = PricingEngine.__new__(PricingEngine)
        clone.table = dict(self.table)
        clone._long_context = self._long_context.copy()
        clone.default = replace(self.default)
        clone.multiplier = _price_number(multiplier, "multiplier")
        clone.sources = [*self.sources, "with_multiplier"]
        clone.errors = list(self.errors)
        return clone


_default_engine: PricingEngine | None = None


def get_default_engine(reload: bool = False) -> PricingEngine:
    """Process-wide engine built from env/file overrides (cached)."""
    global _default_engine
    if _default_engine is None or reload:
        _default_engine = PricingEngine()
    return _default_engine


def calculate_cost(
    model: str | None, usage: UsageRecord, engine: PricingEngine | None = None
) -> CostBreakdown:
    """Compute cost of ``usage`` on ``model`` using ``engine`` (default engine if None)."""
    return (engine or get_default_engine()).calculate(model, usage)


__all__ = [
    "ModelPricing",
    "PricingEngine",
    "BUILTIN_PRICING",
    "DEFAULT_PRICING",
    "DEFAULT_PRICING_KEY",
    "normalize_model_name",
    "infer_provider",
    "default_pricing_file",
    "get_default_engine",
    "calculate_cost",
]
