"""Tests for FuseTap pricing engine, usage extractors, and core data models."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fusetap.models import (
    ALERT_CACHE_AVALANCHE,
    SEVERITY_WARNING,
    AlertEvent,
    BreakerDecision,
    CostBreakdown,
    FuseConfig,
    FuseReason,
    FuseState,
    Provider,
    RequestEvent,
    SessionSummary,
    UsageRecord,
    extract_usage,
    extract_usage_from_anthropic,
    extract_usage_from_google,
    extract_usage_from_openai,
)
from fusetap.pricing import (
    BUILTIN_PRICING,
    DEFAULT_PRICING,
    PricingEngine,
    calculate_cost,
    get_default_engine,
    infer_provider,
    normalize_model_name,
)


# --------------------------------------------------------------------------- #
# 1. Built-in pricing coverage & model normalization
# --------------------------------------------------------------------------- #


class TestBuiltinPricingAndNormalization:
    """Verify built-in rates across Anthropic, OpenAI, and Google families."""

    @pytest.mark.parametrize(
        ("raw_model", "expected_key", "expected_input", "expected_output", "expected_cr", "expected_cw"),
        [
            # Anthropic
            ("claude-opus-4-6", "claude-opus-4-6", 5.00, 25.00, 0.50, 6.25),
            ("claude-opus-4-20250514", "claude-opus-4", 15.00, 75.00, 1.50, 18.75),
            ("anthropic/claude-sonnet-4-5-20250929", "claude-sonnet-4-5", 3.00, 15.00, 0.30, 3.75),
            ("claude-3-7-sonnet-20250219", "claude-3-7-sonnet", 3.00, 15.00, 0.30, 3.75),
            ("claude-haiku-4-5-20251001", "claude-haiku-4-5", 1.00, 5.00, 0.10, 1.25),
            ("claude-3-5-haiku-latest", "claude-3-5-haiku", 0.80, 4.00, 0.08, 1.00),
            # OpenAI
            ("openai/gpt-5-2025-08-07", "gpt-5", 1.25, 10.00, 0.125, 1.25),
            ("gpt-5-codex", "gpt-5-codex", 1.25, 10.00, 0.125, 1.25),
            ("openrouter/openai/o3-2025-04-16", "o3", 2.00, 8.00, 0.50, 2.00),
            ("o4-mini-2025-04-16", "o4-mini", 1.10, 4.40, 0.275, 1.10),
            # Google
            ("models/gemini-2.5-pro", "gemini-2-5-pro", 1.25, 10.00, 0.125, 1.25),
            ("google/gemini-2.5-flash-latest", "gemini-2-5-flash", 0.30, 2.50, 0.03, 0.30),
            ("gemini-3-pro-preview", "gemini-3-pro", 2.00, 12.00, 0.20, 2.00),
            ("gemini-3-flash", "gemini-3-flash", 0.50, 3.00, 0.05, 0.50),
        ],
    )
    def test_builtin_resolution(
        self,
        raw_model: str,
        expected_key: str,
        expected_input: float,
        expected_output: float,
        expected_cr: float,
        expected_cw: float,
    ) -> None:
        engine = PricingEngine(load_env=False)
        key, pricing, is_fallback = engine.resolve(raw_model)
        assert key == expected_key
        assert is_fallback is False
        assert pricing.input == pytest.approx(expected_input)
        assert pricing.output == pytest.approx(expected_output)
        assert pricing.cache_read == pytest.approx(expected_cr)
        assert pricing.cache_write == pytest.approx(expected_cw)

    def test_model_name_normalization_variants(self) -> None:
        assert normalize_model_name("anthropic/claude-sonnet-4-20250514") == "claude-sonnet-4"
        assert (
            normalize_model_name("us.anthropic.claude-sonnet-4-5-20250929-v1:0")
            == "claude-sonnet-4-5"
        )
        assert normalize_model_name("claude-sonnet-4.5[1m]") == "claude-sonnet-4-5"
        assert normalize_model_name("claude-sonnet-4-5@20250929") == "claude-sonnet-4-5"
        assert normalize_model_name("ft:gpt-4o-2024-08-06:acme::9x12") == "gpt-4o"
        assert normalize_model_name("  OPENAI/GPT-5.1-CODEX  ") == "gpt-5-1-codex"
        assert normalize_model_name(None) == ""
        assert normalize_model_name("") == ""

    def test_infer_provider(self) -> None:
        assert infer_provider("claude-sonnet-4-5") is Provider.ANTHROPIC
        assert infer_provider("gpt-5-codex") is Provider.OPENAI
        assert infer_provider("o3-mini") is Provider.OPENAI
        assert infer_provider("gemini-2.5-pro") is Provider.GOOGLE
        assert infer_provider("", "/v1/messages") is Provider.ANTHROPIC
        assert infer_provider("", "/v1/chat/completions") is Provider.OPENAI
        assert infer_provider("", "/v1/responses") is Provider.OPENAI
        assert infer_provider("", "/v1beta/models/x:generateContent") is Provider.GOOGLE
        assert infer_provider("custom-local-llama") is Provider.UNKNOWN

    def test_unknown_model_fallback_and_family_fallback(self) -> None:
        engine = PricingEngine(load_env=False)

        # Completely unknown model falls back to DEFAULT_PRICING (Sonnet-class)
        key, pricing, is_fallback = engine.resolve("totally-unknown-model-v99")
        assert key == "default"
        assert is_fallback is True
        assert pricing == DEFAULT_PRICING

        cost = engine.calculate(
            "totally-unknown-model-v99",
            UsageRecord(input_tokens=1_000_000, output_tokens=100_000),
        )
        assert cost.fallback is True
        assert cost.pricing_model == "default"
        assert cost.total_cost == pytest.approx(
            DEFAULT_PRICING.input * 1.0 + DEFAULT_PRICING.output * 0.1
        )

        # Unknown version within recognizable family uses family fallback with fallback=True
        fam_key, fam_pricing, fam_fb = engine.resolve("claude-opus-99-experimental")
        assert fam_key == "claude-opus-4-6"
        assert fam_fb is True
        assert fam_pricing == BUILTIN_PRICING["claude-opus-4-6"]


# --------------------------------------------------------------------------- #
# 2. Pricing overrides & multipliers (relay / 中转倍率)
# --------------------------------------------------------------------------- #


class TestPricingOverridesAndMultipliers:
    """Verify file overrides, inline JSON overrides, and global/per-model multipliers."""

    def test_pricing_file_override(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pricing_file = tmp_path / "custom_pricing.json"
        pricing_file.write_text(
            json.dumps(
                {
                    "multiplier": 1.5,
                    "default": {"input": 2.0, "output": 8.0, "cache_read": 0.2, "cache_write": 2.0},
                    "models": {
                        "my-relay-model": {
                            "input": 4.0,
                            "output": 12.0,
                            "cache_read": 0.4,
                            "cache_write": 5.0,
                        },
                        "claude-sonnet-4-5": {"multiplier": 0.5},
                    },
                }
            ),
            encoding="utf-8",
        )
        monkeypatch.setenv("FUSETAP_PRICING_FILE", str(pricing_file))
        engine = get_default_engine(reload=True)

        # Custom model uses global file multiplier 1.5
        c_custom = calculate_cost(
            "my-relay-model",
            UsageRecord(input_tokens=1_000_000, output_tokens=500_000),
            engine=engine,
        )
        assert c_custom.fallback is False
        assert c_custom.multiplier == pytest.approx(1.5)
        assert c_custom.input_cost == pytest.approx(4.0 * 1.5)
        assert c_custom.output_cost == pytest.approx(0.5 * 12.0 * 1.5)
        assert c_custom.total_cost == pytest.approx(15.0)

        # claude-sonnet-4-5 has per-model multiplier 0.5 overriding global 1.5
        c_sonnet = calculate_cost(
            "claude-sonnet-4-5",
            UsageRecord(input_tokens=1_000_000, output_tokens=0),
            engine=engine,
        )
        assert c_sonnet.multiplier == pytest.approx(0.5)
        assert c_sonnet.total_cost == pytest.approx(3.0 * 0.5)

        # Unknown model uses overridden default + global multiplier 1.5
        c_unk = calculate_cost(
            "unlisted-xyz",
            UsageRecord(input_tokens=1_000_000),
            engine=engine,
        )
        assert c_unk.fallback is True
        assert c_unk.total_cost == pytest.approx(2.0 * 1.5)

    def test_inline_json_and_env_multiplier_precedence(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pricing_file = tmp_path / "file_pricing.json"
        pricing_file.write_text(
            json.dumps(
                {
                    "multiplier": 2.0,
                    "models": {"gpt-5": {"input": 10.0, "output": 20.0}},
                }
            ),
            encoding="utf-8",
        )
        monkeypatch.setenv("FUSETAP_PRICING_FILE", str(pricing_file))
        # Inline JSON overrides file's gpt-5 input rate and adds per-model multiplier on o3
        monkeypatch.setenv(
            "FUSETAP_PRICING_JSON",
            json.dumps(
                {
                    "multiplier": 1.2,
                    "models": {
                        "gpt-5": {"input": 5.0},
                        "o3": {"multiplier": 0.25},
                    },
                }
            ),
        )
        # FUSETAP_PRICE_MULTIPLIER overrides global multiplier (1.2 -> 0.8),
        # while per-model multiplier on o3 (0.25) still wins for o3.
        monkeypatch.setenv("FUSETAP_PRICE_MULTIPLIER", "0.8")

        engine = PricingEngine(load_env=True)
        assert engine.multiplier == pytest.approx(0.8)

        gpt5_cost = engine.calculate(
            "gpt-5", UsageRecord(input_tokens=1_000_000, output_tokens=1_000_000)
        )
        # input=5.0 (from inline), output=20.0 (from file), global mult=0.8 (from env)
        assert gpt5_cost.multiplier == pytest.approx(0.8)
        assert gpt5_cost.input_cost == pytest.approx(5.0 * 0.8)
        assert gpt5_cost.output_cost == pytest.approx(20.0 * 0.8)

        o3_cost = engine.calculate("o3", UsageRecord(input_tokens=1_000_000))
        # built-in o3 input=2.0, per-model mult=0.25
        assert o3_cost.multiplier == pytest.approx(0.25)
        assert o3_cost.total_cost == pytest.approx(2.0 * 0.25)

        # with_multiplier clones engine with new global multiplier
        cloned = engine.with_multiplier(3.0)
        assert cloned.calculate("gpt-5", UsageRecord(input_tokens=1_000_000)).total_cost == pytest.approx(
            5.0 * 3.0
        )


# --------------------------------------------------------------------------- #
# 3. Usage extraction, merge_max, cache_savings, and model serialization
# --------------------------------------------------------------------------- #


class TestUsageExtractorsAndSavings:
    """Verify provider-specific token normalization and net cache savings math."""

    def test_extract_usage_from_anthropic_and_merge_max(self) -> None:
        # Non-streaming response
        resp = {
            "id": "msg_01",
            "usage": {
                "input_tokens": 1500,
                "cache_creation_input_tokens": 10000,
                "cache_read_input_tokens": 40000,
                "output_tokens": 800,
            },
        }
        u = extract_usage_from_anthropic(resp)
        assert u.input_tokens == 1500
        assert u.cache_creation_tokens == 10000
        assert u.cache_read_tokens == 40000
        assert u.output_tokens == 800
        assert u.total_prompt_tokens == 51500
        assert u.cache_hit_ratio == pytest.approx(40000 / 51500)

        # Nested cache_creation TTL breakdown fallback
        nested_cc = {
            "usage": {
                "input_tokens": 100,
                "cache_creation": {"ephemeral_5m_input_tokens": 2000, "ephemeral_1h_input_tokens": 500},
                "output_tokens": 50,
            }
        }
        assert extract_usage_from_anthropic(nested_cc).cache_creation_tokens == 2500

        # Streaming SSE: message_start + message_delta merged via merge_max()
        msg_start = {
            "type": "message_start",
            "message": {
                "usage": {
                    "input_tokens": 1200,
                    "cache_read_input_tokens": 30000,
                    "cache_creation_input_tokens": 0,
                    "output_tokens": 1,
                }
            },
        }
        msg_delta = {
            "type": "message_delta",
            "usage": {"output_tokens": 645},
        }
        u_merged = extract_usage_from_anthropic(msg_start).merge_max(
            extract_usage_from_anthropic(msg_delta)
        )
        assert u_merged == UsageRecord(
            input_tokens=1200,
            output_tokens=645,
            cache_read_tokens=30000,
            cache_creation_tokens=0,
            reasoning_tokens=0,
        )

    def test_extract_usage_from_openai_subtracts_cached_tokens(self) -> None:
        # Chat Completions shape: prompt_tokens INCLUDES cached_tokens
        chat_resp = {
            "usage": {
                "prompt_tokens": 10_000,
                "completion_tokens": 1_200,
                "prompt_tokens_details": {"cached_tokens": 8_500},
                "completion_tokens_details": {"reasoning_tokens": 400},
            }
        }
        u_chat = extract_usage_from_openai(chat_resp)
        assert u_chat.input_tokens == 1_500  # 10,000 - 8,500 uncached!
        assert u_chat.cache_read_tokens == 8_500
        assert u_chat.total_prompt_tokens == 10_000
        assert u_chat.output_tokens == 1_200
        assert u_chat.reasoning_tokens == 400

        # Responses API streaming response.completed shape
        responses_ev = {
            "type": "response.completed",
            "response": {
                "usage": {
                    "input_tokens": 25_000,
                    "output_tokens": 900,
                    "input_tokens_details": {"cached_tokens": 20_000},
                    "output_tokens_details": {"reasoning_tokens": 300},
                }
            },
        }
        u_resp = extract_usage_from_openai(responses_ev)
        assert u_resp.input_tokens == 5_000
        assert u_resp.cache_read_tokens == 20_000
        assert u_resp.total_prompt_tokens == 25_000
        assert u_resp.output_tokens == 900
        assert u_resp.reasoning_tokens == 300

        # Codex token_count shape
        codex_tok = {
            "input_tokens": 12_000,
            "cached_input_tokens": 9_000,
            "output_tokens": 500,
            "reasoning_output_tokens": 100,
        }
        u_codex = extract_usage_from_openai(codex_tok)
        assert u_codex.input_tokens == 3_000
        assert u_codex.cache_read_tokens == 9_000
        assert u_codex.reasoning_tokens == 100

        # Relay forwarding Anthropic semantics (prompt_tokens already excludes cached)
        relay_payload = {
            "usage": {
                "prompt_tokens": 500,
                "cache_read_input_tokens": 10_000,
                "completion_tokens": 200,
            }
        }
        u_relay = extract_usage_from_openai(relay_payload)
        assert u_relay.input_tokens == 500
        assert u_relay.cache_read_tokens == 10_000

    def test_extract_usage_from_google_and_auto_dispatch(self) -> None:
        gemini_payload = {
            "usageMetadata": {
                "promptTokenCount": 50_000,
                "cachedContentTokenCount": 40_000,
                "candidatesTokenCount": 1_000,
                "thoughtsTokenCount": 500,
            }
        }
        u_google = extract_usage_from_google(gemini_payload)
        assert u_google.input_tokens == 10_000  # 50k - 40k
        assert u_google.cache_read_tokens == 40_000
        assert u_google.output_tokens == 1_500  # candidates + thoughts billed as output
        assert u_google.reasoning_tokens == 500
        assert u_google.total_prompt_tokens == 50_000

        # Auto-dispatch with Provider.UNKNOWN
        assert extract_usage(Provider.UNKNOWN, gemini_payload) == u_google
        assert (
            extract_usage("unknown", {"usage": {"prompt_tokens": 1000, "prompt_tokens_details": {"cached_tokens": 600}}})
            .input_tokens
            == 400
        )

    def test_cache_savings_calculation(self) -> None:
        engine = PricingEngine(load_env=False)

        # Warm cache hit on claude-sonnet-4-5 (input=$3/M, cache_read=$0.30/M, cache_write=$3.75/M)
        warm_usage = UsageRecord(
            input_tokens=100_000,
            output_tokens=10_000,
            cache_read_tokens=1_000_000,
            cache_creation_tokens=0,
        )
        warm_cost = engine.calculate("claude-sonnet-4-5", warm_usage)
        # Savings = 1M * ($3.00 - $0.30) / 1M = $2.70
        assert warm_cost.cache_savings == pytest.approx(2.70)
        assert warm_cost.total_cost == pytest.approx(0.1 * 3.0 + 0.01 * 15.0 + 1.0 * 0.30)

        # Cold cache write avalanche (0 read, 1M cache_creation -> -$0.75 net savings)
        cold_usage = UsageRecord(
            input_tokens=0,
            output_tokens=0,
            cache_read_tokens=0,
            cache_creation_tokens=1_000_000,
        )
        cold_cost = engine.calculate("claude-sonnet-4-5", cold_usage)
        assert cold_cost.cache_savings == pytest.approx(-0.75)
        assert cold_cost.cache_write_cost == pytest.approx(3.75)

    def test_dataclass_round_tripping(self) -> None:
        u1 = UsageRecord(10, 20, 30, 40, 5)
        u2 = UsageRecord(1, 2, 3, 4, 1)
        assert (u1 + u2) == UsageRecord(11, 22, 33, 44, 6)

        alert = AlertEvent(
            kind=ALERT_CACHE_AVALANCHE,
            severity=SEVERITY_WARNING,
            message="Cache drop",
            timestamp=1700000000.5,
            details={"missed": 5000},
        )
        ev = RequestEvent(
            timestamp=1700000000.5,
            session_id="sess-1",
            source="proxy",
            provider=Provider.ANTHROPIC,
            model="claude-sonnet-4-5",
            endpoint="/v1/messages",
            status_code=200,
            streaming=True,
            latency_ms=123.4,
            usage=u1,
            cost=CostBreakdown(total_cost=0.42, cache_savings=0.15, pricing_model="claude-sonnet-4-5"),
            request_fingerprint="abcd1234ef567890",
            tool_calls=["bash:123456789abc"],
            error_signature=None,
            blocked=False,
            block_reason=None,
            estimated_saved_usd=0.0,
            alerts=[alert],
        )
        assert RequestEvent.from_dict(json.loads(json.dumps(ev.to_dict()))) == ev

        cfg = FuseConfig(max_cost=2.5, max_loop=4, warn_only=True)
        assert FuseConfig.from_dict(cfg.to_dict()) == cfg

        state = FuseState(
            session_id="sess-1",
            tripped=True,
            reason=FuseReason.BUDGET_EXCEEDED,
            message="Over budget",
            tripped_at=1700000010.0,
            total_cost_usd=2.6,
            blocked_count=2,
            estimated_stop_loss_usd=0.5,
        )
        assert FuseState.from_dict(state.to_dict()) == state

        dec = BreakerDecision(
            allowed=False,
            tripped=True,
            reason=FuseReason.BUDGET_EXCEEDED,
            message="Over budget",
            alerts=[alert],
            state=state,
        )
        assert BreakerDecision.from_dict(dec.to_dict()) == dec

        summary = SessionSummary(
            session_id="sess-1",
            started_at=1700000000.0,
            ended_at=1700000010.0,
            duration_sec=10.0,
            request_count=1,
            blocked_count=2,
            total_cost_usd=0.42,
            fuse_state=state,
            alerts=[alert],
        )
        assert SessionSummary.from_dict(summary.to_dict()) == summary
