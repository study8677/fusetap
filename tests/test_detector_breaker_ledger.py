"""Tests for CacheAvalancheDetector, LoopDetector, CircuitBreaker, and JSONL ledger."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from fusetap.breaker import CircuitBreaker
from fusetap.storage import SessionStore
from fusetap.detector import (
    CacheAvalancheDetector,
    LoopDetector,
    compute_error_signature,
    compute_request_fingerprint,
    normalize_tool_calls,
)
from fusetap.ledger import (
    append_event,
    events_path,
    get_latest_session_id,
    list_sessions,
    load_events,
    load_fuse_state,
    reset_fuse_state,
    sanitize_session_id,
    save_fuse_state,
    summarize_session,
)
from fusetap.models import (
    ALERT_BUDGET_WARNING,
    ALERT_CACHE_AVALANCHE,
    ALERT_FUSE_TRIPPED,
    ALERT_LOOP_DETECTED,
    AlertEvent,
    CostBreakdown,
    FuseConfig,
    FuseReason,
    FuseState,
    Provider,
    RequestEvent,
    UsageRecord,
)
from fusetap.pricing import PricingEngine


# --------------------------------------------------------------------------- #
# 1. CacheAvalancheDetector
# --------------------------------------------------------------------------- #


class TestCacheAvalancheDetector:
    """Verify hit-rate cliff detection, rebuild streaks, and no false positives."""

    def test_cliff_drop_detection(self) -> None:
        engine = PricingEngine(load_env=False)
        det = CacheAvalancheDetector(
            drop_ratio=0.5, min_prev_ratio=0.5, min_tokens=2000, rebuild_streak=3
        )

        # Turn 1: Warm cache (90% hit on 50k tokens)
        warm = UsageRecord(input_tokens=5_000, output_tokens=500, cache_read_tokens=45_000)
        assert det.observe(warm, model="claude-sonnet-4-5", timestamp=100.0, engine=engine) == []

        # Turn 2: System prompt mutated -> hit rate drops from 90% to 0% (cliff!)
        collapsed = UsageRecord(
            input_tokens=2_000,
            output_tokens=500,
            cache_read_tokens=0,
            cache_creation_tokens=48_000,
        )
        alerts = det.observe(collapsed, model="claude-sonnet-4-5", timestamp=110.0, engine=engine)
        assert len(alerts) == 1
        alert = alerts[0]
        assert alert.kind == ALERT_CACHE_AVALANCHE
        assert alert.details["subtype"] == "hit_rate_drop"
        assert alert.details["previous_hit_ratio"] == pytest.approx(0.9)
        assert alert.details["current_hit_ratio"] == pytest.approx(0.0)
        assert alert.details["missed_cache_tokens"] == 45_000
        assert alert.details["estimated_extra_cost_usd"] > 0.0

    def test_consecutive_large_rebuild_streak_detection(self) -> None:
        engine = PricingEngine(load_env=False)
        det = CacheAvalancheDetector(
            drop_ratio=0.5, min_prev_ratio=0.5, min_tokens=2000, rebuild_streak=2
        )

        rebuild_turn = UsageRecord(
            input_tokens=500,
            output_tokens=300,
            cache_read_tokens=0,
            cache_creation_tokens=25_000,
        )
        # First cold start rebuild: normal, no alert
        assert det.observe(rebuild_turn, model="claude-sonnet-4-5", engine=engine) == []
        assert det.rebuild_count("claude-sonnet-4-5") == 1

        # Second consecutive large rebuild: triggers rebuild_streak alert!
        alerts = det.observe(rebuild_turn, model="claude-sonnet-4-5", engine=engine)
        assert len(alerts) == 1
        assert alerts[0].kind == ALERT_CACHE_AVALANCHE
        assert alerts[0].details["subtype"] == "rebuild_streak"
        assert alerts[0].details["streak"] == 2
        assert alerts[0].details["estimated_extra_cost_usd"] > 0.0

    def test_no_false_positives_on_steady_warm_cache_or_small_prompts(self) -> None:
        det = CacheAvalancheDetector(
            drop_ratio=0.5, min_prev_ratio=0.5, min_tokens=2000, rebuild_streak=2
        )

        # Steady warm cache with minor fluctuations (90% -> 82% -> 75% -> 88%)
        for read_tok, uncached_tok in [(45_000, 5_000), (41_000, 9_000), (37_500, 12_500), (44_000, 6_000)]:
            alerts = det.observe(
                UsageRecord(input_tokens=uncached_tok, output_tokens=400, cache_read_tokens=read_tok),
                model="claude-sonnet-4-5",
            )
            assert alerts == []

        # Small side prompt (< min_tokens, e.g. 300 tokens with 0% cache hit)
        # neither triggers an avalanche nor wipes out the 88% baseline
        small = UsageRecord(input_tokens=300, output_tokens=50, cache_read_tokens=0)
        assert det.observe(small, model="claude-sonnet-4-5") == []
        assert det.previous_ratio("claude-sonnet-4-5") == pytest.approx(0.88)

        # Different model starts with its own clean state (0% cold start on gpt-5 does not trigger)
        cold_other = UsageRecord(input_tokens=10_000, output_tokens=400, cache_read_tokens=0)
        assert det.observe(cold_other, model="gpt-5") == []


# --------------------------------------------------------------------------- #
# 2. LoopDetector & Fingerprinting
# --------------------------------------------------------------------------- #


class TestLoopDetector:
    """Verify loop detection across request fingerprints, tool calls, and errors."""

    def test_repeated_request_fingerprints_and_volatile_scrubbing(self) -> None:
        # Volatile fields like message id / cache_control differ, but semantic tail matches
        msg_a = [
            {"role": "user", "id": "msg_111", "content": "Run pytest", "cache_control": {"type": "ephemeral"}},
        ]
        msg_b = [
            {"role": "user", "id": "msg_222", "content": "Run pytest"},
        ]
        fp_a = compute_request_fingerprint("anthropic/claude-sonnet-4-5-20250929", msg_a)
        fp_b = compute_request_fingerprint("claude-sonnet-4.5", msg_b)
        assert fp_a != ""
        assert fp_a == fp_b

        # Tool input IDs inside payload keys ARE preserved (not scrubbed!)
        tc1 = normalize_tool_calls({"name": "get_issue", "input": {"id": 1}})
        tc2 = normalize_tool_calls({"name": "get_issue", "input": {"id": 2}})
        assert tc1 != tc2

        det = LoopDetector(max_loop=3)
        assert det.observe(fingerprint=fp_a) is None
        assert det.observe(fingerprint=fp_b) is None
        # peek sees upcoming 3rd match without mutating streak
        peeked = det.peek(fingerprint=fp_a)
        assert peeked is not None
        assert peeked.kind == ALERT_LOOP_DETECTED
        assert det.streaks["fingerprint"] == 2

        # 3rd observe triggers alert and updates streak to 3
        fired = det.observe(fingerprint=fp_a)
        assert fired is not None
        assert fired.details["dimension"] == "fingerprint"
        assert fired.details["count"] == 3

    def test_repeated_tool_calls_across_provider_formats(self) -> None:
        # Anthropic tool_use, OpenAI function, and Claude Code hook produce identical normalized sig
        s_anth = normalize_tool_calls({"type": "tool_use", "name": "bash", "input": {"cmd": "pytest"}})
        s_oai = normalize_tool_calls({"function": {"name": "bash", "arguments": '{"cmd": "pytest"}'}})
        s_hook = normalize_tool_calls({"tool_name": "bash", "tool_input": {"cmd": "pytest"}})
        assert s_anth == s_oai == s_hook

        det = LoopDetector(max_loop=3)
        assert det.observe(tool_calls=s_anth) is None
        assert det.observe(tool_calls=s_oai) is None
        alert = det.observe(tool_calls=s_hook)
        assert alert is not None
        assert alert.details["dimension"] == "tool_calls"
        assert alert.details["count"] == 3

        # Different tool call resets streak to 1
        other = normalize_tool_calls({"name": "read_file", "input": {"path": "a.py"}})
        assert det.observe(tool_calls=other) is None
        assert det.streaks["tool_calls"] == 1

    def test_repeated_error_signatures_with_volatile_masking(self) -> None:
        e1 = compute_error_signature(
            500, "Request req_abc123 failed at 12.4s (id 550e8400-e29b-41d4-a716-446655440000)"
        )
        e2 = compute_error_signature(
            500, "Request req_xyz999 failed at 98.1s (id 123e4567-e89b-12d3-a456-426614174000)"
        )
        assert e1 != ""
        assert e1 == e2
        assert compute_error_signature(200, None) == ""

        det = LoopDetector(max_loop=3)
        assert det.observe(error_signature=e1) is None
        # Successful turn (empty error) resets error streak!
        assert det.observe(error_signature="") is None
        assert det.streaks["error"] == 0

        assert det.observe(error_signature=e1) is None
        assert det.observe(error_signature=e2) is None
        alert = det.observe(error_signature=e1)
        assert alert is not None
        assert alert.details["dimension"] == "error"
        assert alert.details["count"] == 3


# --------------------------------------------------------------------------- #
# 3. CircuitBreaker
# --------------------------------------------------------------------------- #


class TestCircuitBreaker:
    """Verify budget, burn-rate, loop fuses, warn_only, reset, from_ledger, and 429 schema."""

    def test_budget_fuse_and_429_response_schema(self, tmp_path: Path) -> None:
        engine = PricingEngine(load_env=False)
        cfg = FuseConfig(max_cost=0.50, max_rate_per_min=0.0, max_loop=0, budget_warn_ratio=0.8)
        breaker = CircuitBreaker("budget-sess", config=cfg, base_dir=tmp_path, engine=engine)

        # Turn 1: 100k input + 8k output on Sonnet ($0.30 + $0.12 = $0.42 -> 84% >= 80% budget warning)
        ev1 = RequestEvent(
            timestamp=1000.0,
            model="claude-sonnet-4-5",
            endpoint="/v1/messages",
            usage=UsageRecord(input_tokens=100_000, output_tokens=8_000),
        )
        d1 = breaker.record_event(ev1, now=1000.0)
        assert d1.allowed is True
        assert d1.tripped is False
        assert any(a.kind == ALERT_BUDGET_WARNING for a in d1.alerts)

        # Turn 2: Another $0.15 pushes spend to $0.57 >= $0.50 -> trips budget_exceeded!
        ev2 = RequestEvent(
            timestamp=1010.0,
            model="claude-sonnet-4-5",
            endpoint="/v1/messages",
            usage=UsageRecord(input_tokens=50_000, output_tokens=0),
        )
        d2 = breaker.record_event(ev2, now=1010.0)
        assert d2.tripped is True
        assert d2.allowed is False
        assert d2.reason is FuseReason.BUDGET_EXCEEDED
        assert any(a.kind == ALERT_FUSE_TRIPPED for a in d2.alerts)

        # Subsequent pre-request check is blocked; record_blocked tracks stop-loss
        d3 = breaker.check_before_request(now=1015.0)
        assert d3.allowed is False
        assert d3.reason is FuseReason.BUDGET_EXCEEDED
        blocked_ev = breaker.record_blocked(
            Provider.ANTHROPIC, "claude-sonnet-4-5", "/v1/messages", d3, now=1015.0
        )
        assert blocked_ev.blocked is True
        assert blocked_ev.status_code == 429
        assert blocked_ev.estimated_saved_usd == pytest.approx((0.42 + 0.15) / 2.0)

        # Verify 429 response schema
        body = breaker.build_429_response()
        assert body["type"] == "error"
        err = body["error"]
        assert err["type"] == "fusetap_circuit_open"
        assert err["code"] == "fusetap_circuit_open"
        assert err["reason"] == "budget_exceeded"
        assert err["session_id"] == "budget-sess"
        assert err["current_cost_usd"] == pytest.approx(0.57)
        assert err["max_cost_usd"] == pytest.approx(0.50)
        assert err["blocked_count"] == 1
        assert err["estimated_stop_loss_usd"] > 0.0
        assert isinstance(err["suggested_actions"], list)
        assert len(err["suggested_actions"]) >= 2

    def test_burn_rate_sliding_window_fuse(self, tmp_path: Path) -> None:
        engine = PricingEngine(load_env=False)
        # Budget high ($10), burn rate cap $0.30/min over 60s window
        cfg = FuseConfig(max_cost=10.0, max_rate_per_min=0.30, rate_window_sec=60.0, max_loop=0)
        breaker = CircuitBreaker("rate-sess", config=cfg, base_dir=tmp_path, engine=engine)

        # Single request of $0.36 at t=100s does NOT trip burn-rate alone (requires >=2 in window)
        ev1 = RequestEvent(
            timestamp=100.0,
            model="claude-sonnet-4-5",
            usage=UsageRecord(input_tokens=120_000),  # $0.36
        )
        d1 = breaker.record_event(ev1, now=100.0)
        assert d1.tripped is False

        # At t=170s (70s later, ev1 expired out of 60s window), $0.20 request -> window has 1 req ($0.20)
        ev2 = RequestEvent(
            timestamp=170.0,
            model="claude-sonnet-4-5",
            usage=UsageRecord(input_tokens=60_000),  # $0.18
        )
        assert breaker.record_event(ev2, now=170.0).tripped is False

        # At t=190s (within 60s of ev2), another $0.18 -> 2 reqs totaling $0.36 > $0.30 cap -> TRIPS!
        ev3 = RequestEvent(
            timestamp=190.0,
            model="claude-sonnet-4-5",
            usage=UsageRecord(input_tokens=60_000),  # $0.18
        )
        d3 = breaker.record_event(ev3, now=190.0)
        assert d3.tripped is True
        assert d3.allowed is False
        assert d3.reason is FuseReason.BURN_RATE_EXCEEDED

    def test_loop_fuse_reset_and_from_ledger_rehydration(self, tmp_path: Path) -> None:
        engine = PricingEngine(load_env=False)
        cfg = FuseConfig(max_cost=10.0, max_rate_per_min=0.0, max_loop=3)
        breaker = CircuitBreaker("loop-sess", config=cfg, base_dir=tmp_path, engine=engine)

        for i in range(2):
            ts = 500.0 + i * 5
            d = breaker.check_before_request(fingerprint="fp_same", now=ts)
            assert d.allowed is True
            breaker.record_event(
                RequestEvent(
                    timestamp=ts,
                    model="gpt-5",
                    usage=UsageRecord(input_tokens=10_000, output_tokens=500),
                    request_fingerprint="fp_same",
                ),
                now=ts,
            )

        # Rehydrate a stateless breaker from ledger: should remember the 2 prior identical turns!
        rehydrated = CircuitBreaker.from_ledger(
            "loop-sess", config=cfg, base_dir=tmp_path, engine=engine
        )
        assert rehydrated.loop_detector.streaks["fingerprint"] == 2
        assert rehydrated.total_cost > 0.0

        # 3rd identical pre-request check trips loop_detected BEFORE sending upstream
        d_third = rehydrated.check_before_request(fingerprint="fp_same", now=515.0)
        assert d_third.tripped is True
        assert d_third.allowed is False
        assert d_third.reason is FuseReason.LOOP_DETECTED
        rehydrated.record_blocked(
            Provider.OPENAI, "gpt-5", "/v1/chat/completions", d_third, request_fingerprint="fp_same", now=515.0
        )

        # Rehydrate again: latched tripped state & blocked count are preserved
        rehydrated2 = CircuitBreaker.from_ledger(
            "loop-sess", config=cfg, base_dir=tmp_path, engine=engine
        )
        assert rehydrated2.tripped is True
        assert rehydrated2.state.reason is FuseReason.LOOP_DETECTED
        assert rehydrated2.state.blocked_count == 1
        cost_before_reset = rehydrated2.total_cost

        # Reset closes the fuse, preserves cumulative spend, clears streaks, and persists last_reset_at
        reset_state = rehydrated2.reset(now=520.0)
        assert reset_state.tripped is False
        assert reset_state.reset_count == 1
        assert reset_state.total_cost_usd == pytest.approx(cost_before_reset)

        # Rehydrating after reset does NOT re-accumulate pre-reset loop streaks
        rehydrated3 = CircuitBreaker.from_ledger(
            "loop-sess", config=cfg, base_dir=tmp_path, engine=engine
        )
        assert rehydrated3.tripped is False
        assert rehydrated3.loop_detector.streaks["fingerprint"] == 0
        assert rehydrated3.check_before_request(fingerprint="fp_same", now=525.0).allowed is True

    def test_warn_only_mode_never_blocks(self, tmp_path: Path) -> None:
        engine = PricingEngine(load_env=False)
        cfg = FuseConfig(max_cost=0.10, max_loop=2, warn_only=True)
        breaker = CircuitBreaker("warn-sess", config=cfg, base_dir=tmp_path, engine=engine)

        # Exceed budget ($0.30 > $0.10)
        d1 = breaker.record_event(
            RequestEvent(
                timestamp=100.0,
                model="claude-sonnet-4-5",
                usage=UsageRecord(input_tokens=100_000),
                request_fingerprint="fp_warn",
            ),
            now=100.0,
        )
        assert d1.tripped is True
        assert d1.allowed is True  # warn_only!
        assert d1.reason is FuseReason.BUDGET_EXCEEDED

        # Subsequent checks remain allowed=True while tripped=True
        d2 = breaker.check_before_request(fingerprint="fp_warn", now=105.0)
        assert d2.tripped is True
        assert d2.allowed is True


# --------------------------------------------------------------------------- #
# 4. Local JSONL Ledger
# --------------------------------------------------------------------------- #


class TestLedger:
    """Verify JSONL read/write, session ID sanitization, listing, and session summaries."""

    def test_sanitize_session_id(self) -> None:
        assert sanitize_session_id("../../etc/passwd") == "etc_passwd"
        assert sanitize_session_id("...hidden_session") == "hidden_session"
        assert sanitize_session_id("my/session:name with spaces!") == "my_session_name_with_spaces_"
        assert sanitize_session_id("") == "default"
        assert sanitize_session_id(None) == "default"
        assert sanitize_session_id("...") == "default"
        long_id = "a" * 200
        assert len(sanitize_session_id(long_id)) == 128

    def test_jsonl_write_read_malformed_tolerance_and_listing(self, tmp_path: Path) -> None:
        ev1 = RequestEvent(
            timestamp=1000.0,
            session_id="alpha",
            model="claude-sonnet-4-5",
            usage=UsageRecord(input_tokens=2000, output_tokens=500, cache_read_tokens=18000),
            cost=CostBreakdown(total_cost=0.02, cache_savings=0.048, pricing_model="claude-sonnet-4-5"),
            alerts=[AlertEvent(kind=ALERT_CACHE_AVALANCHE, message="drop")],
        )
        ev2 = RequestEvent(
            timestamp=1030.0,
            session_id="alpha",
            model="gpt-5-codex",
            usage=UsageRecord(input_tokens=1000, output_tokens=200, cache_read_tokens=4000),
            cost=CostBreakdown(total_cost=0.004, cache_savings=0.0045, pricing_model="gpt-5-codex"),
        )
        ev_blocked = RequestEvent(
            timestamp=1040.0,
            session_id="alpha",
            model="claude-sonnet-4-5",
            status_code=429,
            blocked=True,
            block_reason="loop_detected",
            estimated_saved_usd=0.015,
        )

        append_event(ev1, base_dir=tmp_path / "old")
        # Inject a malformed line into the legacy journal before migration.
        ep = SessionStore(tmp_path, "alpha").path / "events.jsonl"
        SessionStore(tmp_path / "old", "alpha").export_jsonl(ep)
        with open(ep, "a", encoding="utf-8") as fh:
            fh.write("{corrupted json line\n\n")
        with pytest.warns(UserWarning, match="corrupt"):
            append_event(ev2, base_dir=tmp_path)
        append_event(ev_blocked, base_dir=tmp_path)

        loaded = load_events("alpha", base_dir=tmp_path)
        assert len(loaded) == 3
        assert loaded[0].model == "claude-sonnet-4-5"
        assert loaded[1].model == "gpt-5-codex"
        assert loaded[2].blocked is True

        # Save fuse state & create a newer session "beta"
        save_fuse_state(
            FuseState(
                session_id="alpha",
                tripped=True,
                reason=FuseReason.LOOP_DETECTED,
                total_cost_usd=0.024,
                blocked_count=1,
                estimated_stop_loss_usd=0.015,
            ),
            base_dir=tmp_path,
        )
        append_event(
            RequestEvent(timestamp=2000.0, session_id="beta", model="gpt-5"),
            base_dir=tmp_path,
        )
        # Set explicit mtimes so ordering is 100% deterministic regardless of filesystem tick
        os.utime(events_path("alpha", base_dir=tmp_path), (1000, 1000))
        os.utime(events_path("beta", base_dir=tmp_path), (2000, 2000))

        sessions = list_sessions(base_dir=tmp_path)
        assert sessions == ["beta", "alpha"]
        assert get_latest_session_id(base_dir=tmp_path) == "beta"

        # Summarize "alpha"
        summary = summarize_session("alpha", base_dir=tmp_path)
        assert summary.session_id == "alpha"
        assert summary.request_count == 2
        assert summary.blocked_count == 1
        assert summary.duration_sec == pytest.approx(40.0)
        assert summary.total_cost_usd == pytest.approx(0.024)
        assert summary.total_input_tokens == 3000
        assert summary.total_output_tokens == 700
        assert summary.total_cache_read_tokens == 22000
        assert summary.cache_hit_rate == pytest.approx(22000 / 25000)
        assert summary.cache_savings_usd == pytest.approx(0.0525)
        assert summary.cache_avalanche_count == 1
        assert summary.estimated_stop_loss_usd == pytest.approx(0.015)
        assert set(summary.model_breakdown.keys()) == {"claude-sonnet-4-5", "gpt-5-codex"}
        assert summary.top_turns[0]["model"] == "claude-sonnet-4-5"
        assert summary.fuse_state is not None and summary.fuse_state.tripped is True

        # reset_fuse_state closes fuse on disk
        reset_st = reset_fuse_state("alpha", base_dir=tmp_path, now=3000.0)
        assert reset_st.tripped is False
        assert reset_st.reset_count == 1
        reloaded_st = load_fuse_state("alpha", base_dir=tmp_path)
        assert reloaded_st is not None and reloaded_st.tripped is False
