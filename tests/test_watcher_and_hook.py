"""Tests for JSONL log parsing, scan_jsonl_file, real-time watch_paths, and agent hooks."""

from __future__ import annotations

import io
import json
import threading
import time
from pathlib import Path

import pytest

from fusetap.breaker import CircuitBreaker
from fusetap.ledger import load_events
from fusetap.models import (
    ALERT_CACHE_AVALANCHE,
    FuseConfig,
    FuseReason,
    Provider,
    RequestEvent,
)
from fusetap.pricing import PricingEngine
from fusetap.watcher import (
    LogStreamParser,
    handle_hook_payload,
    parse_log_line,
    run_hook_stdin,
    scan_jsonl_file,
    watch_paths,
)


# --------------------------------------------------------------------------- #
# 1. Multi-format JSONL parsing (Claude Code, Codex CLI, AGY, malformed)
# --------------------------------------------------------------------------- #


class TestMultiFormatLogParsing:
    """Verify parsing of Claude Code, Codex CLI, Antigravity/AGY, and malformed lines."""

    def test_claude_code_jsonl_parsing_and_error_correlation(self) -> None:
        engine = PricingEngine(load_env=False)
        assistant_line = json.dumps(
            {
                "type": "assistant",
                "sessionId": "cc-sess-01",
                "timestamp": "2026-05-14T10:00:00Z",
                "message": {
                    "id": "msg_01",
                    "role": "assistant",
                    "model": "claude-sonnet-4-5-20250929",
                    "content": [
                        {"type": "text", "text": "Running tests"},
                        {
                            "type": "tool_use",
                            "id": "toolu_01",
                            "name": "Bash",
                            "input": {"command": "pytest"},
                        },
                    ],
                    "usage": {
                        "input_tokens": 1_200,
                        "cache_read_input_tokens": 30_000,
                        "cache_creation_input_tokens": 0,
                        "output_tokens": 250,
                    },
                },
            }
        )
        ev = parse_log_line(assistant_line, engine=engine)
        assert ev is not None
        assert ev.session_id == "cc-sess-01"
        assert ev.provider is Provider.ANTHROPIC
        assert ev.model == "claude-sonnet-4-5-20250929"
        assert ev.usage.input_tokens == 1_200
        assert ev.usage.cache_read_tokens == 30_000
        assert ev.usage.output_tokens == 250
        assert len(ev.tool_calls) == 1 and ev.tool_calls[0].startswith("Bash:")
        assert ev.cost.total_cost > 0.0

        # User tool_result with is_error=True
        user_err_line = json.dumps(
            {
                "type": "user",
                "sessionId": "cc-sess-01",
                "timestamp": "2026-05-14T10:00:05Z",
                "message": {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_01",
                            "is_error": True,
                            "content": "Exit code 1: AssertionError in test_login",
                        }
                    ],
                },
            }
        )
        ev_err_single = parse_log_line(user_err_line, engine=engine)
        assert ev_err_single is not None
        assert ev_err_single.error_signature is not None

        # Stateful LogStreamParser correlates user tool_result error onto next assistant turn
        stream_parser = LogStreamParser(engine=engine)
        assert stream_parser.parse_line(assistant_line) is not None
        assert stream_parser.parse_line(user_err_line) is None  # buffered as partial
        ev_turn2 = stream_parser.parse_line(assistant_line)
        assert ev_turn2 is not None
        assert ev_turn2.error_signature is not None

    def test_codex_cli_jsonl_parsing(self) -> None:
        engine = PricingEngine(load_env=False)
        parser = LogStreamParser(engine=engine)

        lines = [
            json.dumps(
                {
                    "timestamp": "2026-05-14T11:00:00Z",
                    "type": "session_meta",
                    "payload": {"id": "codex-sess-42"},
                }
            ),
            json.dumps(
                {
                    "timestamp": "2026-05-14T11:00:01Z",
                    "type": "turn_context",
                    "payload": {"model": "gpt-5-codex"},
                }
            ),
            json.dumps(
                {
                    "timestamp": "2026-05-14T11:00:02Z",
                    "type": "response_item",
                    "payload": {
                        "type": "function_call",
                        "name": "shell",
                        "arguments": '{"command": "cargo test"}',
                    },
                }
            ),
            json.dumps(
                {
                    "timestamp": "2026-05-14T11:00:03Z",
                    "type": "response_item",
                    "payload": {
                        "type": "function_call_output",
                        "output": {"exit_code": 101, "output": "error[E0425]: cannot find value"},
                    },
                }
            ),
            json.dumps(
                {
                    "timestamp": "2026-05-14T11:00:04Z",
                    "type": "event_msg",
                    "payload": {
                        "type": "token_count",
                        "info": {
                            "last_token_usage": {
                                "input_tokens": 20_000,
                                "cached_input_tokens": 15_000,
                                "output_tokens": 600,
                                "reasoning_output_tokens": 200,
                            },
                            "total_token_usage": {
                                "input_tokens": 20_000,
                                "cached_input_tokens": 15_000,
                                "output_tokens": 600,
                            },
                        },
                    },
                }
            ),
        ]

        emitted = [ev for line in lines if (ev := parser.parse_line(line)) is not None]
        assert len(emitted) == 1
        ev = emitted[0]
        assert ev.session_id == "codex-sess-42"
        assert ev.model == "gpt-5-codex"
        assert ev.provider is Provider.OPENAI
        # 20k input - 15k cached = 5k uncached input!
        assert ev.usage.input_tokens == 5_000
        assert ev.usage.cache_read_tokens == 15_000
        assert ev.usage.output_tokens == 600
        assert ev.usage.reasoning_tokens == 200
        assert len(ev.tool_calls) == 1 and ev.tool_calls[0].startswith("shell:")
        assert ev.error_signature is not None
        assert ev.cost.total_cost > 0.0

        # Also verify total_token_usage diffing when last_token_usage is absent
        total_only_line = json.dumps(
            {
                "timestamp": "2026-05-14T11:00:10Z",
                "type": "event_msg",
                "payload": {
                    "type": "token_count",
                    "info": {
                        "total_token_usage": {
                            "input_tokens": 30_000,
                            "cached_input_tokens": 23_000,
                            "output_tokens": 1_000,
                        }
                    },
                },
            }
        )
        ev2 = parser.parse_line(total_only_line)
        assert ev2 is not None
        # Total prompt went 20k->30k (uncached went 5k->7k = +2k; cached went 15k->23k = +8k; out +400)
        assert ev2.usage.input_tokens == 2_000
        assert ev2.usage.cache_read_tokens == 8_000
        assert ev2.usage.output_tokens == 400

    def test_antigravity_agy_jsonl_and_malformed_lines(self) -> None:
        engine = PricingEngine(load_env=False)
        agy_line = json.dumps(
            {
                "conversation_id": "agy-conv-99",
                "timestamp": 1778751000000,  # epoch ms
                "modelVersion": "gemini-2.5-pro",
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "functionCall": {
                                        "name": "run_command",
                                        "args": {"CommandLine": "pytest -v"},
                                    }
                                }
                            ]
                        }
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 40_000,
                    "cachedContentTokenCount": 32_000,
                    "candidatesTokenCount": 500,
                    "thoughtsTokenCount": 300,
                },
            }
        )
        ev = parse_log_line(agy_line, engine=engine)
        assert ev is not None
        assert ev.session_id == "agy-conv-99"
        assert ev.provider is Provider.GOOGLE
        assert ev.model == "gemini-2.5-pro"
        assert ev.timestamp == pytest.approx(1778751000.0)
        assert ev.usage.input_tokens == 8_000  # 40k - 32k
        assert ev.usage.cache_read_tokens == 32_000
        assert ev.usage.output_tokens == 800  # 500 + 300 thoughts
        assert ev.usage.reasoning_tokens == 300
        assert len(ev.tool_calls) == 1 and ev.tool_calls[0].startswith("run_command:")

        # Malformed, blank, non-object, and metadata-only lines return None cleanly
        for noise in (
            "",
            "   \n",
            "not json at all",
            "{truncated json",
            "[1, 2, 3]",
            json.dumps({"type": "file-history-snapshot", "files": []}),
            json.dumps({"type": "progress", "percent": 50}),
        ):
            assert parse_log_line(noise, engine=engine) is None


# --------------------------------------------------------------------------- #
# 2. scan_jsonl_file & real-time watch_paths(..., follow=True)
# --------------------------------------------------------------------------- #


class TestScannerAndRealtimeWatcher:
    """Verify scan_jsonl_file fuse triggers and live follow=True background tailing."""

    def test_scan_jsonl_triggers_avalanche_budget_and_loop(self, tmp_path: Path) -> None:
        log_file = tmp_path / "agent_session.jsonl"
        same_tool = [{"type": "tool_use", "name": "Bash", "input": {"command": "pytest -x"}}]
        turns = [
            # Turn 1: Warm cache (90% hit)
            {
                "type": "assistant",
                "sessionId": "scan-sess",
                "timestamp": 1000.0,
                "message": {
                    "model": "claude-sonnet-4-5",
                    "content": same_tool,
                    "usage": {"input_tokens": 5_000, "cache_read_input_tokens": 45_000, "output_tokens": 500},
                },
            },
            # Turn 2: Cache avalanche (0% hit, 50k rebuild -> ~$0.195) + repeat #2
            {
                "type": "assistant",
                "sessionId": "scan-sess",
                "timestamp": 1020.0,
                "message": {
                    "model": "claude-sonnet-4-5",
                    "content": same_tool,
                    "usage": {
                        "input_tokens": 2_000,
                        "cache_read_input_tokens": 0,
                        "cache_creation_input_tokens": 48_000,
                        "output_tokens": 500,
                    },
                },
            },
            # Turn 3: Repeat #3 of same tool call -> Loop Fuse!
            {
                "type": "assistant",
                "sessionId": "scan-sess",
                "timestamp": 1040.0,
                "message": {
                    "model": "claude-sonnet-4-5",
                    "content": same_tool,
                    "usage": {"input_tokens": 5_000, "cache_read_input_tokens": 45_000, "output_tokens": 500},
                },
            },
        ]
        log_file.write_text("\n".join(json.dumps(t) for t in turns) + "\n", encoding="utf-8")

        # (A) Loop fuse + Cache Avalanche with shared CircuitBreaker
        loop_breaker = CircuitBreaker(
            "scan-loop",
            config=FuseConfig(max_cost=10.0, max_rate_per_min=0.0, max_loop=3),
            base_dir=tmp_path,
            engine=PricingEngine(load_env=False),
        )
        summary_loop, events_loop = scan_jsonl_file(
            log_file, breaker=loop_breaker, status_stream=io.StringIO()
        )
        assert len(events_loop) == 3
        assert summary_loop.cache_avalanche_count == 1
        assert loop_breaker.tripped is True
        assert loop_breaker.state.reason is FuseReason.LOOP_DETECTED

        # (B) Budget fuse with shared CircuitBreaker (max_cost=$0.10)
        budget_breaker = CircuitBreaker(
            "scan-budget",
            config=FuseConfig(max_cost=0.10, max_rate_per_min=0.0, max_loop=10),
            base_dir=tmp_path,
            engine=PricingEngine(load_env=False),
        )
        summary_budget, _ = scan_jsonl_file(log_file, breaker=budget_breaker)
        assert budget_breaker.tripped is True
        assert budget_breaker.state.reason is FuseReason.BUDGET_EXCEEDED
        assert summary_budget.total_cost_usd > 0.10

    def test_watch_paths_follow_realtime_tailing(self, tmp_path: Path) -> None:
        watch_dir = tmp_path / "live_logs"
        watch_dir.mkdir()
        live_file = watch_dir / "live.jsonl"

        def make_line(idx: int) -> str:
            return (
                json.dumps(
                    {
                        "type": "assistant",
                        "sessionId": "live-sess",
                        "timestamp": 2000.0 + idx * 10,
                        "message": {
                            "model": "claude-haiku-4-5",
                            "content": [{"type": "text", "text": f"step {idx}"}],
                            "usage": {"input_tokens": 1_000, "output_tokens": 200},
                        },
                    }
                )
                + "\n"
            )

        # Seed with 1 initial line before starting follow watcher
        live_file.write_text(make_line(1), encoding="utf-8")

        received: list[RequestEvent] = []
        got_three = threading.Event()
        got_initial = threading.Event()
        stop_event = threading.Event()
        result_holder: dict[str, object] = {}

        def on_ev(ev: RequestEvent, _dec: object) -> None:
            received.append(ev)
            if len(received) >= 1:
                got_initial.set()
            if len(received) >= 3:
                got_three.set()

        def runner() -> None:
            result_holder["summary"] = watch_paths(
                watch_dir,
                config=FuseConfig(max_cost=5.0, max_rate_per_min=0.0, max_loop=5),
                session_id="live-tail-sess",
                base_dir=tmp_path,
                follow=True,
                poll_interval=0.02,
                stop_event=stop_event,
                status_stream=io.StringIO(),
                on_event=on_ev,
            )

        worker = threading.Thread(target=runner, daemon=True)
        worker.start()
        try:
            assert got_initial.wait(timeout=2.0), "Watcher did not consume initial line"

            # Dynamically append 2 more lines while watcher is tailing
            with open(live_file, "a", encoding="utf-8") as fh:
                fh.write(make_line(2))
                fh.flush()
                time.sleep(0.03)
                fh.write(make_line(3))
                fh.flush()

            assert got_three.wait(timeout=3.0), f"Expected 3 live events, got {len(received)}"
        finally:
            stop_event.set()
            worker.join(timeout=3.0)

        assert not worker.is_alive(), "watch_paths thread did not exit cleanly on stop_event"
        assert len(received) == 3
        summary = result_holder["summary"]
        assert getattr(summary, "request_count") == 3


# --------------------------------------------------------------------------- #
# 3. Claude Code & Codex Hook Engine
# --------------------------------------------------------------------------- #


class TestHookEngine:
    """Verify stateless hook invocations, transcript cursor ingestion, and warn-only."""

    def test_claude_code_pre_tool_use_blocks_on_third_identical_call(
        self, tmp_path: Path
    ) -> None:
        cfg = FuseConfig(max_cost=5.0, max_rate_per_min=0.0, max_loop=3)
        payload = {
            "session_id": "hook-cc-loop",
            "hook_event_name": "PreToolUse",
            "tool_name": "Bash",
            "tool_input": {"command": "pytest tests/test_broken.py"},
        }

        r1 = handle_hook_payload(payload, config=cfg, base_dir=tmp_path, now=100.0)
        assert r1["decision"] == "allow"
        assert r1["continue"] is True

        r2 = handle_hook_payload(payload, config=cfg, base_dir=tmp_path, now=105.0)
        assert r2["decision"] == "allow"
        assert r2["continue"] is True

        # 3rd stateless invocation rehydrates from tmp_path and blocks!
        r3 = handle_hook_payload(payload, config=cfg, base_dir=tmp_path, now=110.0)
        assert r3["decision"] == "block"
        assert r3["continue"] is False
        assert r3["hookSpecificOutput"]["permissionDecision"] == "deny"
        assert r3["hookSpecificOutput"]["hookEventName"] == "PreToolUse"
        assert r3["fusetap"]["tripped"] is True
        assert r3["fusetap"]["reason"] == "loop_detected"

        # Stop hook on tripped session also reflects open fuse
        r_stop = handle_hook_payload(
            {"session_id": "hook-cc-loop", "hook_event_name": "Stop"},
            config=cfg,
            base_dir=tmp_path,
            now=115.0,
        )
        assert r_stop["decision"] == "block"
        assert r_stop["continue"] is False

    def test_post_tool_use_failure_and_codex_run_hook_stdin(self, tmp_path: Path) -> None:
        cfg = FuseConfig(max_cost=5.0, max_rate_per_min=0.0, max_loop=3)

        # 3x identical PostToolUseFailure trips error loop
        fail_payload = {
            "session_id": "hook-fail-loop",
            "hook_event_name": "PostToolUseFailure",
            "tool_name": "Bash",
            "tool_input": {"command": "npm run build"},
            "error": "Error: TS2322 Type 'string' is not assignable to type 'number'",
        }
        assert handle_hook_payload(fail_payload, config=cfg, base_dir=tmp_path, now=10.0)["decision"] == "allow"
        assert handle_hook_payload(fail_payload, config=cfg, base_dir=tmp_path, now=20.0)["decision"] == "allow"
        r3 = handle_hook_payload(fail_payload, config=cfg, base_dir=tmp_path, now=30.0)
        assert r3["decision"] == "block"
        assert r3["continue"] is False
        assert r3["fusetap"]["reason"] == "loop_detected"

        # Codex-style hook payload via run_hook_stdin (3 identical shell commands)
        codex_payload = json.dumps(
            {
                "session_id": "hook-codex-stdin",
                "event": "before_tool_call",
                "command": "cargo check --all-targets",
            }
        )
        outputs: list[dict[str, object]] = []
        for _ in range(3):
            out_buf = io.StringIO()
            rc = run_hook_stdin(
                config=cfg,
                base_dir=tmp_path,
                stdin=io.StringIO(codex_payload),
                stdout=out_buf,
            )
            assert rc == 0
            outputs.append(json.loads(out_buf.getvalue()))

        assert outputs[0]["decision"] == "allow"
        assert outputs[1]["decision"] == "allow"
        assert outputs[2]["decision"] == "block"
        assert outputs[2]["continue"] is False
        assert outputs[2]["hookSpecificOutput"]["permissionDecision"] == "deny"

    def test_transcript_incremental_ingestion_without_double_counting_and_warn_only(
        self, tmp_path: Path
    ) -> None:
        transcript = tmp_path / "claude_transcript.jsonl"
        # Each turn: 100k input on claude-sonnet-4-5 = $0.30
        def turn_line(idx: int) -> str:
            return (
                json.dumps(
                    {
                        "type": "assistant",
                        "sessionId": "hook-transcript",
                        "timestamp": 500.0 + idx * 15,
                        "message": {
                            "model": "claude-sonnet-4-5",
                            "content": [{"type": "text", "text": f"turn {idx}"}],
                            "usage": {"input_tokens": 100_000, "output_tokens": 0},
                        },
                    }
                )
                + "\n"
            )

        transcript.write_text(turn_line(1), encoding="utf-8")
        cfg = FuseConfig(max_cost=0.50, max_rate_per_min=0.0, max_loop=10)

        # Call 1: ingests turn 1 ($0.30 < $0.50)
        res1 = handle_hook_payload(
            {
                "session_id": "hook-transcript",
                "hook_event_name": "PreToolUse",
                "transcript_path": str(transcript),
                "tool_name": "Read",
                "tool_input": {"file_path": "a.py"},
            },
            config=cfg,
            base_dir=tmp_path,
            now=510.0,
        )
        assert res1["decision"] == "allow"
        assert res1["fusetap"]["total_cost_usd"] == pytest.approx(0.30)

        # Call 2 WITHOUT new transcript lines: cursor prevents double counting ($0.30 stays $0.30!)
        res2 = handle_hook_payload(
            {
                "session_id": "hook-transcript",
                "hook_event_name": "PreToolUse",
                "transcript_path": str(transcript),
                "tool_name": "Read",
                "tool_input": {"file_path": "b.py"},
            },
            config=cfg,
            base_dir=tmp_path,
            now=520.0,
        )
        assert res2["decision"] == "allow"
        assert res2["fusetap"]["total_cost_usd"] == pytest.approx(0.30)

        # Append turn 2 (+$0.30 -> $0.60 >= $0.50 max_cost) -> Call 3 ingests delta & blocks!
        with open(transcript, "a", encoding="utf-8") as fh:
            fh.write(turn_line(2))

        res3 = handle_hook_payload(
            {
                "session_id": "hook-transcript",
                "hook_event_name": "PreToolUse",
                "transcript_path": str(transcript),
                "tool_name": "Read",
                "tool_input": {"file_path": "c.py"},
            },
            config=cfg,
            base_dir=tmp_path,
            now=535.0,
        )
        assert res3["decision"] == "block"
        assert res3["continue"] is False
        assert res3["fusetap"]["total_cost_usd"] == pytest.approx(0.60)
        assert res3["fusetap"]["reason"] == "budget_exceeded"

        # Verify ledger didn't duplicate transcript events
        ingested_with_cost = [
            e for e in load_events("hook-transcript", base_dir=tmp_path) if e.cost.total_cost > 0
        ]
        assert len(ingested_with_cost) == 2

        # warn_only=True on same over-budget session allows execution with systemMessage warning
        warn_cfg = FuseConfig(max_cost=0.50, max_rate_per_min=0.0, max_loop=2, warn_only=True)
        res_warn = handle_hook_payload(
            {
                "session_id": "hook-transcript",
                "hook_event_name": "PreToolUse",
                "tool_name": "Read",
                "tool_input": {"file_path": "d.py"},
            },
            config=warn_cfg,
            base_dir=tmp_path,
            now=540.0,
        )
        assert res_warn["decision"] == "allow"
        assert res_warn["continue"] is True
        assert "systemMessage" in res_warn and "[FuseTap]" in res_warn["systemMessage"]
