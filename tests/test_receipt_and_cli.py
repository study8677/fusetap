"""Tests for monospace ASCII billing receipts, demo session generator, and CLI."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from fusetap import __version__
from fusetap.cli import main
from fusetap.models import FuseReason, FuseState, SessionSummary
from fusetap.receipt import (
    _abbrev_model,
    generate_demo_session,
    render_receipt,
    render_sessions_table,
    render_status,
)


def _assert_strict_ascii_box(rendered: str, width: int) -> list[str]:
    lines = rendered.splitlines()
    assert len(lines) >= 20
    for idx, line in enumerate(lines):
        assert len(line) == width, f"Line {idx} length {len(line)} != {width}: {line!r}"
        assert all(
            0x20 <= ord(ch) <= 0x7E for ch in line
        ), f"Non-printable/non-ASCII char on line {idx}: {line!r}"
    return lines


# --------------------------------------------------------------------------- #
# 1. render_receipt strict monospace alignment & edge cases
# --------------------------------------------------------------------------- #


class TestReceiptRendering:
    """Verify strict column width & printable ASCII invariants across widths and edge cases."""

    @pytest.mark.parametrize("width", [44, 60, 80])
    def test_demo_receipt_alignment_across_widths(self, width: int) -> None:
        demo = generate_demo_session(persist=False)
        rendered = render_receipt(demo, width=width)
        lines = _assert_strict_ascii_box(rendered, width)
        assert any("FUSETAP" in line for line in lines)
        assert any("TRIPPED" in line for line in lines)

    @pytest.mark.parametrize("width", [44, 60, 80])
    def test_receipt_edge_cases_empty_long_names_unicode_and_warn_only(
        self, width: int
    ) -> None:
        # 1. Empty session (0 requests, no fuse state)
        empty = SessionSummary(session_id="empty-sess")
        empty_lines = _assert_strict_ascii_box(render_receipt(empty, width=width), width)
        assert any("no completed requests" in line for line in empty_lines)

        # 2. Very long names + Unicode/emoji/CJK/newlines + warn-only tripped state
        tricky = SessionSummary(
            session_id=" unicode-会话-🚀-" + ("x" * 100) + "\nnewline\ttab",
            started_at=1778751000.0,
            ended_at=1778754725.0,
            duration_sec=3725.0,  # > 1 hour (01:02:05)
            request_count=42,
            blocked_count=0,
            total_cost_usd=12.3456,
            total_input_tokens=1_250_000,
            total_output_tokens=95_000,
            total_cache_read_tokens=8_500_000,
            total_cache_creation_tokens=400_000,
            cache_hit_rate=0.8374,
            cache_savings_usd=21.5,
            cache_avalanche_count=3,
            estimated_stop_loss_usd=0.0,
            model_breakdown={
                "openrouter/anthropic/claude-opus-4-6-super-long-custom-relay-中转-🔥-20260514": {
                    "requests": 42,
                    "cost_usd": 12.3456,
                    "input_tokens": 1_250_000,
                    "output_tokens": 95_000,
                    "cache_read_tokens": 8_500_000,
                    "cache_creation_tokens": 400_000,
                    "cache_savings_usd": 21.5,
                }
            },
            top_turns=[
                {
                    "index": 5,
                    "timestamp": 1778751100.0,
                    "model": "claude-opus-4-6-中转-🔥-" + ("m" * 80),
                    "cost_usd": 4.5,
                    "cache_hit_rate": 0.0,
                    "alerts": ["cache_avalanche"],
                }
            ],
            fuse_state=FuseState(
                session_id="tricky",
                tripped=True,
                reason=FuseReason.BUDGET_EXCEEDED,
                warn_only=True,
                total_cost_usd=12.3456,
            ),
        )
        tricky_lines = _assert_strict_ascii_box(render_receipt(tricky, width=width), width)
        assert any("WARN-ONLY" in line for line in tricky_lines)

    @pytest.mark.parametrize("width", [44, 60])
    def test_receipt_disambiguates_colliding_model_names(self, width: int) -> None:
        forward_models = {
            "east/demo-small": {
                "requests": 2,
                "cost_usd": 0.8,
                "input_tokens": 1000,
                "output_tokens": 200,
            },
            "west/demo-small": {
                "requests": 1,
                "cost_usd": 0.4,
                "input_tokens": 500,
                "output_tokens": 100,
            },
            "solo/demo-other": {
                "requests": 3,
                "cost_usd": 1.2,
                "input_tokens": 2000,
                "output_tokens": 400,
            },
        }
        reversed_models = dict(reversed(list(forward_models.items())))

        def _model_rows(models: dict[str, dict[str, float | int]]) -> list[str]:
            summary = SessionSummary(
                session_id="model-collision",
                request_count=6,
                total_cost_usd=2.4,
                model_breakdown=models,
            )
            rendered = render_receipt(summary, width=width)
            _assert_strict_ascii_box(rendered, width)
            section = rendered.split("MODEL BREAKDOWN", 1)[1].split("TOKEN & COST SUMMARY", 1)[0]
            return [
                line for line in section.splitlines() if line.startswith("| ") and line.endswith(" |") and "..." not in line
            ][1:]

        forward_rows = _model_rows(forward_models)
        reversed_rows = _model_rows(reversed_models)
        assert forward_rows == reversed_rows
        assert len(forward_rows) == 3

        inner = width - 4
        fixed_mb = (4 + 7 + 9 + 6 + 4) if inner >= 44 else (3 + 6 + 8 + 6 + 4)
        model_w = max(4, inner - fixed_mb)
        labels = [row[2 : 2 + model_w].rstrip() for row in forward_rows]

        # Sorting stays by descending cost: solo/demo-other ($1.20), east ($0.80), west ($0.40).
        assert labels[0] == _abbrev_model("solo/demo-other", model_w)
        assert labels[0] == "demo-other"
        assert labels[1] != labels[2]
        assert len(set(labels)) == 3
        assert labels[1].startswith("east/") and labels[2].startswith("west/")
        assert "50.0%" in forward_rows[0] and "$1.2000" in forward_rows[0]
        assert "33.3%" in forward_rows[1] and "$0.8000" in forward_rows[1]
        assert "16.7%" in forward_rows[2] and "$0.4000" in forward_rows[2]

    def test_receipt_disambiguates_long_shared_prefix_models_at_width_44(self) -> None:
        summary = SessionSummary(
            session_id="deep-collision",
            request_count=2,
            total_cost_usd=0.6,
            model_breakdown={
                "same-prefix-east/demo-small": {"requests": 1, "cost_usd": 0.4, "input_tokens": 100},
                "same-prefix-west/demo-small": {"requests": 1, "cost_usd": 0.2, "input_tokens": 100},
            },
        )
        rendered = render_receipt(summary, width=44)
        _assert_strict_ascii_box(rendered, 44)
        section = rendered.split("MODEL BREAKDOWN", 1)[1].split("TOKEN & COST SUMMARY", 1)[0]
        rows = [
            line for line in section.splitlines() if line.startswith("| ") and line.endswith(" |") and "..." not in line
        ][1:]
        assert len(rows) == 2
        labels = [row[2:15].rstrip() for row in rows]
        assert labels[0] != labels[1]
        assert all(len(label) <= 13 for label in labels)
        assert "$0.4000" in rows[0] and "66.7%" in rows[0]
        assert "$0.2000" in rows[1] and "33.3%" in rows[1]

    @pytest.mark.parametrize("width", [44, 60])
    def test_receipt_disambiguates_non_ascii_colliding_models(self, width: int) -> None:
        forward_models = {
            "东/demo-small": {"requests": 2, "cost_usd": 0.8, "input_tokens": 1000},
            "西/demo-small": {"requests": 1, "cost_usd": 0.4, "input_tokens": 500},
            "solo/demo-other": {"requests": 3, "cost_usd": 1.2, "input_tokens": 2000},
        }
        reversed_models = dict(reversed(list(forward_models.items())))

        def _model_rows(models: dict[str, dict[str, float | int]]) -> list[str]:
            summary = SessionSummary(
                session_id="non-ascii-collision",
                request_count=6,
                total_cost_usd=2.4,
                model_breakdown=models,
            )
            rendered = render_receipt(summary, width=width)
            _assert_strict_ascii_box(rendered, width)
            section = rendered.split("MODEL BREAKDOWN", 1)[1].split("TOKEN & COST SUMMARY", 1)[0]
            return [
                line for line in section.splitlines() if line.startswith("| ") and line.endswith(" |") and "..." not in line
            ][1:]

        forward_rows = _model_rows(forward_models)
        reversed_rows = _model_rows(reversed_models)
        assert forward_rows == reversed_rows
        assert len(forward_rows) == 3

        inner = width - 4
        fixed_mb = (4 + 7 + 9 + 6 + 4) if inner >= 44 else (3 + 6 + 8 + 6 + 4)
        model_w = max(4, inner - fixed_mb)
        labels = [row[2 : 2 + model_w].rstrip() for row in forward_rows]
        assert labels[0] == "demo-other"
        assert labels[1] != labels[2]
        assert len(set(labels)) == 3
        assert all(len(label) <= model_w for label in labels)
        assert all(0x20 <= ord(ch) <= 0x7E for label in labels for ch in label)
        assert "$1.2000" in forward_rows[0] and "50.0%" in forward_rows[0]
        assert "$0.8000" in forward_rows[1] and "33.3%" in forward_rows[1]
        assert "$0.4000" in forward_rows[2] and "16.7%" in forward_rows[2]

    def test_generate_demo_session_determinism_and_status_helpers(self, tmp_path: Path) -> None:
        s1 = generate_demo_session(persist=False)
        s2 = generate_demo_session(base_dir=tmp_path, session_id="persisted-demo", persist=True)

        assert s1.request_count == 10
        assert s1.blocked_count == 2
        assert s1.cache_avalanche_count == 1
        assert s1.cache_savings_usd > 0.5
        assert s1.estimated_stop_loss_usd > 0.1
        assert s1.fuse_state is not None
        assert s1.fuse_state.tripped is True
        assert s1.fuse_state.reason is FuseReason.LOOP_DETECTED

        assert s2.total_cost_usd == pytest.approx(s1.total_cost_usd)
        assert s2.cache_savings_usd == pytest.approx(s1.cache_savings_usd)
        assert s2.estimated_stop_loss_usd == pytest.approx(s1.estimated_stop_loss_usd)

        status_card = render_status(s2)
        assert "persisted-demo" in status_card
        assert "TRIPPED: loop_detected" in status_card

        table = render_sessions_table([s2])
        assert "SESSION" in table and "persisted-demo" in table
        assert render_sessions_table([]) == "No FuseTap sessions found."


# --------------------------------------------------------------------------- #
# 2. CLI subcommands & python -m fusetap entry point
# --------------------------------------------------------------------------- #


class TestCLI:
    """Exercise all CLI subcommands cleanly against isolated tmp_path homes."""

    def test_cli_demo_receipt_status_and_reset_flow(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        home = tmp_path / "cli_home"

        # Empty home: receipt & status return non-zero with helpful message
        assert main(["receipt", "--home", str(home)]) == 1
        assert main(["status", "--home", str(home)]) == 1
        capsys.readouterr()

        # 1. fusetap demo (persisted to --home)
        rc_demo = main(["demo", "--session", "my-demo", "--width", "60", "--home", str(home)])
        assert rc_demo == 0
        out_demo = capsys.readouterr().out
        _assert_strict_ascii_box(out_demo.strip(), 60)

        # Create a second session for `status --all`
        assert main(["demo", "--session", "second-demo", "--json", "--home", str(home)]) == 0
        demo_json = json.loads(capsys.readouterr().out)
        assert demo_json["session_id"] == "second-demo"
        assert demo_json["request_count"] == 10

        # 2. fusetap receipt (explicit positional session_id + --width 44)
        assert main(["receipt", "my-demo", "--width", "44", "--home", str(home)]) == 0
        _assert_strict_ascii_box(capsys.readouterr().out.strip(), 44)

        # fusetap receipt --json
        assert main(["receipt", "--session", "my-demo", "--json", "--home", str(home)]) == 0
        rec_json = json.loads(capsys.readouterr().out)
        assert rec_json["session_id"] == "my-demo"

        # 3. fusetap status & status --all
        assert main(["status", "--session", "my-demo", "--home", str(home)]) == 0
        st_out = capsys.readouterr().out
        assert "TRIPPED: loop_detected" in st_out

        assert main(["status", "--all", "--home", str(home)]) == 0
        all_out = capsys.readouterr().out
        assert "my-demo" in all_out and "second-demo" in all_out

        assert main(["status", "--all", "--json", "--home", str(home)]) == 0
        all_json = json.loads(capsys.readouterr().out)
        assert len(all_json) == 2

        # 4. fusetap reset
        assert main(["reset", "--session", "my-demo", "--home", str(home)]) == 0
        reset_out = capsys.readouterr().out
        assert "ARMED" in reset_out and "resets: 1" in reset_out

        # Confirm status after reset is ARMED
        assert main(["status", "my-demo", "--home", str(home)]) == 0
        assert "Breaker Status  : ARMED" in capsys.readouterr().out

    def test_cli_watch_receipt_hook_and_version(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        home = tmp_path / "cli_watch_home"
        sample_log = tmp_path / "transcript.jsonl"
        sample_log.write_text(
            json.dumps(
                {
                    "type": "assistant",
                    "sessionId": "watched-cli",
                    "timestamp": 1778751000.0,
                    "message": {
                        "model": "claude-sonnet-4-5",
                        "content": [{"type": "text", "text": "done"}],
                        "usage": {
                            "input_tokens": 2_000,
                            "cache_read_input_tokens": 18_000,
                            "output_tokens": 500,
                        },
                    },
                }
            )
            + "\n",
            encoding="utf-8",
        )

        # 1. fusetap watch --receipt
        rc_w = main(
            ["watch", str(sample_log), "--receipt", "--width", "60", "--home", str(home)]
        )
        assert rc_w == 0
        _assert_strict_ascii_box(capsys.readouterr().out.strip(), 60)

        # 2. fusetap hook via stdin (3x identical PreToolUse -> block)
        hook_input = json.dumps(
            {
                "session_id": "cli-hook-sess",
                "hook_event_name": "PreToolUse",
                "tool_name": "Bash",
                "tool_input": {"command": "pytest"},
            }
        )
        decisions: list[str] = []
        for _ in range(3):
            monkeypatch.setattr(sys, "stdin", io.StringIO(hook_input))
            assert main(["hook", "--max-loop", "3", "--home", str(home)]) == 0
            resp = json.loads(capsys.readouterr().out)
            decisions.append(resp["decision"])
        assert decisions == ["allow", "allow", "block"]

        # 3. fusetap --version
        with pytest.raises(SystemExit) as exc_info:
            main(["--version"])
        assert exc_info.value.code == 0
        assert f"fusetap {__version__}" in capsys.readouterr().out

    def test_module_subprocess_demo_no_save(self, tmp_path: Path) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        env = dict(os.environ)
        env["PYTHONPATH"] = str(repo_root / "src")
        env["FUSETAP_HOME"] = str(tmp_path / "subproc_home")

        proc = subprocess.run(
            [sys.executable, "-m", "fusetap", "demo", "--no-save"],
            cwd=str(repo_root),
            env=env,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        _assert_strict_ascii_box(proc.stdout.strip(), 60)
        # --no-save must not create any session files in FUSETAP_HOME
        assert not (tmp_path / "subproc_home").exists()
