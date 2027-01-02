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

    def test_sessions_table_distinguishes_long_equal_prefix_ids(self) -> None:
        alpha = SessionSummary(session_id="project-20270102-release-alpha", total_cost_usd=1.25)
        beta = SessionSummary(session_id="project-20270102-release-beta", total_cost_usd=2.50)

        forward = render_sessions_table([alpha, beta]).splitlines()
        reversed_lines = render_sessions_table([beta, alpha]).splitlines()

        assert len(forward) == 4
        assert len({len(line) for line in forward}) == 1
        assert all(0x20 <= ord(ch) <= 0x7E for line in forward for ch in line)

        session_w = len(forward[1].split("  ", 1)[0])
        assert session_w <= 26
        alpha_label = forward[2][:session_w].rstrip()
        beta_label = forward[3][:session_w].rstrip()
        assert alpha_label != beta_label
        assert alpha_label.endswith("alpha") and beta_label.endswith("beta")
        assert "$1.2500" in forward[2] and "$2.5000" in forward[3]

        # Row ordering follows input order and labels are stable across orders.
        assert reversed_lines[2][:session_w].rstrip() == beta_label
        assert reversed_lines[3][:session_w].rstrip() == alpha_label
        assert "$2.5000" in reversed_lines[2] and "$1.2500" in reversed_lines[3]

    def test_sessions_table_handles_different_prefixes_short_ids_and_empty(self) -> None:
        exact_26 = "a" * 26
        items = [
            SessionSummary(session_id="alpha-20270102-release-common", total_cost_usd=0.5),
            SessionSummary(session_id="beta-20270102-release-common", total_cost_usd=0.75),
            SessionSummary(session_id="short-id", total_cost_usd=0.1),
            SessionSummary(session_id=exact_26, total_cost_usd=0.2),
        ]
        lines = render_sessions_table(items).splitlines()
        assert len(lines) == 6
        assert len({len(line) for line in lines}) == 1
        assert all(0x20 <= ord(ch) <= 0x7E for line in lines for ch in line)

        session_w = len(lines[1].split("  ", 1)[0])
        labels = [line[:session_w].rstrip() for line in lines[2:]]
        assert labels[0] != labels[1]
        assert labels[0].startswith("alpha-") and labels[1].startswith("beta-")
        assert all(len(label) <= 26 for label in labels)
        assert labels[2] == "short-id"
        assert labels[3] == exact_26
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
