"""Command-line interface for FuseTap (stdlib ``argparse`` only).

Subcommands:
* ``fusetap proxy``   — start local transparent circuit-breaker reverse proxy
* ``fusetap watch``   — scan or live-tail local coding-agent JSONL session logs
* ``fusetap hook``    — process Claude Code / Codex hook JSON from stdin
* ``fusetap receipt`` — render shareable monospace ASCII billing receipt
* ``fusetap status``  — inspect one session or list ``--all`` sessions
* ``fusetap reset``   — re-arm a tripped session fuse
* ``fusetap demo``    — run deterministic end-to-end demo & print ASCII receipt
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Sequence

from . import __version__
from .breaker import CircuitBreaker
from .ledger import (
    events_path,
    fuse_state_path,
    get_latest_session_id,
    list_sessions,
    reset_fuse_state,
    sanitize_session_id,
    summarize_session,
)
from .models import FuseConfig
from .pricing import PricingEngine
from .receipt import (
    generate_demo_session,
    render_receipt,
    render_sessions_table,
    render_status,
)


# --------------------------------------------------------------------------- #
# Argument helpers
# --------------------------------------------------------------------------- #


def _positive_width(value: str) -> int:
    """argparse type for --width: a receipt needs at least one column."""
    width = int(value)
    if width <= 0:
        raise argparse.ArgumentTypeError(
            f"receipt width must be a positive integer, got {width}"
        )
    return width


def _add_fuse_args(parser: argparse.ArgumentParser, *, include_avalanche_trip: bool = False) -> None:
    """Attach standard circuit-breaker threshold arguments to ``parser``."""
    parser.add_argument(
        "--max-cost",
        type=float,
        default=5.0,
        metavar="USD",
        help="Session USD budget limit; <= 0 disables (default: 5.0)",
    )
    parser.add_argument(
        "--max-rate-per-min",
        "--max-rate",
        dest="max_rate_per_min",
        type=float,
        default=1.0,
        metavar="USD_PER_MIN",
        help="Sliding-window USD/min burn-rate limit; <= 0 disables (default: 1.0)",
    )
    parser.add_argument(
        "--max-loop",
        type=int,
        default=3,
        metavar="N",
        help="Consecutive identical requests/tool-calls/errors before tripping (default: 3)",
    )
    parser.add_argument(
        "--warn-only",
        action="store_true",
        help="Record alerts and trip state without blocking requests",
    )
    if include_avalanche_trip:
        parser.add_argument(
            "--trip-on-avalanche",
            action="store_true",
            help="Trip the circuit breaker when a prompt-cache avalanche is detected",
        )


def _add_home_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--home",
        type=Path,
        default=None,
        metavar="DIR",
        help="FuseTap ledger home directory (overrides $FUSETAP_HOME, default: ~/.fusetap)",
    )


def _build_fuse_config(args: argparse.Namespace) -> FuseConfig:
    """Build a :class:`FuseConfig` from parsed CLI args.

    Values ``<= 0`` disable ``max_cost`` / ``max_rate_per_min`` (stored as
    ``0.0`` per :class:`FuseConfig` convention).
    """
    raw_cost = getattr(args, "max_cost", 5.0)
    raw_rate = getattr(args, "max_rate_per_min", 1.0)
    max_cost = float(raw_cost) if (raw_cost is not None and raw_cost > 0) else 0.0
    max_rate = float(raw_rate) if (raw_rate is not None and raw_rate > 0) else 0.0
    return FuseConfig(
        max_cost=max_cost,
        max_rate_per_min=max_rate,
        max_loop=int(getattr(args, "max_loop", 3)),
        warn_only=bool(getattr(args, "warn_only", False)),
        trip_on_cache_avalanche=bool(getattr(args, "trip_on_avalanche", False)),
    )


def _resolve_target_session(
    args: argparse.Namespace, *, require_existing: bool = True
) -> tuple[str | None, str | None]:
    """Resolve ``(session_id, error_message)`` from positional or ``--session`` or latest."""
    explicit = getattr(args, "session_opt", None) or getattr(args, "session_id", None)
    base_dir: Path | None = getattr(args, "home", None)
    if explicit:
        sid = sanitize_session_id(explicit)
        if require_existing and not (
            events_path(sid, base_dir).is_file() or fuse_state_path(sid, base_dir).is_file()
        ):
            return None, f"Session '{sid}' not found."
        return sid, None

    latest = get_latest_session_id(base_dir)
    if not latest:
        return None, "No FuseTap sessions found. Run 'fusetap demo' or start 'fusetap proxy'."
    return latest, None


# --------------------------------------------------------------------------- #
# Subcommand handlers
# --------------------------------------------------------------------------- #


def _cmd_proxy(args: argparse.Namespace) -> int:
    from .proxy import ProxyConfig, run_proxy

    session_id = sanitize_session_id(
        args.session or datetime.now().strftime("proxy-%Y%m%d-%H%M%S")
    )
    fuse_cfg = _build_fuse_config(args)
    engine = (
        PricingEngine(multiplier=args.multiplier)
        if args.multiplier is not None
        else None
    )
    breaker = CircuitBreaker.from_ledger(
        session_id,
        config=fuse_cfg,
        base_dir=args.home,
        engine=engine,
    )
    proxy_cfg = ProxyConfig(
        host=args.host,
        port=args.port,
        upstream=args.upstream,
        openai_upstream=args.openai_upstream,
        anthropic_upstream=args.anthropic_upstream,
    )
    rc = run_proxy(proxy_cfg, breaker)
    return int(rc) if isinstance(rc, int) else 0


def _cmd_watch(args: argparse.Namespace) -> int:
    from .watcher import watch_paths

    fuse_cfg = _build_fuse_config(args)
    summary = watch_paths(
        args.paths,
        config=fuse_cfg,
        session_id=args.session,
        base_dir=args.home,
        follow=bool(args.follow),
        poll_interval=float(args.poll_interval),
    )
    if args.receipt:
        print(render_receipt(summary, width=args.width))
    return 0


def _cmd_hook(args: argparse.Namespace) -> int:
    from .watcher import run_hook_stdin

    fuse_cfg = _build_fuse_config(args)
    rc = run_hook_stdin(
        config=fuse_cfg,
        session_id=args.session,
        base_dir=args.home,
    )
    return int(rc) if isinstance(rc, int) else 0


def _cmd_receipt(args: argparse.Namespace) -> int:
    sid, err = _resolve_target_session(args, require_existing=True)
    if err or not sid:
        print(f"fusetap receipt: {err}", file=sys.stderr)
        return 1
    summary = summarize_session(sid, base_dir=args.home)
    if args.json:
        print(json.dumps(summary.to_dict(), indent=2))
    else:
        print(render_receipt(summary, width=args.width))
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    if args.all:
        sids = list_sessions(args.home)
        summaries = [summarize_session(s, base_dir=args.home) for s in sids]
        if args.json:
            print(json.dumps([s.to_dict() for s in summaries], indent=2))
        else:
            print(render_sessions_table(summaries))
        return 0

    sid, err = _resolve_target_session(args, require_existing=True)
    if err or not sid:
        print(f"fusetap status: {err}", file=sys.stderr)
        return 1
    summary = summarize_session(sid, base_dir=args.home)
    if args.json:
        print(json.dumps(summary.to_dict(), indent=2))
    else:
        print(render_status(summary))
    return 0


def _cmd_reset(args: argparse.Namespace) -> int:
    explicit = args.session_opt or args.session_id
    if explicit:
        sid = sanitize_session_id(explicit)
    else:
        latest = get_latest_session_id(args.home)
        if not latest:
            print("fusetap reset: No FuseTap sessions found to reset.", file=sys.stderr)
            return 1
        sid = latest

    state = reset_fuse_state(sid, base_dir=args.home)
    print(
        f"Fuse reset for session '{state.session_id}' "
        f"(status: ARMED, resets: {state.reset_count}, total spend: ${state.total_cost_usd:.4f})."
    )
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    summary = generate_demo_session(
        base_dir=args.home,
        session_id=args.session,
        persist=not args.no_save,
    )
    if args.json:
        print(json.dumps(summary.to_dict(), indent=2))
    else:
        print(render_receipt(summary, width=args.width))
    return 0


# --------------------------------------------------------------------------- #
# Parser Builder & Entry Point
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level ``fusetap`` :class:`argparse.ArgumentParser`."""
    parser = argparse.ArgumentParser(
        prog="fusetap",
        description="FuseTap — local zero-DB circuit breaker & prompt-cache billing receipt for coding agents.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"fusetap {__version__}",
    )
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    # 1. fusetap proxy
    p_proxy = sub.add_parser(
        "proxy",
        help="Run local transparent reverse proxy with real-time cost & loop fuses",
        description="Start the local HTTP circuit-breaker proxy for Anthropic & OpenAI APIs.",
    )
    p_proxy.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p_proxy.add_argument("--port", type=int, default=8787, help="Bind port (default: 8787)")
    p_proxy.add_argument(
        "--upstream",
        default="",
        help="Single upstream base URL override for all requests (default: provider-routed)",
    )
    p_proxy.add_argument(
        "--openai-upstream",
        default="https://api.openai.com",
        help="Upstream URL for OpenAI endpoints (default: https://api.openai.com)",
    )
    p_proxy.add_argument(
        "--anthropic-upstream",
        default="https://api.anthropic.com",
        help="Upstream URL for Anthropic endpoints (default: https://api.anthropic.com)",
    )
    p_proxy.add_argument(
        "--session",
        default=None,
        help="Session ID (default: auto-generated proxy-YYYYMMDD-HHMMSS)",
    )
    _add_fuse_args(p_proxy, include_avalanche_trip=True)
    p_proxy.add_argument(
        "--multiplier",
        type=float,
        default=None,
        help="Optional global price multiplier override (e.g. relay discount/markup)",
    )
    _add_home_arg(p_proxy)
    p_proxy.set_defaults(_handler=_cmd_proxy)

    # 2. fusetap watch
    p_watch = sub.add_parser(
        "watch",
        help="Scan or tail coding-agent JSONL logs (Claude Code, Codex, AGY)",
        description="Monitor local JSONL agent transcripts for cost burn, cache avalanches, and loops.",
    )
    p_watch.add_argument(
        "paths",
        nargs="+",
        help="File, directory, or glob paths to JSONL session logs",
    )
    p_watch.add_argument(
        "-f",
        "--follow",
        action="store_true",
        help="Follow log files in real time (tail -f mode)",
    )
    p_watch.add_argument("--session", default=None, help="Target FuseTap session ID override")
    _add_fuse_args(p_watch, include_avalanche_trip=True)
    p_watch.add_argument(
        "--poll-interval",
        type=float,
        default=0.25,
        help="File polling interval in seconds when --follow is set (default: 0.25)",
    )
    p_watch.add_argument(
        "--receipt",
        action="store_true",
        help="Print ASCII billing receipt after scanning/watching completes",
    )
    p_watch.add_argument(
        "--width",
        type=_positive_width,
        default=60,
        help="Receipt character width when --receipt is set (default: 60)",
    )
    _add_home_arg(p_watch)
    p_watch.set_defaults(_handler=_cmd_watch)

    # 3. fusetap hook
    p_hook = sub.add_parser(
        "hook",
        help="Run as a Claude Code / Codex PreToolUse or PostToolUse JSON stdin hook",
        description="Evaluate a coding-agent hook event from stdin and emit allow/block JSON to stdout.",
    )
    p_hook.add_argument("--session", default=None, help="Override session ID from hook payload")
    _add_fuse_args(p_hook, include_avalanche_trip=True)
    _add_home_arg(p_hook)
    p_hook.set_defaults(_handler=_cmd_hook)

    # 4. fusetap receipt
    p_receipt = sub.add_parser(
        "receipt",
        help="Render shareable monospace ASCII billing receipt for a session",
        description="Print a monospace ASCII cost & prompt-cache diagnostic receipt.",
    )
    p_receipt.add_argument(
        "session_id",
        nargs="?",
        default=None,
        help="Session ID (defaults to most recent session)",
    )
    p_receipt.add_argument(
        "--session",
        dest="session_opt",
        default=None,
        help="Session ID (optional flag alias)",
    )
    p_receipt.add_argument(
        "--width",
        type=_positive_width,
        default=60,
        help="Strict receipt character width (default: 60)",
    )
    p_receipt.add_argument(
        "--json",
        action="store_true",
        help="Output SessionSummary as JSON instead of ASCII receipt",
    )
    _add_home_arg(p_receipt)
    p_receipt.set_defaults(_handler=_cmd_receipt)

    # 5. fusetap status
    p_status = sub.add_parser(
        "status",
        help="Show session fuse status or list all sessions",
        description="Display compact fuse & cost status for a session, or --all sessions.",
    )
    p_status.add_argument(
        "session_id",
        nargs="?",
        default=None,
        help="Session ID (defaults to most recent session)",
    )
    p_status.add_argument(
        "--session",
        dest="session_opt",
        default=None,
        help="Session ID (optional flag alias)",
    )
    p_status.add_argument(
        "--all",
        action="store_true",
        help="List all recorded sessions in an aligned table",
    )
    p_status.add_argument(
        "--json",
        action="store_true",
        help="Output status as JSON",
    )
    _add_home_arg(p_status)
    p_status.set_defaults(_handler=_cmd_status)

    # 6. fusetap reset
    p_reset = sub.add_parser(
        "reset",
        help="Reset (re-arm) a tripped circuit breaker for a session",
        description="Clear the tripped fuse state for a session while preserving cumulative spend history.",
    )
    p_reset.add_argument(
        "session_id",
        nargs="?",
        default=None,
        help="Session ID to reset (defaults to most recent session)",
    )
    p_reset.add_argument(
        "--session",
        dest="session_opt",
        default=None,
        help="Session ID to reset (optional flag alias)",
    )
    _add_home_arg(p_reset)
    p_reset.set_defaults(_handler=_cmd_reset)

    # 7. fusetap demo
    p_demo = sub.add_parser(
        "demo",
        help="Generate a realistic 10-turn coding-agent session & print ASCII receipt",
        description="Simulate prompt caching, a cache avalanche, a 3x pytest loop trip, and 429 stop-loss.",
    )
    p_demo.add_argument(
        "--session",
        default="demo-coding-agent",
        help="Demo session ID (default: demo-coding-agent)",
    )
    p_demo.add_argument(
        "--width",
        type=_positive_width,
        default=60,
        help="Strict receipt character width (default: 60)",
    )
    p_demo.add_argument(
        "--no-save",
        action="store_true",
        help="Run purely in memory without writing to ~/.fusetap",
    )
    p_demo.add_argument(
        "--json",
        action="store_true",
        help="Output demo SessionSummary as JSON",
    )
    _add_home_arg(p_demo)
    p_demo.set_defaults(_handler=_cmd_demo)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning process exit code."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    handler = getattr(args, "_handler", None)
    if handler is None:
        parser.print_help()
        return 0
    try:
        return int(handler(args))
    except KeyboardInterrupt:
        return 130


__all__ = ["build_parser", "main"]
