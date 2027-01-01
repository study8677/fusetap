"""Command-line interface for FuseTap (stdlib ``argparse`` only).

Subcommands:
* ``fusetap run``     — wrap a child command in a private loopback proxy
* ``fusetap proxy``   — start local transparent circuit-breaker reverse proxy
* ``fusetap watch``   — scan or live-tail local coding-agent JSONL session logs
* ``fusetap hook``    — process Claude Code / Codex hook JSON from stdin
* ``fusetap receipt`` — render shareable monospace ASCII billing receipt
* ``fusetap status``  — inspect one session or list ``--all`` sessions
* ``fusetap export``  — export checked journal events as JSONL
* ``fusetap reset``   — re-arm a tripped session fuse
* ``fusetap demo``    — run deterministic end-to-end demo & print ASCII receipt
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sqlite3
import sys
from contextlib import suppress
from datetime import datetime
from pathlib import Path
from typing import Sequence

from . import __version__
from .breaker import CircuitBreaker
from .ledger import (
    events_path,
    get_fusetap_dir,
    get_sessions_dir,
    list_sessions,
    summarize_session,
)
from .models import FuseConfig
from .pricing import PricingEngine
from .receipt import (
    _fmt_usd,
    generate_demo_session,
    render_receipt,
    render_sessions_table,
    render_status,
)


# --------------------------------------------------------------------------- #
# Argument helpers
# --------------------------------------------------------------------------- #


def _add_fuse_args(parser: argparse.ArgumentParser, *, include_avalanche_trip: bool = False, positive_budget: bool = False) -> None:
    """Attach standard circuit-breaker threshold arguments to ``parser``."""
    parser.add_argument(
        "--max-cost",
        type=float,
        default=5.0,
        metavar="USD",
        help=("Session USD budget must be positive (default 5.0)" if positive_budget
              else "Session USD budget limit (default 5.0, 0 disables)"),
    )
    parser.add_argument(
        "--max-rate-per-min",
        "--max-rate",
        dest="max_rate_per_min",
        type=float,
        default=1.0,
        metavar="USD_PER_MIN",
        help="Sliding-window USD/min burn-rate limit; 0 disables (default: 1.0)",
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


def _home_path(value: str) -> Path:
    if not value.strip():
        raise argparse.ArgumentTypeError("Expected a non-empty home directory")
    return Path(value)


def _add_home_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--home",
        type=_home_path,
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
    if not all(math.isfinite(v) and v >= 0 for v in (raw_cost, raw_rate)):
        raise ValueError("cost and rate must be finite and nonnegative")
    max_cost = float(raw_cost) if (raw_cost is not None and raw_cost > 0) else 0.0
    max_rate = float(raw_rate) if (raw_rate is not None and raw_rate > 0) else 0.0
    return FuseConfig(
        max_cost=max_cost,
        max_rate_per_min=max_rate,
        max_loop=int(getattr(args, "max_loop", 3)),
        warn_only=bool(getattr(args, "warn_only", False)),
        trip_on_cache_avalanche=bool(getattr(args, "trip_on_avalanche", False)),
    )


def _validate_session_id(sid: str) -> None:
    # IDs are hashed, so existing names with Unicode and interior slashes
    # remain usable. Reject ambiguous paths and terminal control characters.
    if (not sid.strip() or not sid.isprintable() or len(sid) > 128
            or any(part in ("", ".", "..") for part in sid.replace("\\", "/").split("/"))):
        raise ValueError("Invalid session ID: use 1-128 printable characters without path traversal")


def _sessions(home):
    sessions = list_sessions(home, strict=True)
    if not sessions:
        raise ValueError("No FuseTap sessions found. Run 'fusetap demo' or start 'fusetap proxy'.")
    return sessions


def _resolve_target_session(args: argparse.Namespace) -> str:
    if args.session_opt is not None and args.session_id is not None:
        raise ValueError("Specify the session ID only once")
    sid = args.session_opt if args.session_opt is not None else args.session_id
    if sid is None:
        if args.command == "export":
            raise ValueError("export requires a session ID")
        sid = _sessions(args.home)[0]
    else:
        # Discovered IDs already match their hashed session directories.
        _validate_session_id(sid)
    if not events_path(sid, args.home).is_file():
        raise ValueError(f"Session '{sid}' not found or unreadable")
    return sid


def _report(sid, home):
    summary = summarize_session(sid, base_dir=home)
    if not summary.storage.get("event_count"):
        raise ValueError(f"Empty session '{sid}': no events recorded")
    return summary


# --------------------------------------------------------------------------- #
# Subcommand handlers
# --------------------------------------------------------------------------- #


def _engine(args):
    engine = PricingEngine(multiplier=getattr(args, "multiplier", None),
                           pricing_file=args.home / "pricing.json" if args.home else None)
    if engine.errors:
        raise ValueError(", ".join(engine.errors))
    return engine


def _cmd_run(args):
    import signal
    import subprocess
    import uuid
    from .proxy import FuseTapProxyServer, ProxyConfig, shutdown_signals

    command = args.child[1:] if args.child[:1] == ["--"] else args.child
    if not command:
        raise ValueError("run requires a command after --")
    if args.max_cost <= 0:
        raise ValueError("run requires a positive budget")
    sid = "run-" + uuid.uuid4().hex
    breaker = CircuitBreaker(sid, _build_fuse_config(args), args.home, _engine(args))
    env = os.environ.copy()
    cfg = ProxyConfig(port=args.port, upstream=args.upstream, max_request_bytes=args.max_request_bytes)
    cfg.openai_upstream = env.get("OPENAI_BASE_URL") or cfg.openai_upstream
    cfg.anthropic_upstream = env.get("ANTHROPIC_BASE_URL") or cfg.anthropic_upstream
    cfg.google_upstream = (env.get("GOOGLE_GEMINI_BASE_URL") or env.get("GEMINI_API_BASE_URL")
                           or cfg.google_upstream)
    # Terminal job control already delivers Ctrl+C to the entire foreground
    # group. Give unattended commands a private group including their helpers.
    grouped = not sys.stdin.isatty()
    with shutdown_signals(interactive=not grouped) as signals, FuseTapProxyServer(cfg, breaker) as server:
        if signals:
            return 128 + signals[0]
        server.log(f"FuseTap {breaker.state.capability} {server.url} session={sid}")
        env.update(OPENAI_BASE_URL=server.url + "/v1", ANTHROPIC_BASE_URL=server.url,
                   GOOGLE_GEMINI_BASE_URL=server.url, GEMINI_API_BASE_URL=server.url)
        for key in ("no_proxy", "NO_PROXY"):
            env[key] = ",".join(filter(None, [env.get(key) or env.get(key.swapcase()), "127.0.0.1"]))
        with subprocess.Popen(command, env=env, start_new_session=grouped) as child:
            try:
                while not signals:
                    try:
                        child.wait(timeout=.1)
                        break
                    except subprocess.TimeoutExpired:
                        continue
                if signals:
                    if grouped:
                        with suppress(ProcessLookupError):
                            os.killpg(child.pid, signals[0])
                    else:
                        child.send_signal(signals[0])
                    try:
                        child.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        pass
            finally:
                # Helpers can outlive the group leader even on a normal exit.
                if grouped:
                    with suppress(ProcessLookupError):
                        os.killpg(child.pid, signal.SIGKILL)
                elif child.poll() is None:
                    child.kill()
                code = child.wait()
    try:
        if not server.protected:
            server.log("警告：未确认代理接管，未观察到受保护的模型请求。")
        server.log(render_receipt(summarize_session(sid, args.home), base_dir=args.home))
    except Exception as exc:
        # Reporting is best effort once the child has exited.
        with suppress(OSError, ValueError):
            print(f"fusetap run: could not report final receipt: {exc}", file=sys.stderr)
    if code < 0:
        # Preserve POSIX signal termination after flushing the receipt.
        if -code not in (signal.SIGKILL, signal.SIGSTOP):
            signal.signal(-code, signal.SIG_DFL)
        os.kill(os.getpid(), -code)
    return code


def _cmd_proxy(args: argparse.Namespace) -> int:
    from .control import is_loopback
    from .proxy import ProxyConfig, run_proxy

    session_id = args.session or datetime.now().strftime("proxy-%Y%m%d-%H%M%S")
    fuse_cfg = _build_fuse_config(args)
    engine = _engine(args)
    breaker = CircuitBreaker.from_ledger(
        session_id,
        config=fuse_cfg,
        base_dir=args.home,
        engine=engine,
    )
    if args.host != "localhost" and not is_loopback(args.host):
        print("Warning: model forwarding is unauthenticated outside loopback.", file=sys.stderr)
    proxy_cfg = ProxyConfig(
        host=args.host,
        port=args.port,
        max_request_bytes=args.max_request_bytes,
        upstream=args.upstream,
        openai_upstream=args.openai_upstream,
        anthropic_upstream=args.anthropic_upstream,
        google_upstream=args.google_upstream,
    )
    rc = run_proxy(proxy_cfg, breaker)
    return int(rc) if isinstance(rc, int) else 0


def _cmd_watch(args: argparse.Namespace) -> int:
    from .watcher import _discover_jsonl_files, watch_paths

    if not math.isfinite(args.poll_interval) or args.poll_interval <= 0:
        raise ValueError("--poll-interval must be finite and positive")
    for path in args.paths:
        if not path.strip() or not (Path(path).expanduser().is_dir() or _discover_jsonl_files([path])):
            raise ValueError(f"Watch path not found or unreadable: {path!r}")

    fuse_cfg = _build_fuse_config(args)
    _engine(args)
    print("FuseTap OBSERVING", file=sys.stderr)
    summary = watch_paths(
        args.paths,
        config=fuse_cfg,
        session_id=args.session,
        base_dir=args.home,
        follow=bool(args.follow),
        from_end=args.follow and not args.from_start and any(Path(p).expanduser().is_dir() for p in args.paths),
        status_stream=sys.stderr,
        poll_interval=float(args.poll_interval),
    )
    if not args.follow and not (summary.counts or summary.blocked_count):
        raise ValueError("No session observations found in the supplied watch paths")
    if args.receipt:
        print(render_receipt(summary, width=args.width, base_dir=args.home))
    return 0


def _cmd_hook(args: argparse.Namespace) -> int:
    from .watcher import run_hook_stdin

    fuse_cfg = _build_fuse_config(args)
    _engine(args)
    rc = run_hook_stdin(
        config=fuse_cfg,
        session_id=args.session,
        base_dir=args.home,
    )
    return int(rc) if isinstance(rc, int) else 0


def _cmd_receipt(args: argparse.Namespace) -> int:
    summary = _report(_resolve_target_session(args), args.home)
    if args.json:
        print(json.dumps(summary.to_dict(), indent=2, allow_nan=False))
    else:
        print(render_receipt(summary, width=args.width, base_dir=args.home))
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    if args.all:
        if args.session_id is not None or args.session_opt is not None:
            raise ValueError("--all cannot be combined with a session ID")
        summaries = [_report(s, args.home) for s in _sessions(args.home)]
        if args.json:
            print(json.dumps([s.to_dict() for s in summaries], indent=2, allow_nan=False))
        else:
            print(render_sessions_table(summaries))
        return 0

    summary = _report(_resolve_target_session(args), args.home)
    if args.json:
        print(json.dumps(summary.to_dict(), indent=2, allow_nan=False))
    else:
        print(render_status(summary))
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    from tempfile import SpooledTemporaryFile
    from .storage import SessionStore

    sid = _resolve_target_session(args)
    store = SessionStore(get_fusetap_dir(args.home), sid)
    if args.output == "-":
        # Stage before stdout so a bad checksum cannot produce a partial export.
        with SpooledTemporaryFile(max_size=1 << 20) as out:
            store.write_jsonl(out, require_events=True)
            out.seek(0)
            for line in out:
                sys.stdout.write(line.decode("ascii"))
    else:
        dest = Path(args.output).expanduser()
        if not args.output.strip() or dest.is_dir() or dest.resolve().is_relative_to(
                get_sessions_dir(args.home).resolve()):
            raise ValueError("Export requires a file outside the sessions directory")
        store.export_jsonl(dest, overwrite=False, require_events=True)
    return 0


def _cmd_reset(args: argparse.Namespace) -> int:
    sid = _resolve_target_session(args)
    _report(sid, args.home)
    from .control import reset_session
    state = reset_session(sid, args.home)
    print(
        f"Fuse reset for session '{state.session_id}' "
        f"(status: ARMED, resets: {state.reset_count}, total spend: {_fmt_usd(state.total_cost_usd)})."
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
        print(render_receipt(summary, width=args.width, base_dir=args.home))
    return 0


# --------------------------------------------------------------------------- #
# Parser Builder & Entry Point
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level ``fusetap`` :class:`argparse.ArgumentParser`."""
    parser = argparse.ArgumentParser(
        prog="fusetap",
        description="FuseTap — local circuit breaker & prompt-cache billing receipt for coding agents.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"fusetap {__version__}",
    )
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    run = sub.add_parser("run", help="Run a command behind a private loopback proxy")
    _add_home_arg(run)
    _add_fuse_args(run, include_avalanche_trip=True, positive_budget=True)
    run.add_argument("--upstream", default="", help="Override all provider base URLs")
    run.add_argument("--port", type=int, default=0, help="Private loopback port (default: 0, automatic)")
    run.add_argument("child", nargs=argparse.REMAINDER)
    run.set_defaults(_handler=_cmd_run)

    # 1. fusetap proxy
    p_proxy = sub.add_parser(
        "proxy",
        help="Run local transparent reverse proxy with real-time cost & loop fuses",
        description="Start the local HTTP circuit-breaker proxy for Anthropic, OpenAI and Gemini APIs.",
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
    p_proxy.add_argument("--google-upstream", default="https://generativelanguage.googleapis.com")
    for command in (p_proxy, run):
        command.add_argument("--max-request-bytes", type=int, default=16 << 20,
                             help="Maximum wire and decoded generation request size (default: 16777216)")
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
        type=int,
        default=60,
        help="Receipt character width when --receipt is set (default: 60)",
    )
    p_watch.add_argument("--from-start", action="store_true")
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
        type=int,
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

    export = sub.add_parser("export", help="Export checksummed session events as JSONL")
    export.add_argument("session_id", nargs="?", help="Session ID")
    export.add_argument("--session", dest="session_opt", help="Session ID (flag alias)")
    export.add_argument("-o", "--output", default="-", metavar="FILE",
                        help="New JSONL file outside the ledger (default: stdout)")
    _add_home_arg(export)
    export.set_defaults(_handler=_cmd_export)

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
        type=int,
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
        if getattr(args, "session", None) is not None:
            _validate_session_id(args.session)
        if not 1 <= getattr(args, "width", 60) <= 4096:
            raise ValueError("--width must be between 1 and 4096")
        if not 0 <= getattr(args, "port", 0) <= 65535:
            raise ValueError("--port must be between 0 and 65535")
        if getattr(args, "max_request_bytes", 1) < 1:
            raise ValueError("--max-request-bytes must be positive")
        home = get_fusetap_dir(args.home)
        if home.exists() and not home.is_dir():
            raise ValueError(f"Ledger home is not a directory: {home}")
        return int(handler(args))
    except sqlite3.Error as exc:
        print(f"fusetap {args.command}: Cannot read or update SQLite database: {exc}", file=sys.stderr)
        return 1
    except (KeyError, IndexError, TypeError, AttributeError, OverflowError, RecursionError) as exc:
        print(f"fusetap {args.command}: Invalid input or damaged session data ({exc})", file=sys.stderr)
        return 1
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"fusetap {args.command}: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


__all__ = ["build_parser", "main"]
