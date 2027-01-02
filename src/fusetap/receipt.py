"""Shareable monospace ASCII billing receipt, status renderers, and demo generator.

Every line produced by :func:`render_receipt` is guaranteed to contain only
1-column printable ASCII characters (``0x20``..``0x7E``) and have exact length
``len(line) == width`` so receipts align identically across terminals, fonts,
and screenshots.
"""

from __future__ import annotations

import hashlib
import re
import textwrap
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .breaker import CircuitBreaker
from .detector import compute_error_signature, compute_request_fingerprint
from .ledger import (
    NANO,
    events_path,
    summarize_events,
    summarize_session,
)
from .models import (
    ALERT_CACHE_AVALANCHE,
    ALERT_LOOP_DETECTED,
    FuseConfig,
    FuseReason,
    Provider,
    RequestEvent,
    SessionSummary,
    UsageRecord,
)
from .prefix import PrefixMonitor
from .pricing import PricingEngine

_DATE_SUFFIX_RE = re.compile(r"-(?:\d{8}|\d{4}-\d{2}-\d{2})$")


# --------------------------------------------------------------------------- #
# Pure-ASCII formatting primitives
# --------------------------------------------------------------------------- #


def _ascii_clean(text: Any) -> str:
    """Coerce ``text`` to single-line printable 1-column ASCII (0x20..0x7E)."""
    raw = str(text if text is not None else "")
    out: list[str] = []
    for ch in raw:
        code = ord(ch)
        if 0x20 <= code <= 0x7E:
            out.append(ch)
        elif ch in ("\t", "\n", "\r"):
            out.append(" ")
        else:
            out.append("?")
    return "".join(out)


def _trunc(text: str, max_len: int) -> str:
    """Truncate ``text`` cleanly with ``..`` so it never exceeds ``max_len``."""
    clean = _ascii_clean(text)
    if max_len <= 0:
        return ""
    if len(clean) <= max_len:
        return clean
    if max_len <= 2:
        return "." * max_len
    return clean[: max_len - 2] + ".."


def _rule(width: int, ch: str = "-") -> str:
    """Horizontal border line of exact ``width``."""
    fill = (_ascii_clean(ch) or "-")[0]
    if width <= 0:
        return ""
    if width == 1:
        return "+"
    return "+" + (fill * (width - 2)) + "+"


def _row(content: str, width: int) -> str:
    """Boxed content line ``| <content> |`` of exact ``width``."""
    if width <= 0:
        return ""
    if width < 4:
        return ("|" * width)[:width]
    inner = width - 4
    clean = _trunc(content, inner)
    return f"| {clean.ljust(inner)} |"


def _center_row(text: str, width: int) -> str:
    """Centered boxed line of exact ``width``."""
    if width < 4:
        return _row(text, width)
    inner = width - 4
    clean = _trunc(text, inner)
    pad_total = inner - len(clean)
    left = pad_total // 2
    right = pad_total - left
    return f"| {(' ' * left) + clean + (' ' * right)} |"


def _meta_row(label: str, value: str, width: int, label_w: int = 10) -> str:
    """Left-aligned ``Label     : value`` metadata row of exact ``width``."""
    if width < 4:
        return _row(f"{label}: {value}", width)
    inner = width - 4
    lw = min(label_w, max(4, inner // 3))
    prefix = f"{_trunc(label, lw).ljust(lw)}: "
    val = _trunc(value, max(0, inner - len(prefix)))
    return _row(prefix + val, width)


def _kv_row(label: str, value: str, width: int, colon_col: int = 24) -> str:
    """Key-value metric row with aligned ``:`` and right-aligned value."""
    if width < 4:
        return _row(f"{label}: {value}", width)
    inner = width - 4
    clean_label = _ascii_clean(label)
    clean_val = _ascii_clean(value)

    col = min(colon_col, max(8, inner // 2))
    if len(clean_label) <= col and (col + 2 + len(clean_val)) <= inner:
        prefix = f"{clean_label.ljust(col)}: "
        return _row(prefix + clean_val.rjust(inner - len(prefix)), width)

    if len(clean_label) + 2 + len(clean_val) <= inner:
        prefix = f"{clean_label}: "
        return _row(prefix + clean_val.rjust(inner - len(prefix)), width)

    # Narrow fallback: keep label readable and truncate value cleanly with '..'
    max_lw = max(4, min(len(clean_label), inner // 2 - 1))
    prefix = f"{_trunc(clean_label, max_lw)}: "
    rem = max(0, inner - len(prefix))
    return _row(prefix + _trunc(clean_val, rem).rjust(rem), width)


def _fmt_usd(amount: float) -> str:
    # Keep at least four decimals, preserving sub-cent precision through nanodollars.
    whole, fraction = divmod(round(abs(amount) * 10**9), 10**9)
    digits = f"{fraction:09d}".rstrip("0").ljust(4, "0")
    return ("-" if amount < 0 else "") + f"${whole}.{digits}"


def _fit_usd(amount, width):
    exact = _fmt_usd(amount)
    if len(exact) <= width:
        return exact
    for precision in range(4, -1, -1):
        value = f"${amount:.{precision}f}"
        if len(value) <= width and round(amount, precision):
            return value
    return f"${amount:.1e}"


def _meter_lines(summary):
    fs = summary.fuse_state
    counts = summary.counts
    # Older summaries only count partial observations. Prefer the current
    # unresolved count when available, including an explicit zero after settlement.
    unresolved = getattr(fs, "unsettled_count", None)
    if unresolved is None:
        unresolved = counts.get("unsettled", counts.get("model_partial", 0))
    label = fs.capability if fs else "OBSERVING"
    if unresolved or (fs and fs.unsettled_risk_usd):
        label += " | METERING DEGRADED"
    if not fs:
        return [label, f"Confirmed       {_fmt_usd(summary.total_cost_usd)}"]
    lines = [label, f"Confirmed       {_fmt_usd(fs.total_cost_usd)}",
             f"In-flight       {_fmt_usd(fs.in_flight_usd)}",
             f"Unsettled risk  {_fmt_usd(fs.unsettled_risk_usd)}"]
    if summary.storage:
        db = summary.storage
        lines.append(f"SQLite {db['journal_mode'].upper()}  {db['event_count']} events  DB {db['health']}")
    if counts.get("model_partial") or counts.get("model_error"):
        lines.append(f"Partial/missing {counts.get('model_partial', 0)}  Errors {counts.get('model_error', 0)}")
    if counts.get("tool_started") or counts.get("tool_succeeded") or counts.get("tool_failed"):
        lines.append(f"Tools: {counts.get('tool_started', 0)} started, "
                     f"{counts.get('tool_succeeded', 0)} ok, {counts.get('tool_failed', 0)} failed")
    if counts.get("fallback_price"):
        lines.append(f"Estimated pricing: {counts['fallback_price']} requests")
    if fs.cache_cause and not summary.prefix_diffs:
        lines.extend([fs.cache_cause, _advice(fs.cache_cause)])
    return lines


def _advice(tag):
    return {
        "[CAUSE: system_prompt_mutated]": "Keep the system prompt stable.",
        "[CAUSE: new_subagent_cold_start]": "Check whether the agent changed.",
        "[CAUSE: ttl_expired]": "Check gaps between calls and cache TTL.",
        "[CAUSE: tools_mutated]": "Keep tool schemas and ordering stable.",
    }.get(tag, "Append turns without rewriting history.")


def _prefix_lines(summary):
    yield f"Est. wasted tokens  {summary.wasted_tokens:,}"
    yield f"Wasted USD (lower bound)  {_fmt_usd(summary.wasted_usd)}"
    yield "Excludes cache write premiums."
    for diff in summary.prefix_diffs:
        yield diff["tag"]
        yield f"Turn #{diff['turn']}  {diff['elapsed_sec']}s gap  {diff['confidence']} confidence"
        if block := diff.get("system_prompt"):
            yield f"system_prompt block[{block['block_index']}]"
            if "offset" in block:
                yield f"First changed character at {block['offset']}"
            yield f"{block['old_chars']} -> {block['new_chars']} chars"
            yield f"{block['old_hash']} -> {block['new_hash']}"
        if tools := diff.get("tools"):
            for key in ("added", "removed", "changed"):
                if tools.get(key):
                    yield f"tools {key}: " + ", ".join(tools[key])
            if "order_changed" in tools:
                yield "tools reordered" if tools["order_changed"] else "tools configuration changed"
            if tools.get("truncated"):
                yield "tools list truncated"
        if msg := diff.get("messages"):
            yield f"messages[{msg['index']}] {msg['old_role']} -> {msg['new_role']}"
            yield f"{msg['old_hash']} -> {msg['new_hash']}"
        usd = "price unknown" if diff["price_fallback"] else _fmt_usd(diff["wasted_usd"])
        yield f"Est. waste {diff['wasted_tokens']:,} tokens / {usd} (lower bound)"
        yield _advice(diff["tag"])


def _savings(amount):
    return f"{_fmt_usd(-amount)} cache overhead" if amount < 0 else f"{_fmt_usd(amount)} saved"


def _fmt_compact_tokens(count: int) -> str:
    n = max(0, int(count))
    if n < 1_000:
        return str(n)
    if n < 1_000_000:
        return f"{n / 1_000:.1f}k"
    if n < 100_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n < 1_000_000_000:
        return f"{n / 1_000_000:.1f}M"
    return f"{n / 1_000_000_000:.2f}B"


def _fmt_tokens_with_compact(count: int, max_len: int = 24) -> str:
    n = max(0, int(count))
    if n < 1_000:
        full = f"{n:,} tok"
    else:
        full = f"{n:,} ({_fmt_compact_tokens(n)})"
    if len(full) <= max_len:
        return full
    compact = _fmt_compact_tokens(n)
    return compact if len(compact) <= max_len else _trunc(compact, max_len)


def _fmt_duration(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def _fmt_utc(ts: float | None) -> str:
    if not ts:
        return "N/A"
    try:
        dt = datetime.fromtimestamp(float(ts), tz=timezone.utc)
        return dt.strftime("%Y-%m-%d %H:%M:%S UTC")
    except (OSError, OverflowError, ValueError):
        return "N/A"


def _abbrev_model(model: str, max_len: int) -> str:
    name = _ascii_clean(model or "unknown").strip()
    if "/" in name:
        name = name.rsplit("/", 1)[-1]
    if len(name) <= max_len:
        return name
    stripped = _DATE_SUFFIX_RE.sub("", name)
    if len(stripped) <= max_len:
        return stripped
    return _trunc(stripped, max_len)


def _model_labels(models: list[str], max_len: int) -> dict[str, str]:
    """Return stable, printable display labels for model cost rows.

    Noncolliding models keep their existing :func:`_abbrev_model` label. Models
    whose abbreviated labels collide expand their slash-separated prefix and, if
    still ambiguous within ``max_len``, append a short deterministic digest.
    """
    unique = sorted(dict.fromkeys(models))
    labels = {m: _abbrev_model(m, max_len) for m in unique}
    counts: dict[str, int] = {}
    for label in labels.values():
        counts[label] = counts.get(label, 0) + 1

    reserved = {label for label, count in counts.items() if count == 1}
    groups: dict[str, list[str]] = {}
    for model, label in labels.items():
        if counts[label] > 1:
            groups.setdefault(label, []).append(model)

    def _pick_candidates(raw_map: dict[str, str]) -> dict[str, str]:
        out: dict[str, str] = {}
        for m, raw in raw_map.items():
            if len(raw) <= max_len:
                out[m] = raw
            else:
                stripped = _DATE_SUFFIX_RE.sub("", raw)
                out[m] = _trunc(stripped, max_len)
        return out

    for base_label in sorted(groups):
        group = groups[base_label]
        cleaned = {m: _ascii_clean(m or "unknown").strip() for m in group}
        parts = {m: cleaned[m].split("/") for m in group}
        max_parts = max(len(p) for p in parts.values())

        candidates = {m: cleaned[m] for m in group}
        resolved: dict[str, str] | None = None
        for depth in range(2, max_parts + 1):
            trial_raw = {m: "/".join(parts[m][-depth:]) for m in group}
            trial = _pick_candidates(trial_raw)
            if len(set(trial.values())) == len(group) and not reserved.intersection(trial.values()):
                resolved = trial
                break
            candidates = trial_raw

        if resolved is None:
            trial = _pick_candidates(candidates)
            if len(set(trial.values())) == len(group) and not reserved.intersection(trial.values()):
                resolved = trial

        if resolved is None:
            tag_start = min(3, max(1, max_len))
            for tag_len in range(tag_start, max_len + 1):
                trial = {}
                for m in group:
                    digest = hashlib.sha256(cleaned[m].encode("ascii")).hexdigest()[:tag_len]
                    if max_len <= tag_len:
                        trial[m] = digest[:max_len]
                    elif max_len == tag_len + 1:
                        trial[m] = f"#{digest}"
                    else:
                        trial[m] = f"{_trunc(candidates[m], max_len - tag_len - 1)}#{digest}"
                if len(set(trial.values())) == len(group) and not reserved.intersection(trial.values()):
                    resolved = trial
                    break

        if resolved is None:
            resolved = {m: _trunc(cleaned[m], max_len) for m in group}

        for m, label in resolved.items():
            labels[m] = label
            reserved.add(label)

    return labels


def _breaker_status_text(summary: SessionSummary) -> str:
    fs = summary.fuse_state
    if fs is None:
        return "ARMED"
    reason_val = (
        fs.reason.value
        if isinstance(fs.reason, FuseReason)
        else (str(fs.reason) if fs.reason else "")
    )
    if fs.warn_only:
        if fs.tripped and reason_val:
            return f"WARN-ONLY ({reason_val})"
        return "WARN-ONLY"
    if fs.tripped:
        return f"TRIPPED: {reason_val or 'unknown'}"
    return "ARMED"


def _turn_tag(alerts: list[str]) -> str:
    kinds = set(alerts or [])
    if ALERT_CACHE_AVALANCHE in kinds:
        return "[AVALANCHE]"
    if ALERT_LOOP_DETECTED in kinds:
        return "[LOOP]"
    return "[OK]"


def _progress_bar(rate: float, bar_width: int = 20) -> str:
    clamped = max(0.0, min(1.0, float(rate)))
    bw = max(4, int(bar_width))
    filled = int(round(clamped * bw))
    filled = max(0, min(bw, filled))
    return f"[{'#' * filled}{'.' * (bw - filled)}] {clamped * 100:.1f}%"


# --------------------------------------------------------------------------- #
# Public Receipt & Status Renderers
# --------------------------------------------------------------------------- #


def render_receipt(summary: SessionSummary, *, width: int = 60, base_dir=None) -> str:
    """Render a shareable, strictly fixed-width monospace ASCII billing receipt.

    Every returned line has ``len(line) == width`` and uses only pure 1-column
    ASCII characters.
    """
    w = int(width)
    if w <= 0:
        return ""
    inner = max(0, w - 4)
    lines: list[str] = []

    # 1. Receipt Header
    lines.append(_rule(w, "="))
    lines.append(_center_row("FUSETAP  //  AGENT COST RECEIPT", w))
    lines.extend(_row(line, w) for line in _meter_lines(summary))
    lines.append(_rule(w, "="))
    lines.append(_meta_row("Session", summary.session_id or "default", w))
    lines.append(_meta_row("Date (UTC)", _fmt_utc(summary.started_at), w))
    lines.append(_meta_row("Duration", _fmt_duration(summary.duration_sec), w))
    lines.append(
        _meta_row(
            "Requests",
            f"{summary.request_count} ok / {summary.blocked_count} blocked",
            w,
        )
    )

    # 2. Model Breakdown table
    lines.append(_rule(w, "-"))
    lines.append(_row("MODEL BREAKDOWN", w))
    if inner >= 44:
        req_w, tok_w, cost_w, share_w = 4, 7, 9, 6
    else:
        req_w, tok_w, cost_w, share_w = 3, 6, 8, 6
    fixed_mb = req_w + tok_w + cost_w + share_w + 4
    model_w = max(4, inner - fixed_mb)

    mb_header = (
        f"{'MODEL'.ljust(model_w)} "
        f"{'REQ'.rjust(req_w)} "
        f"{'TOKENS'.rjust(tok_w)} "
        f"{'COST'.rjust(cost_w)} "
        f"{'SHARE'.rjust(share_w)}"
    )
    lines.append(_row(mb_header, w))
    lines.append(_row("." * inner, w))

    if summary.model_breakdown:
        total_nanos = round(summary.total_cost_usd * NANO)
        sorted_models = sorted(
            summary.model_breakdown.items(),
            key=lambda kv: (-float(kv[1].get("cost_usd", 0.0)), -int(kv[1].get("requests", 0)), kv[0]),
        )
        model_labels = _model_labels([raw_model for raw_model, _ in sorted_models], model_w)
        for raw_model, stats in sorted_models:
            reqs = int(stats.get("requests", 0))
            nanos = round(float(stats.get("cost_usd", 0.0)) * NANO)
            # Legacy breakdowns accumulated unrounded costs. Reconcile a
            # single model only within the per-request rounding allowance.
            if len(sorted_models) == 1 and 2 * abs(nanos - total_nanos) <= reqs:
                nanos = total_nanos
            cost_usd = nanos / NANO
            tot_tok = (
                int(stats.get("input_tokens", 0))
                + int(stats.get("output_tokens", 0))
                + int(stats.get("cache_read_tokens", 0))
                + int(stats.get("cache_creation_tokens", 0))
            )
            if total_nanos > 0:
                share = (nanos / total_nanos) * 100.0
            elif summary.request_count > 0:
                share = (reqs / summary.request_count) * 100.0
            else:
                share = 0.0
            row_str = (
                f"{model_labels[raw_model].ljust(model_w)} "
                f"{_trunc(str(reqs), req_w).rjust(req_w)} "
                f"{_trunc(_fmt_compact_tokens(tot_tok), tok_w).rjust(tok_w)} "
                f"{_fit_usd(cost_usd, cost_w).rjust(cost_w)} "
                f"{_trunc(f'{share:.1f}%', share_w).rjust(share_w)}"
            )
            lines.append(_row(row_str, w))
    else:
        lines.append(_row("(no completed requests)", w))

    # 3. Token & Cost Summary
    lines.append(_rule(w, "-"))
    lines.append(_row("TOKEN & COST SUMMARY", w))
    tok_val_max = max(8, inner - 26)
    lines.append(_kv_row("Total Spend", _fmt_usd(summary.total_cost_usd), w))
    lines.append(
        _kv_row(
            "Input (uncached)",
            _fmt_tokens_with_compact(summary.total_input_tokens, tok_val_max),
            w,
        )
    )
    lines.append(
        _kv_row(
            "Output",
            _fmt_tokens_with_compact(summary.total_output_tokens, tok_val_max),
            w,
        )
    )
    lines.append(
        _kv_row(
            "Cache Read",
            _fmt_tokens_with_compact(summary.total_cache_read_tokens, tok_val_max),
            w,
        )
    )
    lines.append(
        _kv_row(
            "Cache Write",
            _fmt_tokens_with_compact(summary.total_cache_creation_tokens, tok_val_max),
            w,
        )
    )

    # 4. Prompt Cache Diagnostics
    lines.append(_rule(w, "-"))
    lines.append(_row("PROMPT CACHE DIAGNOSTICS", w))
    bar_len = 20 if inner >= 50 else max(6, inner - 28)
    lines.append(_kv_row("Cache Hit Rate", _progress_bar(summary.cache_hit_rate, bar_len), w))
    savings_str = _savings(summary.cache_savings_usd)
    lines.append(_kv_row("Cache" if summary.cache_savings_usd < 0 else "Est. Cache Savings", savings_str, w))
    if summary.cache_avalanche_count > 0:
        avalanche_str = f"[!] {summary.cache_avalanche_count} detected"
    else:
        avalanche_str = "0 detected"
    lines.append(_kv_row("Cache Avalanche Events", avalanche_str, w))

    for line in _prefix_lines(summary):
        lines.extend(_row(part, w) for part in textwrap.wrap(line, max(1, inner)))

    # 5. Circuit Breaker & Stop-Loss
    lines.append(_rule(w, "-"))
    lines.append(_row("CIRCUIT BREAKER & STOP-LOSS", w))
    lines.append(_kv_row("Breaker Status", _breaker_status_text(summary), w))
    lines.append(_kv_row("Blocked Requests", f"{summary.blocked_count} intercepted", w))
    lines.append(_kv_row("Est. Stop-Loss Saved", _fmt_usd(summary.estimated_stop_loss_usd), w))

    # 6. Top Burn Turns (up to top 4 costliest turns)
    lines.append(_rule(w, "-"))
    lines.append(_row("TOP BURN TURNS", w))
    if inner >= 46:
        turn_w, t_cost_w, cache_w, tag_w = 4, 9, 6, 11
    else:
        turn_w, t_cost_w, cache_w, tag_w = 3, 8, 5, 11
    fixed_tb = turn_w + t_cost_w + cache_w + tag_w + 4
    t_model_w = max(4, inner - fixed_tb)

    tb_header = (
        f"{'TURN'.ljust(turn_w)} "
        f"{'MODEL'.ljust(t_model_w)} "
        f"{'COST'.rjust(t_cost_w)} "
        f"{'CACHE'.rjust(cache_w)} "
        f"{'TAG'.rjust(tag_w)}"
    )
    lines.append(_row(tb_header, w))
    lines.append(_row("." * inner, w))

    top_four = list(summary.top_turns or [])[:4]
    if top_four:
        for turn in top_four:
            turn_num = int(turn.get("index", 0)) + 1
            turn_label = f"#{turn_num:02d}" if turn_w >= 4 and turn_num < 100 else f"#{turn_num}"
            t_model = _abbrev_model(str(turn.get("model", "unknown")), t_model_w)
            t_cost = _fit_usd(float(turn.get("cost_usd", 0.0)), t_cost_w)
            t_hit = max(0.0, min(1.0, float(turn.get("cache_hit_rate", 0.0)))) * 100.0
            t_tag = _turn_tag(list(turn.get("alerts") or []))
            t_row = (
                f"{_trunc(turn_label, turn_w).ljust(turn_w)} "
                f"{t_model.ljust(t_model_w)} "
                f"{_trunc(t_cost, t_cost_w).rjust(t_cost_w)} "
                f"{_trunc(f'{t_hit:.1f}%', cache_w).rjust(cache_w)} "
                f"{_trunc(t_tag, tag_w).rjust(tag_w)}"
            )
            lines.append(_row(t_row, w))
    else:
        lines.append(_row("(no turns recorded)", w))

    # 7. Footer: verdict + next-step hint
    lines.append(_rule(w, "="))
    fs = summary.fuse_state
    sid = _ascii_clean(summary.session_id or "default")
    is_tripped = bool(fs and fs.tripped and not fs.warn_only)
    is_warn_tripped = bool(fs and fs.tripped and fs.warn_only)

    if is_tripped:
        reason_val = (
            fs.reason.value
            if (fs and isinstance(fs.reason, FuseReason))
            else (str(fs.reason) if (fs and fs.reason) else "unknown")
        )
        lines.append(_row(f"STATUS: FUSE TRIPPED ({reason_val}) -- HALTED", w))
        one_line_hint = f"Run 'fusetap reset --session {sid}' to re-arm"
        if len(one_line_hint) <= inner:
            lines.append(_row(one_line_hint, w))
        else:
            cmd_line = f"Run 'fusetap reset --session {sid}'"
            lines.append(_row(cmd_line, w))
            lines.append(_row("  to re-arm the circuit breaker.", w))
    elif is_warn_tripped:
        reason_val = (
            fs.reason.value
            if (fs and isinstance(fs.reason, FuseReason))
            else (str(fs.reason) if (fs and fs.reason) else "unknown")
        )
        lines.append(_row(f"STATUS: WARN-ONLY (alerted: {reason_val})", w))
    else:
        if summary.cache_avalanche_count > 0:
            lines.append(_row("STATUS: ARMED (CACHE AVALANCHE FLAGGED [!])", w))
        else:
            lines.append(_row("STATUS: ARMED // ALL FUSES NOMINAL", w))

    if not is_tripped and inner:
        path = str(events_path(summary.session_id or "default", base_dir))
        lines.append(_row("Local ledger", w))
        lines.extend(_row(path[i:i + inner], w) for i in range(0, len(path), inner))
    lines.append(_rule(w, "="))

    # Final defensive invariant guard: every line strictly == w chars
    normalized: list[str] = []
    for line in lines:
        clean = _ascii_clean(line)
        if len(clean) < w:
            clean = clean.ljust(w)
        elif len(clean) > w:
            clean = clean[:w]
        normalized.append(clean)
    return "\n".join(normalized)


def render_status(summary: SessionSummary) -> str:
    """Render a compact multi-line terminal status card for a single session."""
    sid = _ascii_clean(summary.session_id or "default")
    status = _breaker_status_text(summary)
    avalanche_note = (
        f"[!] {summary.cache_avalanche_count} detected"
        if summary.cache_avalanche_count > 0
        else "0"
    )
    models = ", ".join(summary.model_breakdown.keys()) if summary.model_breakdown else "none"
    out = [
        f"FuseTap Session : {sid}",
        *_meter_lines(summary),
        f"Breaker Status  : {status}",
        f"Started (UTC)   : {_fmt_utc(summary.started_at)}  (duration {_fmt_duration(summary.duration_sec)})",
        f"Requests        : {summary.request_count} ok / {summary.blocked_count} blocked",
        f"Total Spend     : {_fmt_usd(summary.total_cost_usd)}  (stop-loss saved: {_fmt_usd(summary.estimated_stop_loss_usd)})",
        (
            f"Tokens          : in={_fmt_compact_tokens(summary.total_input_tokens)} "
            f"out={_fmt_compact_tokens(summary.total_output_tokens)} "
            f"cache_read={_fmt_compact_tokens(summary.total_cache_read_tokens)} "
            f"cache_write={_fmt_compact_tokens(summary.total_cache_creation_tokens)}"
        ),
        (
            f"Prompt Cache    : {summary.cache_hit_rate * 100:.1f}% hit  |  "
            f"{_savings(summary.cache_savings_usd)}  |  avalanches: {avalanche_note}"
        ),
        *_prefix_lines(summary),
        f"Models          : {_ascii_clean(models)}",
    ]
    fs = summary.fuse_state
    if fs is not None and fs.tripped:
        if fs.message:
            out.append(f"Trip Detail     : {_ascii_clean(fs.message)}")
        if not fs.warn_only:
            out.append(f"Next Step       : Run 'fusetap reset --session {sid}' to re-arm")
    return "\n".join(out)


def render_sessions_table(summaries: list[SessionSummary]) -> str:
    """Render an aligned ASCII summary table for ``fusetap status --all``."""
    if not summaries:
        return "No FuseTap sessions found."

    rows: list[tuple[str, ...]] = []
    for s in summaries:
        rows.append(
            (
                _trunc(s.session_id or "default", 26),
                _trunc(_breaker_status_text(s), 22),
                _meter_lines(s)[0],
                f"{s.request_count}/{s.blocked_count}",
                _fmt_usd(s.total_cost_usd),
                f"{s.cache_hit_rate * 100:.1f}%",
                _fmt_usd(s.cache_savings_usd),
                _fmt_usd(s.estimated_stop_loss_usd),
                _fmt_duration(s.duration_sec),
                (f"SQLite {s.storage['journal_mode'].upper()} {s.storage['health']}" if s.storage else "-"),
                str(s.storage.get("event_count", "-")),
                f"{s.wasted_tokens} / {_fmt_usd(s.wasted_usd)}",
            )
        )

    headers = ("SESSION", "STATUS", "CAPABILITY", "OK/BLK", "SPEND", "CACHE%", "SAVED", "STOP-LOSS", "DURATION",
               "STORAGE", "EVENTS", "EST. WASTE (TOK/USD LOWER BOUND)")
    left_aligned = {0, 1}
    widths = [
        max(len(headers[i]), *(len(r[i]) for r in rows))
        for i in range(len(headers))
    ]

    def fmt_row(cols: tuple[str, ...]) -> str:
        parts = [
            cols[i].ljust(widths[i]) if i in left_aligned else cols[i].rjust(widths[i])
            for i in range(len(cols))
        ]
        return "  ".join(parts)

    sep = "  ".join("-" * w for w in widths)
    lines = [fmt_row(headers), sep]
    for r in rows:
        lines.append(fmt_row(r))
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Deterministic End-to-End Demo Generator
# --------------------------------------------------------------------------- #


def generate_demo_session(
    *,
    base_dir: Path | None = None,
    session_id: str = "demo-coding-agent",
    persist: bool = True,
) -> SessionSummary:
    """Simulate a deterministic 10-turn Coding Agent session + 2 blocked retries.

    Exercises the real :class:`PricingEngine`, :class:`CircuitBreaker`,
    ``CacheAvalancheDetector``, ``LoopDetector``, and SQLite ``ledger``:

    * Turns 1-5: Cold start + warmed-up prompt cache turns (88-92% cache hit)
      across Claude Sonnet 4.5 and GPT-5-codex-mini, saving real dollars.
    * Turn 6: Dramatic **Cache Avalanche** (system prompt mutated mid-session ->
      hit rate drops from 89.2% to 0.0% with a 66k-token cache rebuild).
    * Turn 7: GPT-5-codex sub-agent review turn (86.7% cache hit) + recovered
      cache context.
    * Turns 8-10: Runaway tool-call loop (`bash: pytest tests/test_auth.py`
      failing 3x identically) that trips the **Loop Fuse** (`loop_detected`).
    * Attempts 11-12: 2 upstream requests intercepted pre-flight with HTTP 429,
      recording real **Estimated Stop-Loss Saved**.
    """
    sid = session_id
    if persist:
        # Claim a new directory exclusively. A collision always stays in memory.
        try:
            events_path(sid, base_dir).parent.mkdir(parents=True, mode=0o700)
        except FileExistsError:
            persist = False

    engine = PricingEngine(load_env=False)
    config = FuseConfig(
        max_cost=5.0,
        max_rate_per_min=1.0,
        rate_window_sec=60.0,
        max_loop=3,
        warn_only=False,
        trip_on_cache_avalanche=False,
    )
    breaker = CircuitBreaker(sid, config=config, base_dir=base_dir, engine=engine)

    # Fixed UTC anchor: 2026-05-14 09:30:00 UTC (deterministic across runs)
    t0 = 1778751000.0
    events: list[RequestEvent] = []

    pytest_tool = [{"name": "bash", "input": {"command": "pytest tests/test_auth.py"}}]
    pytest_err_sig = compute_error_signature(
        None,
        "AssertionError: tests/test_auth.py::test_refresh_token_rotation FAILED (exit code 1)",
    )
    pytest_retry_messages = [
        {
            "role": "assistant",
            "content": "Running pytest on tests/test_auth.py to verify token rotation.",
        },
        {
            "role": "user",
            "content": "ToolError: bash: pytest tests/test_auth.py failed with exit code 1",
        },
    ]

    # (offset_sec, model, endpoint, usage, pre_messages, resp_tool_calls, err_sig, latency_ms)
    script: list[tuple[float, str, str, UsageRecord, list[dict[str, str]], list[dict[str, Any]], str | None, float]] = [
        # Turn 1: Initial cold-start cache creation on Claude Sonnet 4.5
        (
            0.0,
            "claude-sonnet-4-5",
            "/v1/messages",
            UsageRecord(
                input_tokens=1_800,
                output_tokens=1_100,
                cache_read_tokens=0,
                cache_creation_tokens=48_000,
            ),
            [{"role": "user", "content": "Fix JWT refresh token race in src/auth/middleware.py"}],
            [{"name": "read_file", "input": {"path": "src/auth/middleware.py"}}],
            None,
            1840.0,
        ),
        # Turn 2: Warmed-up cache (91.5% hit)
        (
            24.0,
            "claude-sonnet-4-5",
            "/v1/messages",
            UsageRecord(
                input_tokens=4_600,
                output_tokens=1_450,
                cache_read_tokens=49_800,
                cache_creation_tokens=0,
            ),
            [{"role": "user", "content": "middleware.py contents loaded (312 lines)"}],
            [{"name": "edit_file", "input": {"path": "src/auth/middleware.py", "op": "atomic_refresh"}}],
            None,
            1420.0,
        ),
        # Turn 3: Fast Codex-mini symbol scan (88.0% hit)
        (
            48.0,
            "gpt-5-codex-mini",
            "/v1/responses",
            UsageRecord(
                input_tokens=3_000,
                output_tokens=650,
                cache_read_tokens=22_000,
                cache_creation_tokens=0,
            ),
            [{"role": "user", "content": "Find all callers of rotate_refresh_token across tests/"}],
            [{"name": "grep_search", "input": {"pattern": "rotate_refresh_token", "path": "tests/"}}],
            None,
            610.0,
        ),
        # Turn 4: Warmed-up cache (90.4% hit)
        (
            75.0,
            "claude-sonnet-4-5",
            "/v1/messages",
            UsageRecord(
                input_tokens=5_800,
                output_tokens=1_600,
                cache_read_tokens=54_400,
                cache_creation_tokens=0,
            ),
            [{"role": "user", "content": "Found 4 references in tests/test_auth.py"}],
            [{"name": "edit_file", "input": {"path": "src/auth/tokens.py", "op": "grace_window"}}],
            None,
            1590.0,
        ),
        # Turn 5: Warmed-up cache (89.2% hit)
        (
            102.0,
            "claude-sonnet-4-5",
            "/v1/messages",
            UsageRecord(
                input_tokens=7_300,
                output_tokens=1_250,
                cache_read_tokens=60_200,
                cache_creation_tokens=0,
            ),
            [{"role": "user", "content": "tokens.py patched; run static lint check"}],
            [{"name": "bash", "input": {"command": "ruff check src/auth/"}}],
            None,
            1180.0,
        ),
        # Turn 6: DRAMATIC CACHE AVALANCHE (system prompt mutated mid-session -> 0% hit, 66k write!)
        (
            132.0,
            "claude-sonnet-4-5",
            "/v1/messages",
            UsageRecord(
                input_tokens=3_500,
                output_tokens=1_500,
                cache_read_tokens=0,
                cache_creation_tokens=66_000,
            ),
            [{"role": "user", "content": "[SYSTEM PROMPT MUTATED: injected timestamp] Update test_auth.py"}],
            [{"name": "edit_file", "input": {"path": "tests/test_auth.py", "op": "add_rotation_test"}}],
            None,
            2390.0,
        ),
        # Turn 7: GPT-5-codex fixture verification (86.7% hit)
        (
            162.0,
            "gpt-5-codex",
            "/v1/responses",
            UsageRecord(
                input_tokens=4_000,
                output_tokens=900,
                cache_read_tokens=26_000,
                cache_creation_tokens=0,
            ),
            [{"role": "user", "content": "Inspect clock fixture in tests/conftest.py"}],
            [{"name": "read_file", "input": {"path": "tests/conftest.py"}}],
            None,
            880.0,
        ),
        # Turn 8: Loop attempt 1/3 -- bash: pytest tests/test_auth.py fails
        (
            190.0,
            "claude-sonnet-4-5",
            "/v1/messages",
            UsageRecord(
                input_tokens=6_700,
                output_tokens=950,
                cache_read_tokens=66_000,
                cache_creation_tokens=0,
            ),
            [{"role": "user", "content": "conftest.py ok; execute auth unit tests"}],
            pytest_tool,
            pytest_err_sig,
            1310.0,
        ),
        # Turn 9: Loop attempt 2/3 -- identical failing tool call repeated
        (
            216.0,
            "claude-sonnet-4-5",
            "/v1/messages",
            UsageRecord(
                input_tokens=7_200,
                output_tokens=920,
                cache_read_tokens=66_000,
                cache_creation_tokens=0,
            ),
            pytest_retry_messages,
            pytest_tool,
            pytest_err_sig,
            1275.0,
        ),
        # Turn 10: Loop attempt 3/3 -- identical failing tool call trips Loop Fuse!
        (
            242.0,
            "claude-sonnet-4-5",
            "/v1/messages",
            UsageRecord(
                input_tokens=7_400,
                output_tokens=1_850,
                cache_read_tokens=66_000,
                cache_creation_tokens=0,
            ),
            pytest_retry_messages,
            pytest_tool,
            pytest_err_sig,
            1680.0,
        ),
    ]

    monitor = PrefixMonitor(engine)
    system = "Coding assistant"
    for offset, model, endpoint, usage, pre_msgs, tool_calls, err_sig, latency_ms in script:
        ts = t0 + offset
        fp = compute_request_fingerprint(model, pre_msgs)
        decision = breaker.check_before_request(
            fingerprint=fp,
            estimated_cost=breaker.estimate_next_cost(model),
            now=ts,
            persist=persist,
        )
        if not decision.allowed:
            blocked_ev = breaker.record_blocked(
                provider=Provider.UNKNOWN,
                model=model,
                endpoint=endpoint,
                decision=decision,
                streaming=True,
                request_fingerprint=fp,
                tool_calls=tool_calls,
                error_signature=err_sig,
                now=ts,
                persist=persist,
                source="demo",
            )
            events.append(blocked_ev)
            continue

        ev = RequestEvent(
            timestamp=ts,
            session_id=sid,
            source="demo",
            model=model,
            endpoint=endpoint,
            status_code=200,
            streaming=True,
            latency_ms=latency_ms,
            usage=usage,
            request_fingerprint=fp,
            tool_calls=tool_calls,  # normalized inside record_event
            error_signature=err_sig,
        )
        if pre_msgs[0]["content"].startswith("[SYSTEM PROMPT MUTATED"):
            system += f" at {ts}"
        monitor.observe(ev, {"system": system})
        breaker.record_event(ev, now=ts, persist=persist)
        events.append(ev)

    # Attempts 11 & 12: Runaway agent keeps retrying `pytest tests/test_auth.py`,
    # intercepted locally with HTTP 429 before any upstream tokens are billed.
    for retry_offset in (250.0, 258.0):
        ts = t0 + retry_offset
        model = "claude-sonnet-4-5"
        fp = compute_request_fingerprint(model, pytest_retry_messages)
        decision = breaker.check_before_request(
            fingerprint=fp,
            estimated_cost=breaker.estimate_next_cost(model),
            now=ts,
            persist=persist,
        )
        blocked_ev = breaker.record_blocked(
            provider=Provider.ANTHROPIC,
            model=model,
            endpoint="/v1/messages",
            decision=decision,
            streaming=True,
            request_fingerprint=fp,
            tool_calls=pytest_tool,
            error_signature=pytest_err_sig,
            now=ts,
            persist=persist,
            source="demo",
        )
        events.append(blocked_ev)

    if persist:
        return summarize_session(sid, base_dir=base_dir)
    return summarize_events(sid, events, breaker.state)


__all__ = [
    "render_receipt",
    "render_status",
    "render_sessions_table",
    "generate_demo_session",
]
