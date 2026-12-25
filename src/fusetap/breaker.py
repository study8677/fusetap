"""The FuseTap circuit breaker.

``CircuitBreaker`` combines four fuses for one session:

1. **Budget** — cumulative spend ``>= max_cost`` (or a positive
   ``estimated_cost`` that would push spend past it).
2. **Burn rate** — spend inside the trailing ``rate_window_sec`` window
   ``> max_rate_per_min * rate_window_sec / 60`` with ``>= 2`` requests in it.
3. **Loop** — ``LoopDetector`` streak reaches ``max(2, max_loop)``.
4. **Cache avalanche** — ``CacheAvalancheDetector`` alert, only trips when
   ``trip_on_cache_avalanche`` is set (otherwise alert-only).

Trip priority when several fire at once: budget > burn rate > loop > cache.

The fuse **latches**: once tripped it stays open until ``reset()``. In
``warn_only`` mode the state is still marked tripped (so receipts can say
"would have blocked") but every decision has ``allowed=True``.

Typical proxy flow::

    br = CircuitBreaker(session_id, config)            # long-lived
    d = br.check_before_request(fingerprint=fp)
    if not d.allowed:
        br.record_blocked(provider, model, endpoint, d, request_fingerprint=fp)
        return 429, br.build_429_response()
    ... forward upstream, parse usage ...
    br.record_event(RequestEvent(...))                 # cost auto-computed if empty

Stateless hooks / CLI use ``CircuitBreaker.from_ledger(session_id, config)``.
"""

from __future__ import annotations

import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from .detector import CacheAvalancheDetector, LoopDetector, normalize_tool_calls
from .ledger import (
    append_event,
    load_events,
    load_fuse_state,
    sanitize_session_id,
    save_fuse_state,
)
from .models import (
    ALERT_BUDGET_WARNING,
    ALERT_CACHE_AVALANCHE,
    ALERT_FUSE_TRIPPED,
    SEVERITY_CRITICAL,
    SEVERITY_WARNING,
    AlertEvent,
    BreakerDecision,
    CostBreakdown,
    FuseConfig,
    FuseReason,
    FuseState,
    Provider,
    RequestEvent,
    UsageRecord,
)
from .pricing import PricingEngine, get_default_engine, infer_provider, normalize_model_name

#: Number of recent request costs averaged to estimate a blocked request's cost.
STOP_LOSS_SAMPLE = 5

_SUGGESTIONS: dict[FuseReason, str] = {
    FuseReason.BUDGET_EXCEEDED: (
        "The session budget is exhausted. Raise it (e.g. `--max-cost <USD>`) only if this spend is intended."
    ),
    FuseReason.BURN_RATE_EXCEEDED: (
        "Spend is accelerating abnormally. Review the latest turns; raise `--max-rate` only if this burn rate is expected."
    ),
    FuseReason.LOOP_DETECTED: (
        "The agent is repeating the same request/tool call/error. Give it new instructions or fix the failing step before resuming."
    ),
    FuseReason.CACHE_AVALANCHE: (
        "The prompt cache keeps getting rebuilt. Avoid editing early context (system prompt, CLAUDE.md, tool list) mid-session."
    ),
}


class CircuitBreaker:
    """Per-session circuit breaker with ledger persistence. Thread-safe.

    Args:
        session_id: session identifier (sanitized for the filesystem).
        config: thresholds; defaults to ``FuseConfig()``.
        base_dir: FuseTap home override for the ledger (else ``$FUSETAP_HOME`` / ``~/.fusetap``).
        engine: pricing engine; defaults to ``pricing.get_default_engine()``.
        state: initial ``FuseState`` (used by ``from_ledger``).
    """

    def __init__(
        self,
        session_id: str,
        config: FuseConfig | None = None,
        base_dir: str | Path | None = None,
        engine: PricingEngine | None = None,
        state: FuseState | None = None,
    ) -> None:
        self.session_id: str = sanitize_session_id(session_id)
        self.config: FuseConfig = config or FuseConfig()
        self.base_dir: str | Path | None = base_dir
        self._engine: PricingEngine | None = engine
        self.state: FuseState = state if state is not None else FuseState(session_id=self.session_id)
        self.state.session_id = self.session_id
        self.state.warn_only = self.config.warn_only
        self.loop_detector = LoopDetector(self.config.max_loop)
        self.cache_detector = CacheAvalancheDetector.from_config(self.config)
        self._window: list[tuple[float, float]] = []  # (timestamp, cost) since last reset
        self._recent: list[tuple[str, float]] = []  # (model_key, cost), newest last
        self._budget_warned: bool = False
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ #
    # Properties
    # ------------------------------------------------------------------ #

    @property
    def engine(self) -> PricingEngine:
        """Pricing engine in use."""
        return self._engine if self._engine is not None else get_default_engine()

    @property
    def tripped(self) -> bool:
        return self.state.tripped

    @property
    def total_cost(self) -> float:
        return self.state.total_cost_usd

    @property
    def rate_cap_usd(self) -> float:
        """Max spend allowed inside the sliding window (0 = disabled)."""
        if self.config.max_rate_per_min <= 0 or self.config.rate_window_sec <= 0:
            return 0.0
        return self.config.max_rate_per_min * self.config.rate_window_sec / 60.0

    def window_cost(self, now: float | None = None) -> tuple[float, int]:
        """``(usd, request_count)`` inside the trailing rate window ending at ``now``."""
        with self._lock:
            now = time.time() if now is None else now
            cutoff = now - self.config.rate_window_sec
            self._window = [(t, c) for (t, c) in self._window if t >= cutoff]
            return sum(c for _, c in self._window), len(self._window)

    def burn_rate_per_min(self, now: float | None = None) -> float:
        """Current USD/min burn rate over the sliding window."""
        usd, _ = self.window_cost(now)
        win = self.config.rate_window_sec
        return usd * 60.0 / win if win > 0 else 0.0

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #

    def _snapshot(self) -> FuseState:
        return replace(self.state)

    def _decision(self, alerts: list[AlertEvent]) -> BreakerDecision:
        tripped = self.state.tripped
        return BreakerDecision(
            allowed=(not tripped) or self.config.warn_only,
            tripped=tripped,
            reason=self.state.reason if tripped else None,
            message=self.state.message if tripped else None,
            alerts=list(alerts),
            state=self._snapshot(),
        )

    def _evaluate_spend(self, now: float, estimated_cost: float = 0.0) -> tuple[FuseReason, str] | None:
        cfg = self.config
        total = self.state.total_cost_usd
        if cfg.max_cost > 0:
            if total >= cfg.max_cost:
                return (
                    FuseReason.BUDGET_EXCEEDED,
                    f"Session spend ${total:.4f} reached the ${cfg.max_cost:.2f} budget.",
                )
            if estimated_cost > 0 and total + estimated_cost > cfg.max_cost:
                return (
                    FuseReason.BUDGET_EXCEEDED,
                    f"Next request (~${estimated_cost:.4f}) would push spend ${total:.4f} "
                    f"past the ${cfg.max_cost:.2f} budget.",
                )
        cap = self.rate_cap_usd
        if cap > 0:
            usd, n = self.window_cost(now)
            if n >= 2 and usd > cap:
                return (
                    FuseReason.BURN_RATE_EXCEEDED,
                    f"Burn rate ${usd:.4f} in the last {cfg.rate_window_sec:g}s exceeds "
                    f"${cfg.max_rate_per_min:.2f}/min (cap ${cap:.4f}).",
                )
        return None

    def _trip(self, reason: FuseReason, message: str, now: float) -> AlertEvent:
        self.state.tripped = True
        self.state.reason = reason
        self.state.message = message
        self.state.tripped_at = now
        self.state.warn_only = self.config.warn_only
        self.state.updated_at = now
        suffix = " (warn-only: not blocking)" if self.config.warn_only else ""
        return AlertEvent(
            kind=ALERT_FUSE_TRIPPED,
            severity=SEVERITY_CRITICAL,
            message=f"Fuse tripped: {message}{suffix}",
            timestamp=now,
            details={
                "reason": reason.value,
                "warn_only": self.config.warn_only,
                "total_cost_usd": self.state.total_cost_usd,
                "max_cost_usd": self.config.max_cost,
            },
        )

    def _persist_state(self) -> None:
        save_fuse_state(self.state, self.base_dir)

    def _remember_cost(self, model: str, cost: float, ts: float, in_window: bool = True) -> None:
        self._recent.append((normalize_model_name(model), cost))
        if len(self._recent) > 50:
            del self._recent[: len(self._recent) - 50]
        if in_window:
            self._window.append((ts, cost))

    def _observe_detectors(self, event: RequestEvent, ts: float) -> list[AlertEvent]:
        alerts: list[AlertEvent] = []
        loop_alert = self.loop_detector.observe(
            event.request_fingerprint, event.tool_calls, event.error_signature, ts
        )
        if loop_alert is not None:
            alerts.append(loop_alert)
        if not event.usage.is_empty and event.status_code < 400:
            alerts.extend(self.cache_detector.observe(event.usage, event.model, ts, self.engine))
        return alerts

    def _budget_warning(self, now: float) -> AlertEvent | None:
        cfg = self.config
        if self._budget_warned or cfg.max_cost <= 0 or cfg.budget_warn_ratio <= 0:
            return None
        total = self.state.total_cost_usd
        if total >= cfg.max_cost * cfg.budget_warn_ratio and total < cfg.max_cost:
            self._budget_warned = True
            return AlertEvent(
                kind=ALERT_BUDGET_WARNING,
                severity=SEVERITY_WARNING,
                message=(
                    f"Spend ${total:.4f} reached {total / cfg.max_cost:.0%} of the "
                    f"${cfg.max_cost:.2f} budget."
                ),
                timestamp=now,
                details={"total_cost_usd": total, "max_cost_usd": cfg.max_cost},
            )
        if total >= cfg.max_cost:
            self._budget_warned = True
        return None

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def check_before_request(
        self,
        fingerprint: str = "",
        tool_calls: Any = None,
        error_signature: str | None = None,
        estimated_cost: float = 0.0,
        now: float | None = None,
        persist: bool = True,
    ) -> BreakerDecision:
        """Decide whether the next request may be sent upstream.

        If the fuse is open: ``allowed=False`` (``True`` in warn-only). Otherwise
        budget / burn-rate are evaluated, and the loop detector is *peeked* with
        the upcoming request (no state change) so the N-th identical request is
        blocked before it costs money. A new trip is persisted when ``persist``.
        Detectors are only advanced by ``record_event``.
        """
        with self._lock:
            now = time.time() if now is None else now
            alerts: list[AlertEvent] = []
            if not self.state.tripped:
                hit = self._evaluate_spend(now, estimated_cost)
                if hit is None:
                    loop_alert = self.loop_detector.peek(fingerprint, tool_calls, error_signature, now)
                    if loop_alert is not None:
                        alerts.append(loop_alert)
                        hit = (FuseReason.LOOP_DETECTED, loop_alert.message)
                if hit is not None:
                    alerts.append(self._trip(hit[0], hit[1], now))
                    if persist:
                        self._persist_state()
            return self._decision(alerts)

    def record_event(
        self, event: RequestEvent, now: float | None = None, persist: bool = True
    ) -> BreakerDecision:
        """Account a completed upstream request and update all fuses.

        * fills ``timestamp`` / ``session_id``, infers ``provider`` if unknown;
        * computes ``event.cost`` via the pricing engine when
          ``event.cost.pricing_model`` is empty and usage is non-empty;
        * advances loop & cache detectors, emits budget warning, trips if needed;
        * appends produced alerts to ``event.alerts``;
        * when ``persist``: appends the event to the JSONL ledger and saves state.

        Events with ``blocked=True`` are only accounted as blocked (no detectors).
        """
        with self._lock:
            ts = now if now is not None else (event.timestamp or time.time())
            if not event.timestamp:
                event.timestamp = ts
            event.session_id = self.session_id
            if not isinstance(event.provider, Provider) or event.provider is Provider.UNKNOWN:
                event.provider = infer_provider(event.model, event.endpoint)
            event.tool_calls = normalize_tool_calls(event.tool_calls)

            if event.blocked:
                self.state.blocked_count += 1
                self.state.estimated_stop_loss_usd += max(0.0, event.estimated_saved_usd)
                self.state.updated_at = ts
                if persist:
                    append_event(event, self.base_dir)
                    self._persist_state()
                return self._decision(list(event.alerts))

            if not event.cost.pricing_model and not event.usage.is_empty:
                event.cost = self.engine.calculate(event.model, event.usage)
            cost = max(0.0, event.cost.total_cost)
            self.state.total_cost_usd += cost
            self._remember_cost(event.model, cost, ts)

            alerts = self._observe_detectors(event, ts)
            warn = self._budget_warning(ts)
            if warn is not None:
                alerts.append(warn)

            if not self.state.tripped:
                hit = self._evaluate_spend(ts)
                if hit is None:
                    loop = next((a for a in alerts if a.kind == "loop_detected"), None)
                    cache = next((a for a in alerts if a.kind == ALERT_CACHE_AVALANCHE), None)
                    if loop is not None:
                        hit = (FuseReason.LOOP_DETECTED, loop.message)
                    elif cache is not None and self.config.trip_on_cache_avalanche:
                        hit = (FuseReason.CACHE_AVALANCHE, cache.message)
                if hit is not None:
                    alerts.append(self._trip(hit[0], hit[1], ts))

            event.alerts.extend(alerts)
            self.state.updated_at = ts
            if persist:
                append_event(event, self.base_dir)
                self._persist_state()
            return self._decision(alerts)

    def estimate_next_cost(self, model: str | None = "") -> float:
        """Average cost of the last ``STOP_LOSS_SAMPLE`` requests (same model
        preferred, else any model); 0.0 with no history."""
        with self._lock:
            key = normalize_model_name(model)
            same = [c for (m, c) in self._recent if key and m == key][-STOP_LOSS_SAMPLE:]
            sample = same or [c for (_, c) in self._recent][-STOP_LOSS_SAMPLE:]
            return sum(sample) / len(sample) if sample else 0.0

    def record_blocked(
        self,
        provider: Provider | str,
        model: str,
        endpoint: str,
        decision: BreakerDecision,
        streaming: bool = False,
        request_fingerprint: str = "",
        tool_calls: Any = None,
        error_signature: str | None = None,
        now: float | None = None,
        persist: bool = True,
        source: str = "proxy",
    ) -> RequestEvent:
        """Record a request that was blocked by the fuse (status 429, zero usage).

        ``estimated_saved_usd`` = ``estimate_next_cost(model)``; it is added to
        ``state.estimated_stop_loss_usd`` and ``state.blocked_count`` is bumped.
        """
        with self._lock:
            ts = time.time() if now is None else now
            prov = provider if isinstance(provider, Provider) else Provider(provider)
            if prov is Provider.UNKNOWN:
                prov = infer_provider(model, endpoint)
            reason = decision.reason or self.state.reason
            saved = self.estimate_next_cost(model)
            event = RequestEvent(
                timestamp=ts,
                session_id=self.session_id,
                source=source,
                provider=prov,
                model=model or "",
                endpoint=endpoint or "",
                status_code=429,
                streaming=streaming,
                latency_ms=0.0,
                usage=UsageRecord(),
                cost=CostBreakdown(),
                request_fingerprint=request_fingerprint or "",
                tool_calls=normalize_tool_calls(tool_calls),
                error_signature=error_signature or None,
                blocked=True,
                block_reason=reason.value if isinstance(reason, FuseReason) else (reason or None),
                estimated_saved_usd=saved,
                alerts=[],
            )
            self.state.blocked_count += 1
            self.state.estimated_stop_loss_usd += saved
            self.state.updated_at = ts
            if persist:
                append_event(event, self.base_dir)
                self._persist_state()
            return event

    def reset(self, now: float | None = None, persist: bool = True) -> FuseState:
        """Close the fuse and clear detector streaks and the burn-rate window.

        Cumulative cost / blocked count / stop-loss are kept, ``reset_count``
        is bumped and ``last_reset_at`` set. Note: if spend is still over
        ``max_cost`` the next check trips again (raise the budget to continue).
        """
        with self._lock:
            ts = time.time() if now is None else now
            self.state.tripped = False
            self.state.reason = None
            self.state.message = None
            self.state.tripped_at = None
            self.state.reset_count += 1
            self.state.last_reset_at = ts
            self.state.updated_at = ts
            self.loop_detector.reset()
            self.cache_detector.reset()
            self._window.clear()
            if persist:
                self._persist_state()
            return self._snapshot()

    def build_429_response(self) -> dict[str, Any]:
        """Structured HTTP 429 body (Anthropic/OpenAI-compatible ``error`` envelope)."""
        with self._lock:
            st = self.state
            reason = st.reason
            base = st.message or "FuseTap circuit breaker is open."
            actions: list[str] = []
            if isinstance(reason, FuseReason):
                actions.append(_SUGGESTIONS[reason])
            actions.append(f"Inspect the session with `fusetap receipt --session {self.session_id}`.")
            actions.append(f"Close the fuse with `fusetap reset --session {self.session_id}` to resume.")
            return {
                "type": "error",
                "error": {
                    "type": "fusetap_circuit_open",
                    "code": "fusetap_circuit_open",
                    "reason": reason.value if isinstance(reason, FuseReason) else reason,
                    "message": (
                        f"[FuseTap] Request blocked by local circuit breaker: {base} "
                        f"Run `fusetap reset --session {self.session_id}` to resume."
                    ),
                    "session_id": self.session_id,
                    "current_cost_usd": round(st.total_cost_usd, 6),
                    "max_cost_usd": self.config.max_cost,
                    "max_rate_per_min": self.config.max_rate_per_min,
                    "blocked_count": st.blocked_count,
                    "estimated_stop_loss_usd": round(st.estimated_stop_loss_usd, 6),
                    "tripped_at": st.tripped_at,
                    "warn_only": self.config.warn_only,
                    "suggested_actions": actions,
                },
            }

    def status(self, now: float | None = None) -> dict[str, Any]:
        """JSON-friendly snapshot for ``fusetap status``-style output."""
        with self._lock:
            usd, n = self.window_cost(now)
            return {
                "session_id": self.session_id,
                "state": self.state.to_dict(),
                "config": self.config.to_dict(),
                "window_cost_usd": usd,
                "window_requests": n,
                "burn_rate_per_min": self.burn_rate_per_min(now),
                "loop_streaks": self.loop_detector.streaks,
            }

    # ------------------------------------------------------------------ #
    # Rehydration
    # ------------------------------------------------------------------ #

    def _replay(self, events: list[RequestEvent], had_state: bool) -> None:
        reset_at = self.state.last_reset_at
        total = 0.0
        blocked = 0
        stop_loss = 0.0
        for ev in events:
            if ev.blocked:
                blocked += 1
                stop_loss += ev.estimated_saved_usd
                continue
            cost = max(0.0, ev.cost.total_cost)
            total += cost
            after_reset = reset_at is None or ev.timestamp > reset_at
            self._remember_cost(ev.model, cost, ev.timestamp, in_window=after_reset)
            if after_reset:
                self.loop_detector.observe(
                    ev.request_fingerprint, ev.tool_calls, ev.error_signature, ev.timestamp
                )
                if not ev.usage.is_empty and ev.status_code < 400:
                    self.cache_detector.observe(ev.usage, ev.model, ev.timestamp, None)
        if events or not had_state:
            self.state.total_cost_usd = total
        self.state.blocked_count = max(self.state.blocked_count, blocked)
        self.state.estimated_stop_loss_usd = max(self.state.estimated_stop_loss_usd, stop_loss)
        cfg = self.config
        self._budget_warned = (
            cfg.max_cost > 0
            and cfg.budget_warn_ratio > 0
            and self.state.total_cost_usd >= cfg.max_cost * cfg.budget_warn_ratio
        )

    @classmethod
    def from_ledger(
        cls,
        session_id: str,
        config: FuseConfig | None = None,
        base_dir: str | Path | None = None,
        engine: PricingEngine | None = None,
    ) -> "CircuitBreaker":
        """Rebuild a breaker from ``<session>.jsonl`` + ``<session>.fuse.json``.

        Total cost is re-summed from events; detector history and the burn-rate
        window are replayed only from events after ``state.last_reset_at``.
        The current ``config.warn_only`` wins over the stored flag.
        """
        sid = sanitize_session_id(session_id)
        state = load_fuse_state(sid, base_dir)
        breaker = cls(sid, config, base_dir, engine, state=state)
        breaker._replay(load_events(sid, base_dir), had_state=state is not None)
        return breaker


__all__ = ["CircuitBreaker", "STOP_LOSS_SAMPLE"]
