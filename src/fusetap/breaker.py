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
import uuid
from bisect import bisect_left, insort
from collections import Counter
from contextlib import contextmanager
from dataclasses import replace
from fractions import Fraction
from operator import itemgetter
from pathlib import Path
from typing import Any, Iterator

from .detector import CacheAvalancheDetector, LoopDetector, normalize_tool_calls
from .ledger import NANO, projected_state, get_fusetap_dir
from .storage import SessionStore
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
BURST_OUTPUT_TOKENS = 32768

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
        self.session_id: str = session_id or "default"
        self.config: FuseConfig = config or FuseConfig()
        self.base_dir: str | Path | None = base_dir
        if engine is None and base_dir is not None:
            engine = PricingEngine(pricing_file=get_fusetap_dir(base_dir) / "pricing.json")
        self._engine = engine
        self._tx = None
        self.state: FuseState = state if state is not None else FuseState(session_id=self.session_id)
        self.state.session_id = self.session_id
        self.state.warn_only = self.config.warn_only
        self.loop_detector = LoopDetector(self.config.max_loop)
        self.cache_detector = CacheAvalancheDetector.from_config(self.config)
        self._unsettled: set[str] = set()
        self._window: list[tuple[float, int, str]] = []  # timestamp, nanodollars, logical id
        # Older journal rows end at logical id. New rows include output and cache reads.
        self._recent = []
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
        return float(self._rate_cap_nanos() / NANO)

    def _rate_cap_nanos(self) -> Fraction:
        rate, span = self.config.max_rate_per_min, self.config.rate_window_sec
        if rate <= 0 or span <= 0:
            return Fraction(0)
        return Fraction(str(rate)) * Fraction(str(span)) * NANO / 60

    def _rate_windows(self, now: float) -> Iterator[tuple[int, int]]:
        """Yield the window at now, then later event windows containing now.

        A late charge can change each of these windows. Slide both boundaries
        once, counting multiple deltas of a logical request as one request.
        """
        rows, span = self._window, self.config.rate_window_sec
        # Compare expiry times directly. Subtracting a long span from the
        # endpoint can round the inclusive lower bound past the first sample.
        left = right = bisect_left(rows, now, key=lambda row: row[0] + span)
        end = now
        nanos = 0
        counts = Counter()
        while True:
            while right < len(rows) and rows[right][0] <= end:
                _, amount, key = rows[right]
                nanos += amount
                counts[key or right] += 1
                right += 1
            while left < right and rows[left][0] + span < end:
                _, amount, key = rows[left]
                nanos -= amount
                request = key or left
                counts[request] -= 1
                if not counts[request]:
                    del counts[request]
                left += 1
            yield nanos, len(counts)
            if right < len(rows) and rows[right][0] <= now + span:
                end = rows[right][0]
            else:
                return

    def window_cost(self, now: float | None = None) -> tuple[float, int]:
        """``(usd, request_count)`` inside the trailing rate window ending at ``now``."""
        with self._lock:
            now = time.time() if now is None else now
            nanos, count = next(self._rate_windows(now))
            return nanos / NANO, count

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

    def _evaluate_spend(self, now: float, *, new_charge: bool = False) -> tuple[FuseReason, str] | None:
        cfg = self.config
        total = self.state.total_cost_usd
        if cfg.max_cost > 0:
            if total >= cfg.max_cost:
                return (
                    FuseReason.BUDGET_EXCEEDED,
                    f"Session spend ${total:.4f} reached the ${cfg.max_cost:.2f} budget.",
                )
        cap = self._rate_cap_nanos()
        if cap > 0:
            for nanos, n in self._rate_windows(now):
                if n >= 2 and nanos > cap:
                    return (
                        FuseReason.BURN_RATE_EXCEEDED,
                        f"Burn rate ${nanos / NANO:.4f} in the last {cfg.rate_window_sec:g}s exceeds "
                        f"${cfg.max_rate_per_min:.2f}/min (cap ${self.rate_cap_usd:.4f}).",
                    )
                if not new_charge:
                    break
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

    def _restore(self, data):
        self.state = projected_state(data)
        self._unsettled = set(data["unsettled"])
        self.state.warn_only = self.config.warn_only
        projection = data.get("projection", {})
        self._window = sorted(data.get("rate_history", []), key=itemgetter(0))
        self._recent = projection.get("recent", [])
        self._budget_warned = projection.get("warned", False)
        self.loop_detector.reset()
        self.cache_detector.reset(clear_history=True)
        for detector, key in [(self.loop_detector, "loop"), (self.cache_detector, "cache")]:
            for name, value in projection.get(key, {}).items():
                if name.startswith("_") and name in vars(detector):
                    setattr(detector, name, value)

    @contextmanager
    def transaction(self, persist=True, *, nowait=False):
        """Refresh after BEGIN IMMEDIATE. Nested actions share the transaction."""
        with self._lock:
            if not persist or self._tx is not None:
                yield self._tx
                return
            store = SessionStore(get_fusetap_dir(self.base_dir), self.session_id)
            if nowait:
                store.timeout = 0
            try:
                with store._locked() as (db, data):
                    self._tx = data
                    self._writer = (store, db)
                    if data["sequence"]:
                        self._restore(data)
                    yield data
            except BaseException:
                if self._tx is not None:
                    self._restore(store.read())
                raise
            finally:
                self._tx = self._writer = None

    def commit(self, kind, event=None, *, request_id="", amount=0, risk_floor=0, **details):
        store, db = self._writer
        def history(detector):
            return {k: v for k, v in vars(detector).items() if k.startswith("_")}
        projection = dict(fuse=self.state.to_dict(), recent=self._recent,
                          warned=self._budget_warned, loop=history(self.loop_detector),
                          cache=history(self.cache_detector))
        if event:
            request_id = event.request_id
            amount = round(event.cost.total_cost * NANO)
            if kind == "request_interrupted" and not event.usage.is_empty:
                # A partial prompt can already cost more than the original estimate.
                amount = round(self.engine.calculate(event.model, event.usage).total_cost * NANO)
            if kind == "request_interrupted":
                amount = max(amount, risk_floor)
            details.update(observation=event.to_dict(), metering_status=event.metering_status)
        op = uuid.uuid4().hex
        if event and event.tool_call_id and event.tool_phase and not event.blocked:
            phase_kind = "tool_started" if event.tool_phase == "start" else "tool_finished"
            op = f"{self.state.reset_count}:{phase_kind}:{event.tool_call_id}"
        store._commit(db, self._tx, kind, op, amount, request_id,
                      projection=projection, **details)
        self.state = projected_state(self._tx)
        self._unsettled = set(self._tx["unsettled"])

    def reserve(self, request_id, estimate, **checks):
        with self.transaction() as data:
            if any(request_id in data[k] for k in ("reserved", "unsettled", "settled")):
                raise ValueError("duplicate request ID")
            amount = max(1, round(estimate * NANO))
            decision = self.check_before_request(estimated_cost=max(1 / NANO, estimate), **checks)
            if decision.allowed:
                self.commit("request_admitted", request_id=request_id, amount=amount)
            return decision

    def recover_owner(self):
        """Called only after taking exclusive ownership of the session."""
        with self.transaction() as data:
            self.state.capability = "OBSERVING" if self.config.warn_only else "ENFORCING"
            self.commit("owner")
            for key in list(data["reserved"]):
                self.record_event(RequestEvent(request_id=key, metering_status="MISSING",
                                               status_code=0, termination="owner_lost"))

    def _remember_cost(self, event: RequestEvent, cost: float) -> None:
        logical_id = event.logical_id
        output, reads = event.usage.output_tokens, event.usage.cache_read_tokens
        if logical_id:
            for i, row in enumerate(self._recent):
                if len(row) > 2 and row[2] == logical_id:
                    if len(row) >= 5:
                        output += row[3]
                        reads += row[4]
                    self._recent[i] = (row[0], max(0.0, row[1] + cost), logical_id, output, reads)
                    return
        if cost < 0:
            # A correction for a reset or evicted turn is not a new sample.
            return
        self._recent.append((normalize_model_name(event.model), cost, logical_id, output, reads))
        if len(self._recent) > 50:
            del self._recent[: len(self._recent) - 50]

    def _observe_detectors(self, event: RequestEvent, ts: float, result: str,
                           completed_action=None) -> list[AlertEvent]:
        alerts: list[AlertEvent] = []
        loop_alert = self.loop_detector.observe(
            "" if result.startswith("ok:") else event.request_fingerprint,
            completed_action or event.tool_calls, event.error_signature, ts, result=result,
            phase=event.tool_phase, logical_id=event.logical_id
        )
        if loop_alert is not None:
            alerts.append(loop_alert)
        if not event.usage.is_empty and event.status_code < 400:
            alerts.extend(self.cache_detector.observe(event.usage, event.model, ts, self.engine, event.agent_key))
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
        with self.transaction(persist):
            now = time.time() if now is None else now
            alerts: list[AlertEvent] = []
            if not self.state.tripped:
                hit = self._evaluate_spend(now)
                if hit is None:
                    loop_alert = self.loop_detector.peek(fingerprint, tool_calls, error_signature, now)
                    if loop_alert is not None:
                        alerts.append(loop_alert)
                        hit = (FuseReason.LOOP_DETECTED, loop_alert.message)
                if hit is not None:
                    alerts.append(self._trip(hit[0], hit[1], now))
                    if persist:
                        self.commit("fuse_tripped")
                elif self.config.max_cost > 0:
                    # Keep committed totals in nanodollars throughout admission.
                    if self._tx is not None and self._tx["sequence"]:
                        exposure = (self._tx["confirmed"] + sum(self._tx["reserved"].values())
                                    + sum(self._tx["unsettled"].values()))
                    else:
                        exposure = sum(round(v * NANO) for v in (
                            self.total_cost, self.state.in_flight_usd, self.state.unsettled_risk_usd))
                    exposure += round(max(0, estimated_cost) * NANO)
                    if exposure > round(self.config.max_cost * NANO):
                        return replace(self._decision([]), allowed=self.config.warn_only,
                                       reason=FuseReason.BUDGET_EXCEEDED,
                                       message="Estimated exposure exceeds session budget.")
            return self._decision(alerts)

    def record_event(
        self, event: RequestEvent, now: float | None = None, persist: bool = True, result: str = "",
        *, completed_action=None, continuation=None, **details
    ) -> BreakerDecision:
        """Account a completed upstream request and update all fuses.

        * fills ``timestamp`` / ``session_id``, infers ``provider`` if unknown;
        * computes ``event.cost`` via the pricing engine when
          ``event.cost.pricing_model`` is empty and usage is non-empty;
        * advances loop & cache detectors, emits budget warning, trips if needed;
        * appends produced alerts to ``event.alerts``;
        * when ``persist``: commits the event and state together.

        Events with ``blocked=True`` are only accounted as blocked (no detectors).
        """
        with self.transaction(persist):
            ts = now if now is not None else (event.timestamp or time.time())
            if not event.timestamp:
                event.timestamp = ts
            event.session_id = self.session_id
            if not isinstance(event.provider, Provider) or event.provider is Provider.UNKNOWN:
                event.provider = infer_provider(event.model, event.endpoint)
            event.tool_calls = normalize_tool_calls(event.tool_calls)

            if persist and event.request_id:
                key = event.request_id
                if key in self._tx["settled"] or (
                        event.metering_status != "COMPLETE" and key in self._tx["unsettled"]):
                    return self._decision([])
            if event.source in ("hook", "watch") and self.state.capability != "ENFORCING":
                self.state.capability = ("TOOL-GATED" if event.source == "hook"
                                         and not self.config.warn_only else "OBSERVING")
            if event.blocked:
                self.state.blocked_count += 1
                self.state.estimated_stop_loss_usd += max(0.0, event.estimated_saved_usd)
                self.state.updated_at = ts
                if persist:
                    self.commit("request_blocked", event, **details)
                return self._decision(list(event.alerts))

            if event.prefix_diff:
                self.state.cache_cause = event.prefix_diff["tag"]
            kind = "usage_observed"
            if event.request_id:
                kind = ("request_completed" if event.metering_status in ("COMPLETE", "NOT_APPLICABLE")
                        else "request_interrupted")
            elif (event.source in ("hook", "watch") and not event.cost.total_cost
                  and not any(event.usage.to_dict().values())):
                event.metering_status = "NOT_APPLICABLE"
                if event.tool_phase == "finish":
                    kind = "tool_finished"
                elif event.tool_phase == "start" or event.tool_calls and event.status_code < 400:
                    kind = "tool_started"
            if kind == "request_interrupted":
                event.cost = CostBreakdown()
            elif not event.cost.pricing_model and not event.usage.is_empty:
                event.cost = self.engine.calculate(event.model, event.usage)
            cost = event.cost.total_cost
            if cost < 0 and not (event.logical_id and details.get("blocks")):
                raise ValueError("negative cost without logical usage correction")
            nanos = round(cost * NANO)
            self.state.total_cost_usd = (round(self.total_cost * NANO) + nanos) / NANO
            if cost:
                self._remember_cost(event, cost)
                if self.config.max_rate_per_min > 0 and self.config.rate_window_sec > 0:
                    sample_ts = ts
                    if cost < 0:
                        # Apply a correction at the original charge, never as
                        # a discount on unrelated requests after a reset.
                        sample_ts = next((t for t, _, key in self._window if key == event.logical_id), None)
                    if sample_ts is not None:
                        sample = (sample_ts, nanos, event.logical_id)
                        insort(self._window, sample, key=itemgetter(0))
                        details["rate_sample"] = sample

            # A cumulative usage update is not a new tool attempt.
            if continuation is None:
                continuation = event.logical_id and self._tx and self._tx.get("logical", {}).get(event.logical_id)
            alerts = [] if continuation and not event.tool_calls and not event.tool_phase else (
                self._observe_detectors(event, ts, result, completed_action))
            warn = self._budget_warning(ts)
            if warn is not None:
                alerts.append(warn)

            if not self.state.tripped:
                hit = self._evaluate_spend(ts, new_charge=cost > 0)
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
                self.commit(kind, event, **details)
            elif kind == "request_interrupted":
                self._unsettled.add(event.request_id)
            elif kind == "request_completed":
                self._unsettled.discard(event.request_id)
            return self._decision(alerts)

    def reserve_estimated(self, request_id, model, prompt, limit, **checks):
        """Price the current request against the same snapshot used for admission."""
        with self.transaction() as data:
            key = normalize_model_name(model)
            sample = [r for r in self._recent if r[0] == key and len(r) >= 5][-STOP_LOSS_SAMPLE:]
            # Discount only demonstrated cache volume. Charge growth at input price.
            reads = min(prompt, min((r[4] for r in sample), default=0))
            typical = 8192 if limit else 512
            if sample:
                typical = max(2048 if limit else 512, max(r[3] for r in sample))
            pending = data["reserved"]
            if pending:
                # A synchronized burst has no feedback yet. Allow a long completion
                # and cover the gap left by the first, solo-sized reservation once.
                burst = BURST_OUTPUT_TOKENS
                price = self.engine.estimate_cost(model, 0, burst)
                if 0 < self.config.max_cost < 3 * price:
                    # Avoid reserving the entire budget for one speculative
                    # completion on expensive models or small budgets.
                    burst = int(burst * (self.config.max_cost / (3 * price)))
                typical = max(typical, burst)
            output = min(limit, typical) if limit else typical
            usage = UsageRecord(input_tokens=prompt - reads, cache_read_tokens=reads,
                                output_tokens=output)
            estimate = self.engine.calculate(model, usage).total_cost
            if pending:
                output_cost = self.engine.estimate_cost(model, 0, output)
                gap = len(pending) * output_cost - self.state.in_flight_usd
                estimate += min(output_cost, max(0, gap))
            return self.reserve(request_id, estimate, **checks)

    def estimate_next_cost(self, model: str | None = "") -> float:
        """Average cost of the last ``STOP_LOSS_SAMPLE`` requests (same model
        preferred, else any model); 0.0 with no history."""
        with self._lock:
            key = normalize_model_name(model)
            same = [row[1] for row in self._recent if key and row[0] == key][-STOP_LOSS_SAMPLE:]
            sample = same or [row[1] for row in self._recent][-STOP_LOSS_SAMPLE:]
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
        with self.transaction(persist):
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
                alerts=list(decision.alerts),
                metering_status="NOT_APPLICABLE",
            )
            self.state.blocked_count += 1
            self.state.estimated_stop_loss_usd += saved
            self.state.updated_at = ts
            if persist:
                self.commit("request_blocked", event)
            return event

    def reset(self, now: float | None = None, persist: bool = True) -> FuseState:
        """Close the fuse and clear detector streaks and the burn-rate window.

        Cumulative cost / blocked count / stop-loss are kept, ``reset_count``
        is bumped and ``last_reset_at`` set. Note: if spend is still over
        ``max_cost`` the next check trips again (raise the budget to continue).
        """
        with self.transaction(persist):
            ts = time.time() if now is None else now
            self.state.tripped = False
            self.state.reason = None
            self.state.message = None
            self.state.tripped_at = None
            self.state.reset_count += 1
            self.state.last_reset_at = ts
            self.state.updated_at = ts
            self.loop_detector.reset()
            self.cache_detector.reset(clear_history=True)
            self._recent.clear()
            self._budget_warned = False
            self.state.cache_cause = ""
            self._window.clear()
            if persist:
                self.commit("fuse_reset")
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

    def status(self, now: float | None = None, *, refresh=False) -> dict[str, Any]:
        """JSON-friendly snapshot for ``fusetap status``-style output."""
        with self._lock:
            if refresh and self._tx is None:
                store = SessionStore(get_fusetap_dir(self.base_dir), self.session_id)
                with store._transaction(inspect=True) as db:
                    self._restore(store._state(db))
            usd, n = self.window_cost(now)
            return {
                "session_id": self.session_id,
                "state": self.state.to_dict(),
                "capability": self.state.capability,
                "metering": ("METERING DEGRADED" if self._unsettled or self.state.unsettled_risk_usd
                             else "COMPLETE"),
                "config": self.config.to_dict(),
                "window_cost_usd": usd,
                "window_requests": n,
                "burn_rate_per_min": self.burn_rate_per_min(now),
                "loop_streaks": self.loop_detector.streaks,
            }

    # ------------------------------------------------------------------ #
    # Rehydration
    # ------------------------------------------------------------------ #

    @classmethod
    def from_ledger(
        cls,
        session_id: str,
        config: FuseConfig | None = None,
        base_dir: str | Path | None = None,
        engine: PricingEngine | None = None,
    ) -> "CircuitBreaker":
        breaker = cls(session_id, config, base_dir, engine)
        with breaker.transaction():
            return breaker


__all__ = ["CircuitBreaker", "STOP_LOSS_SAMPLE"]
