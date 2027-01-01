"""Regression tests for the Wave 1 breaker, detector and journal findings."""
import io
import json
import sqlite3
from contextlib import closing
from copy import deepcopy
from itertools import permutations, product
from unittest.mock import patch

import pytest

from fusetap import (
    CacheAvalancheDetector,
    CircuitBreaker,
    CostBreakdown,
    FuseConfig,
    FuseReason,
    LoopDetector,
    PricingEngine,
    RequestEvent,
    UsageRecord,
    compute_error_signature,
    compute_request_fingerprint,
    get_fusetap_dir,
    load_fuse_state,
    save_fuse_state,
    summarize_session,
)
from fusetap.control import ownership, reset_session
from fusetap.ledger import NANO
from fusetap.storage import SessionStore, _pack, _unpack


def charge(nanos, **fields):
    return RequestEvent(cost=CostBreakdown(total_cost=nanos / NANO), **fields)


def test_stale_save_cannot_clear_latch(drop_projection):
    first = CircuitBreaker("s", FuseConfig(max_loop=2))
    first.record_event(RequestEvent(request_fingerprint="x"))
    stale = load_fuse_state("s")
    other = CircuitBreaker.from_ledger("s", first.config)
    trip = other.record_event(RequestEvent(request_fingerprint="x"), now=12).state
    assert trip.tripped
    save_fuse_state(stale)
    for _ in range(2):
        decision = first.check_before_request("new")
        assert not decision.allowed and decision.reason == FuseReason.LOOP_DETECTED
        assert decision.state.tripped_at == 12
        assert decision.state.reset_count == 0
        drop_projection("s")
    assert first.reset(now=15).reset_count == 1
    assert other.check_before_request("new").allowed


def test_legacy_stale_projection_replays_original_trip(drop_projection):
    br = CircuitBreaker("s", FuseConfig(max_loop=2))
    for t in (10, 20):
        br.record_event(RequestEvent(request_fingerprint="x"), now=t)
    store = SessionStore(get_fusetap_dir(), "s")
    with closing(sqlite3.connect(store.db_path)) as db, db:
        # Simulate a pre-fix state event and its valid but stale checkpoint.
        first = _unpack(db.execute("SELECT payload FROM events WHERE sequence=1").fetchone()[0])
        stale = dict(first, kind="state", event_id="stale", sequence=3)
        stale.pop("observation")
        db.execute("INSERT INTO events VALUES (3, 'stale', NULL, 0, ?)", (_pack(stale),))
        snapshot = _unpack(db.execute("SELECT projection FROM session").fetchone()[0])
        snapshot.pop("index_digest", None)
        snapshot.update(sequence=3, projection=stale["projection"], tripped=False)
        db.execute("UPDATE session SET sequence=3, projection=?", (_pack(snapshot),))
    for _ in range(2):
        state = load_fuse_state("s")
        assert state.tripped and state.reason == FuseReason.LOOP_DETECTED
        assert state.tripped_at == 20
        drop_projection("s")


@pytest.mark.parametrize("assignment", [
    "settled=NULL", "settled='wrong'", "event_id='wrong'", "amount=0",
])
def test_index_damage_rejects_writes_with_intact_projection(assignment):
    store = SessionStore(get_fusetap_dir(), "s")
    br = CircuitBreaker("s")
    br.record_event(charge(200_000_000, request_id="r"))
    store.record("cursor", "later")
    with closing(sqlite3.connect(store.db_path)) as db, db:
        db.execute(f"UPDATE events SET {assignment} WHERE sequence=1")
        before = db.execute("SELECT projection FROM session").fetchone()
    for action in (
        lambda: br.reserve("new", .1),
        lambda: br.record_event(charge(200_000_000, request_id="r")),
        lambda: store.record("request_completed", "retry", 1, request_id="r"),
    ):
        with pytest.raises(ValueError, match="index mismatch"):
            action()
    assert br.total_cost == .2
    with closing(sqlite3.connect(store.db_path)) as db:
        assert db.execute("SELECT projection FROM session").fetchone() == before
        assert db.execute("SELECT count(*) FROM events").fetchone() == (2,)


@pytest.mark.parametrize("mixed", [False, True])
def test_report_uses_committed_amounts(cli, drop_projection, mixed):
    store = SessionStore(get_fusetap_dir(), "s")
    store.record("usage_observed", "e", 200_000_000)
    store.record("request_admitted", "a", NANO, request_id="a")
    store.record("request_completed", "b", 5, request_id="a")
    store.record("request_interrupted", "risk", NANO, request_id="b")
    if mixed:
        CircuitBreaker("s").record_event(charge(20_000_000, model="m", request_id="c"))
    expected = store.read()["confirmed"] / NANO
    for command in ("status", "receipt"):
        result = cli(command, "s", "--json")
        assert result.returncode == 0, result.stderr
        report = json.loads(result.stdout)
        assert report["total_cost_usd"] == report["fuse_state"]["total_cost_usd"] == expected
        assert report["request_count"] == int(mixed)
        drop_projection("s")
    summary = summarize_session("s")
    assert summary.total_cost_usd == expected
    assert set(summary.model_breakdown) == ({"m"} if mixed else set())


@pytest.mark.parametrize("persist", [True, False])
def test_metering_tracks_unresolved_ids_including_zero_risk(drop_projection, persist):
    engine = PricingEngine(load_env=False, overrides={"free": dict(input=0, output=0)})
    br = CircuitBreaker("s", engine=engine)
    for key, status in [("a", "MISSING"), ("b", "PARTIAL")]:
        usage = UsageRecord(input_tokens=20 if status == "PARTIAL" else 0)
        br.record_event(RequestEvent(request_id=key, metering_status=status, model="free", usage=usage),
                        persist=persist)
        assert br.status()["metering"] == "METERING DEGRADED"
        assert br.state.unsettled_risk_usd == 0
    br.reset(persist=persist)
    if persist:
        drop_projection("s")
        br = CircuitBreaker.from_ledger("s")
        assert br.status(refresh=True)["metering"] == "METERING DEGRADED"
        br.reserve("reserved", .2)
        br.record_event(RequestEvent(request_id="reserved", metering_status="PARTIAL"))
        assert br.state.unsettled_risk_usd == .2
        br.record_event(RequestEvent(request_id="reserved"))
    for _ in range(2):
        br.record_event(RequestEvent(request_id="a"), persist=persist)
        assert br.status()["metering"] == "METERING DEGRADED"
    br.record_event(RequestEvent(request_id="b"), persist=persist)
    assert br.status()["metering"] == "COMPLETE"


@pytest.mark.parametrize("limit", [1, 2, 7, 127, 8192])
def test_short_write_export(limit):
    class ShortWriter(io.BytesIO):
        def write(self, data):
            return super().write(data[:limit])

    store = SessionStore(get_fusetap_dir(), "日志")
    for n in range(3):
        store.record("usage_observed", str(n), n)
    out = ShortWriter()
    store.write_jsonl(out)
    assert out.getvalue() == b"".join(_pack(e) + b"\n" for e in store.iter_events())


@pytest.mark.parametrize("result", [0, -1, None, True, 1.5, 10**9, OSError("disk full")])
def test_export_rejects_invalid_progress_or_midstream_failure(result):
    class BrokenWriter(io.BytesIO):
        def write(self, data):
            if not self.tell():
                return super().write(data[:3])
            if isinstance(result, OSError):
                raise result
            return result

    store = SessionStore(get_fusetap_dir(), "s")
    store.record("usage_observed", "one", 1)
    with pytest.raises(OSError):
        store.write_jsonl(BrokenWriter())


def test_reset_requires_fresh_explicit_evidence():
    br = CircuitBreaker("s")
    old = br.reset(now=10).to_dict()
    valid = dict(old, reset_count=2, last_reset_at=20, updated_at=20)
    store = SessionStore(get_fusetap_dir(), "s")
    with ownership(store.path) as acquired, patch("http.client.HTTPConnection") as connection:
        assert acquired
        (store.path / "runtime.json").write_text(json.dumps(dict(port=1234, token="local")))
        response = connection.return_value.getresponse.return_value
        response.status = 200
        bad = [
            {"session_id": "s"}, old, None, [], dict(valid, session_id="other"),
            dict(valid, tripped=True), dict(valid, tripped_at=12), dict(valid, reason="loop_detected"),
        ]
        for field, values in {
            "tripped": [None, 0, ""],
            "reset_count": [None, True, "2", 2.0, 0, -1],
            "last_reset_at": [None, False, "20", -1, float("inf"), float("nan")],
        }.items():
            bad.append({k: v for k, v in valid.items() if k != field})
            bad.extend(dict(valid, **{field: v}) for v in values)
        for state in bad:
            response.read.return_value = json.dumps({"state": state}).encode()
            with pytest.raises(RuntimeError):
                reset_session("s", None)
        response.read.return_value = json.dumps({"state": valid}).encode()
        assert reset_session("s", None).to_dict() == valid


def reference_window(rows, end, duration):
    active = [(i, n, key) for i, (t, n, key) in enumerate(rows) if end - duration <= t <= end]
    return sum(n for _, n, _ in active), len({key or i for i, _, key in active})


@pytest.mark.parametrize("samples", [
    [(100, 600, ""), (110, 600, ""), (200, 50, "")],
    [(80, 400, ""), (120, 300, "a"), (140, 400, "b"), (170, 100, "")],
    [(90, 700, "a"), (90, 600, "a"), (151, 900, "b")],
    [(50, 800, "a"), (111, 500, "b"), (172, 700, "c")],
])
def test_burn_rate_permutations_match_all_historical_windows(samples):
    cfg = FuseConfig(max_rate_per_min=1000 / NANO, max_loop=0)
    for order in permutations(samples):
        br = CircuitBreaker("s", cfg)
        for i, (ts, nanos, key) in enumerate(order, 1):
            br.record_event(charge(nanos, logical_id=key), now=ts, persist=False)
            rows = order[:i]
            expected = False
            # Querying the future must not change any previous window.
            assert br.status(now=1000)["window_requests"] == 0
            for end, _, _ in rows:
                spend, count = reference_window(rows, end, cfg.rate_window_sec)
                assert br.window_cost(end) == (spend / NANO, count)
                expected |= count >= 2 and spend > 1000
            assert br.tripped == expected


def test_late_observation_after_restart_and_reset(drop_projection):
    cfg = FuseConfig(max_rate_per_min=.1)
    br = CircuitBreaker("s", cfg)
    for times in [(90, 100), (100, 90), (100, 200, 90)]:
        br.reset(now=1)
        for ts in times:
            br.record_event(RequestEvent(timestamp=ts, model="gpt-5", usage=UsageRecord(output_tokens=6000)))
            drop_projection("s")
            br = CircuitBreaker.from_ledger("s", cfg)
        assert br.window_cost(100) == (.12, 2)
        assert br.state.reason == FuseReason.BURN_RATE_EXCEEDED
    br.reset(now=250)
    drop_projection("s")
    br = CircuitBreaker.from_ledger("s", cfg)
    assert br.window_cost(100) == (0, 0)
    assert not br.tripped


@pytest.mark.parametrize("rate,seconds,cap", [
    (.03, 60, 30_000_000), (.12, 60, 120_000_000), (.12, 2.5, 5_000_000),
    (.1, 90, 150_000_000), (.06, 1, 1_000_000),
])
def test_exact_rate_cap_partitions_and_inclusive_time_boundary(rate, seconds, cap):
    cfg = FuseConfig(max_rate_per_min=rate, rate_window_sec=seconds, max_loop=0)
    for first, delta in product([1, cap // 3, cap // 2, cap - 2], [-1, 0, 1]):
        br = CircuitBreaker("s", cfg)
        assert br.rate_cap_usd == cap / NANO
        br.record_event(charge(first), now=100, persist=False)
        br.record_event(charge(cap - first + delta), now=100 + seconds, persist=False)
        assert br.window_cost(100 + seconds) == ((cap + delta) / NANO, 2)
        assert br.window_cost(100 + seconds + .001)[1] == 1
        assert br.tripped == (delta > 0)


def test_priced_rate_equality_allows_next_request():
    br = CircuitBreaker("s", FuseConfig(max_rate_per_min=.12))
    for n in (1000, 11000, 1):
        assert br.check_before_request().allowed
        br.record_event(RequestEvent(model="gpt-5", usage=UsageRecord(output_tokens=n)))
    assert br.state.reason == FuseReason.BURN_RATE_EXCEEDED


@pytest.mark.parametrize("total,trip", [(2, False), (3, True)])
def test_rate_cap_between_whole_nanodollars(total, trip):
    br = CircuitBreaker("s", FuseConfig(max_rate_per_min=5 / NANO, rate_window_sec=30))
    br.record_event(charge(1), now=10, persist=False)
    br.record_event(charge(total - 1), now=40, persist=False)
    assert br.tripped == trip


@pytest.mark.parametrize("start,span", [(.1, 60), (1.1, 15), (90.05, 60)])
@pytest.mark.parametrize("late", [True, False])
def test_fractional_timestamp_at_expiry_is_inclusive(start, span, late):
    br = CircuitBreaker("s", FuseConfig(rate_window_sec=span))
    end = start + span
    for t in ([end, start] if late else [start, end]):
        br.record_event(charge(600_000_000), now=t, persist=False)
    assert br.window_cost(end) == (1.2, 2)
    assert br.tripped


def test_legacy_dollar_window_accepts_new_nano_charges(tmp_path, drop_projection):
    br = CircuitBreaker("s", base_dir=tmp_path)
    for ts in (110, 210):
        br.record_event(charge(600_000_000), now=ts)
    store = SessionStore(get_fusetap_dir(), "s")
    with (store.path / "events.jsonl").open("wb") as log:
        for old in SessionStore(tmp_path, "s").iter_events():
            old.pop("rate_sample", None)
            # Old releases already evicted the first sample by the second commit.
            old["projection"]["window"] = [[old["observation"]["timestamp"], .6]]
            log.write(_pack(old) + b"\n")
    br = CircuitBreaker.from_ledger("s")
    assert br.window_cost(110) == (.6, 1)
    br.record_event(charge(400_000_001), now=100)
    drop_projection("s")
    br = CircuitBreaker.from_ledger("s")
    assert br.window_cost(110) == (1.000000001, 2)
    assert br.tripped


def test_loop_preflight_matches_observation_without_mutation():
    steps = [
        dict(fingerprint="x", tool_calls=["A"], error_signature="old"),
        dict(fingerprint="x", tool_calls=["A"], error_signature="new"),
        dict(tool_calls=["A"], logical_id="a"),
        dict(tool_calls=["B"], logical_id="b"),
        dict(logical_id="text"),
        dict(),
    ]
    for history in product(steps, repeat=3):
        detector = LoopDetector()
        for step in history:
            detector.observe(**step)
        snapshot = deepcopy(vars(detector))
        for probe in (steps[0], steps[1], dict(tool_calls=["A"]), dict(tool_calls=["B"]),
                      dict(tool_calls=["A"], logical_id="text"), dict(tool_calls=["A"], result="ok:1"),
                      dict(phase="start", tool_calls=["A"]), dict(phase="finish", error_signature="new")):
            expected = deepcopy(detector).observe(**probe, timestamp=15)
            assert detector.peek(**probe, timestamp=15) == expected, (history, probe)
            assert vars(detector) == snapshot


def test_changed_outcome_does_not_latch_at_preflight():
    br = CircuitBreaker("s")
    for _ in range(2):
        br.record_event(RequestEvent(request_fingerprint="x", tool_calls=["A"], error_signature="old"))
    assert br.check_before_request("x", ["A"], "new").allowed
    assert not CircuitBreaker.from_ledger("s").tripped


@pytest.mark.parametrize("container", ["context", "detail", "message"])
@pytest.mark.parametrize("field", [
    "id", "call_id", "timestamp", "created_at", "duration_ms", "elapsed_s", "attempt",
])
def test_structured_error_noise_and_progress(field, container):
    def failure(n, count):
        body = {"type": "timeout", container: {field: n, "failed": count}}
        return compute_error_signature(500, {"error": body})

    same = [failure(n, 12) for n in (1, 2, 3)]
    assert len(set(same)) == 1
    assert len({failure(1, n) for n in (12, 6, 1)}) == 3
    detector = LoopDetector()
    assert [bool(detector.observe(error_signature=s)) for s in same] == [False, False, True]


@pytest.mark.parametrize("api", ["chat", "responses"])
def test_fingerprint_canonicalizes_only_tool_argument_json(api):
    def fingerprint(arguments):
        call = dict(name="read", arguments=arguments)
        if api == "chat":
            body = {"messages": [dict(role="assistant", tool_calls=[dict(function=call)])]}
        else:
            body = {"input": [dict(type="function_call", **call)]}
        return compute_request_fingerprint("gpt-5", body)

    args = {"id": 1, "path": ["日志", {"timestamp": 4, "mode": "r"}]}
    forms = [json.dumps(args), json.dumps(args, indent=1, ensure_ascii=False),
             json.dumps(dict(reversed(args.items())))]
    same = [fingerprint(s) for s in forms]
    assert len(set(same)) == 1
    assert fingerprint(json.dumps(dict(args, id=2))) != same[0]
    assert fingerprint('{"x":') != fingerprint('{"y":')
    detector = LoopDetector()
    assert [bool(detector.observe(s)) for s in same] == [False, False, True]
    # Strings inside ordinary payloads remain literal.
    assert len({compute_request_fingerprint("m", [{"role": "user", "arguments": s}])
                for s in forms}) == 3


@pytest.mark.parametrize("timestamp", [0, 17, None])
@pytest.mark.parametrize("mode", ["identical", "alternating", "cycle"])
def test_all_loop_alerts_preserve_timestamps(timestamp, mode):
    detector = LoopDetector()
    sequence = "AAA" if mode == "identical" else "ABAB"
    with patch("fusetap.detector.time.time", return_value=50):
        for value in sequence:
            if mode == "cycle":
                alert = detector.observe(tool_calls=[value], result="result:" + value, timestamp=timestamp)
            else:
                alert = detector.observe(value, timestamp=timestamp)
    assert alert.timestamp == (50 if timestamp is None else timestamp)


@pytest.mark.parametrize("outcomes,trips", [
    (["ok:1", "ok:2", "ok:3", "ok:4"], False),
    (["ok:1", "ok:2"] * 3, False),
    (["ok:same"] * 3, True),
    ([""] * 3, True),
    (["result:12", "result:6", "result:1"], False),
    (["result:failed"] * 3, True),
])
def test_polling_tracks_progress_across_restart(outcomes, trips, drop_projection):
    for outcome in outcomes:
        br = CircuitBreaker.from_ledger("s")
        error = outcome if outcome.startswith("result:") else None
        br.record_event(RequestEvent(tool_calls=["poll"], error_signature=error), result=outcome)
        drop_projection("s")
    assert br.tripped == trips


@pytest.mark.parametrize("drop_percent", [10, 50, 70, 80, 90, 100])
@pytest.mark.parametrize("prompt,reads", [(10000, 10000), (15000, 10000), (10000, 8000)])
def test_exact_cache_drop_boundary_and_neighboring_tokens(drop_percent, prompt, reads):
    # The second prompt is 1/2 as long, so the exact boundary is integral.
    size = prompt // 2
    boundary = reads * (100 - drop_percent) // 200
    for current in range(max(0, boundary - 1), boundary + 2):
        detector = CacheAvalancheDetector(drop_ratio=drop_percent / 100)
        detector.observe(UsageRecord(input_tokens=prompt - reads, cache_read_tokens=reads))
        alerts = detector.observe(UsageRecord(input_tokens=size - current, cache_read_tokens=current))
        assert bool(alerts) == (current <= boundary)


@pytest.mark.parametrize("long", [0, 1, 4999, 10000])
@pytest.mark.parametrize("model", ["claude-sonnet-4-5", "custom"])
def test_rebuild_alert_uses_actual_write_premium(model, long):
    engine = PricingEngine(load_env=False, multiplier=2, overrides={
        "custom": dict(input=4, output=2, cache_write=5.5, cache_read=.25, multiplier=.75),
    })
    detector = CacheAvalancheDetector()
    usage = UsageRecord(input_tokens=500, output_tokens=20, cache_read_tokens=300,
                        cache_creation_tokens=10000, cache_write_1h_tokens=long)
    assert not detector.observe(usage, model, engine=engine)
    alert, = detector.observe(usage, model, engine=engine)
    price = engine.get_pricing(model)
    writes = (10000 - long) * price.cache_write + long * 2 * price.input
    expected = (writes - 10000 * price.cache_read) * engine.effective_multiplier(model) / 1_000_000
    assert alert.details["estimated_extra_cost_usd"] == pytest.approx(expected, abs=1e-12)
