"""Contention, recovery and interchange checks for the SQLite session store."""
import multiprocessing as mp
import sqlite3
from contextlib import closing

import pytest

from fusetap.breaker import CircuitBreaker
from fusetap.ledger import NANO, list_sessions, load_events, summarize_session
from fusetap.models import FuseConfig, RequestEvent, UsageRecord
from fusetap.storage import SessionStore, _pack, _unpack


def _contender(home, barrier, i):
    br = CircuitBreaker("burst", FuseConfig(max_cost=1), base_dir=home)
    key = f"request-{i}"
    barrier.wait(30)
    # Both paths reserve exactly $0.25 at the built-in GPT-5 rates.
    if i % 2:
        decision = br.reserve_estimated(key, "gpt-5", 199992, 1)
    else:
        decision = br.reserve(key, .25)
    store = SessionStore(home, "burst")
    if decision.allowed:
        for _ in range(2):
            br.record_event(RequestEvent(request_id=key, model="gpt-5",
                                         usage=UsageRecord(input_tokens=199992, output_tokens=1)))
    for j in range(12):
        store.record("tool_started", f"tool-{i}-{j}")
        store.record("tool_finished", f"shared-{j}")


def test_concurrent_first_open_admission_and_settlement(tmp_path):
    # No destination DB yet. All 20 writers race to migrate the same paid event.
    old = SessionStore(tmp_path / "old", "burst")
    old.record("usage_observed", "prior", 200_000_000)
    store = SessionStore(tmp_path, "burst")
    journal = old.export_jsonl(store.path / "events.jsonl")
    original = journal.read_bytes()
    ctx = mp.get_context("fork")
    barrier = ctx.Barrier(20)
    children = [ctx.Process(target=_contender, args=(tmp_path, barrier, i)) for i in range(20)]
    for p in children:
        p.start()
    try:
        for p in children:
            p.join(45)
            assert p.exitcode == 0
    finally:
        for p in children:
            if p.is_alive():
                p.kill()
                p.join()
    state = store.read()
    assert state["confirmed"] == 950_000_000
    assert not state["reserved"] and not state["unsettled"]
    assert len(state["settled"]) == 3
    assert journal.read_bytes() == original
    rows = list(store.iter_events())
    assert len(rows) == 1 + 3 * 2 + 20 * 12 + 12
    assert [r["sequence"] for r in rows] == list(range(1, len(rows) + 1))
    assert len({r["event_id"] for r in rows}) == len(rows)
    confirmed, pending = 0, {}
    for row in rows:
        key = row["request_id"]
        if row["kind"] == "request_admitted":
            pending[key] = row["amount"]
        if row["kind"] == "request_completed":
            assert pending.pop(key) == row["amount"]
        if row["kind"] in ("request_completed", "usage_observed"):
            confirmed += row["amount"]
        assert confirmed + sum(pending.values()) <= NANO
    assert confirmed == state["confirmed"] and not pending


def test_busy_timeout_and_wal_reader(tmp_path):
    store = SessionStore(tmp_path, "locked", timeout=.05)
    prior = store.record("usage_observed", "first", 7)
    with store._locked() as (db, state):
        assert db.execute("PRAGMA journal_mode").fetchone() == ("wal",)
        assert db.execute("PRAGMA synchronous").fetchone() == (2,)
        assert db.execute("PRAGMA busy_timeout").fetchone() == (50,)
        store._commit(db, state, "usage_observed", "second", 5)
        assert store.read() == prior
        assert [r["event_id"] for r in store.iter_events()] == ["first"]
        with pytest.raises(TimeoutError, match="busy") as failure:
            store.record("usage_observed", "third", 3)
        assert failure.value.__cause__.sqlite_errorcode == sqlite3.SQLITE_BUSY
    assert store.record("usage_observed", "third", 3)["confirmed"] == 15


@pytest.mark.parametrize("point", ["after_insert", "before_projection", "before_commit"])
def test_exception_rolls_back_entire_ingest(tmp_path, point):
    log = tmp_path / "input"
    log.write_bytes(b'1\n2\n3\n')
    original = SessionStore(tmp_path, "rollback")
    before = original.record("usage_observed", "prior", 7)

    def fail(stage):
        if stage == point:
            raise RuntimeError("injected")

    with pytest.raises(RuntimeError, match="injected"):
        SessionStore(tmp_path, "rollback", fault=fail).ingest(log, int)
    assert original.read() == before
    assert original.ingest(log, int)["confirmed"] == 13
    assert original.ingest(log, int)["sequence"] == 4


def test_breaker_rollback_on_first_transaction(tmp_path):
    br = CircuitBreaker("rollback", FuseConfig(max_cost=1), base_dir=tmp_path)
    with pytest.raises(RuntimeError, match="abort"):
        with br.transaction():
            assert br.reserve("a", .5).allowed
            br.record_event(RequestEvent(request_id="a", model="gpt-5",
                                         usage=UsageRecord(output_tokens=110000)))
            assert br.tripped
            raise RuntimeError("abort")
    assert not br.tripped and br.total_cost == 0
    assert br.estimate_next_cost() == 0
    assert br.reserve("a", 1).allowed


def test_corrupt_database_never_reimports_stale_legacy(tmp_path):
    store = SessionStore(tmp_path, "damage")
    store.record("usage_observed", "before", 3)
    store.export_jsonl(store.path / "events.jsonl")
    store.record("usage_observed", "after", 7)
    damaged = b"invalid header!!" + store.db_path.read_bytes()[16:]
    store.db_path.write_bytes(damaged)
    with pytest.raises(sqlite3.DatabaseError) as failure:
        store.record("usage_observed", "new", 1)
    assert failure.value.sqlite_errorcode == sqlite3.SQLITE_NOTADB
    assert store.db_path.read_bytes() == damaged


def test_corrupt_event_aborts_export_and_replay(tmp_path, drop_projection):
    store = SessionStore(tmp_path, "damage")
    store.record("usage_observed", "paid", 5)
    dest = store.export_jsonl(tmp_path / "audit.jsonl")
    before = dest.read_bytes()
    with closing(sqlite3.connect(store.db_path)) as db, db:
        db.execute("UPDATE events SET payload='{}'")
    with pytest.raises(ValueError, match="checksum"):
        store.export_jsonl(dest)
    assert dest.read_bytes() == before
    drop_projection("damage", tmp_path)
    with pytest.raises(ValueError, match="checksum"):
        store.read()


def test_export_roundtrip_and_legacy_discovery(tmp_path):
    sid = "旧/会话"
    home = tmp_path / "original"
    br = CircuitBreaker(sid, base_dir=home)
    br.reserve("a", .25)
    br.record_event(RequestEvent(request_id="a", model="gpt-5", usage=UsageRecord(output_tokens=200)))
    br.reserve("b", .15)
    br.record_event(RequestEvent(request_id="b", metering_status="MISSING"))
    br.reset()
    src = SessionStore(home, sid)
    dst = SessionStore(tmp_path, sid)
    journal = src.export_jsonl(dst.path / "events.jsonl")
    raw = journal.read_bytes()
    rows = list(src.iter_events())
    assert raw.endswith(b"\n")
    assert [_unpack(line) for line in raw.splitlines()] == rows
    assert list_sessions(tmp_path) == [sid] and not dst.db_path.exists()
    assert summarize_session(sid, tmp_path) == summarize_session(sid, home)
    assert list_sessions(tmp_path) == [sid] and dst.db_path.exists()
    assert load_events(sid, tmp_path) == load_events(sid, home)
    assert list(dst.iter_events()) == rows
    assert dst.read() == src.read()
    assert dst.record("usage_observed", rows[0]["event_id"], 99) == src.read()
    assert dst.record("request_completed", "retry", 1, request_id="a") == src.read()
    assert dst.export_jsonl(tmp_path / "again.jsonl").read_bytes() == raw
    for path in (dst.db_path, journal):
        with pytest.raises(ValueError, match="overwrite"):
            dst.export_jsonl(path)


def test_legacy_import_retry_and_bad_lines(tmp_path):
    src = SessionStore(tmp_path / "old", "legacy")
    src.record("usage_observed", "one", 4)
    src.record("usage_observed", "two", 8)
    one, two = map(_pack, src.iter_events())
    raw = b"\n".join([one, one, b"not json", b"{}", two, b'{"incomplete"'])

    def fail(point):
        if point == "during_migration":
            raise RuntimeError("interrupted migration")

    store = SessionStore(tmp_path, "legacy", fault=fail)
    journal = store.path / "events.jsonl"
    journal.write_bytes(raw)
    with pytest.raises(RuntimeError, match="interrupted migration"):
        store.read()
    assert not store.db_path.exists()
    with pytest.warns(UserWarning) as alerts:
        fresh = SessionStore(tmp_path, "legacy")
        assert fresh.read() == src.read()
    assert [str(w.message).split()[0] for w in alerts] == ["corrupt", "corrupt", "truncated"]
    fresh.record("usage_observed", "three", 16)
    assert SessionStore(tmp_path, "legacy").read()["confirmed"] == 28
    assert journal.read_bytes() == raw


def test_connections_close_even_on_failure_or_partial_iteration(tmp_path, monkeypatch):
    # Retain strong references so garbage collection cannot hide missing close().
    connections = []
    connect = sqlite3.connect

    def capture(*args, **kwargs):
        db = connect(*args, **kwargs)
        connections.append(db)
        return db

    monkeypatch.setattr(sqlite3, "connect", capture)
    store = SessionStore(tmp_path, "handles")
    store.record("usage_observed", "first", 1)
    store.record("usage_observed", "second", 2)
    store.read()
    store.view()
    rows = store.iter_events()
    assert next(rows)["event_id"] == "first"
    store.export_jsonl(tmp_path / "audit.jsonl")
    assert list_sessions(tmp_path) == ["handles"]
    with pytest.raises(ValueError, match="nonnegative"):
        store.record("usage_observed", "invalid", -1)
    assert connections
    for db in connections:
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            db.execute("SELECT 1")


def test_admission_preserves_integer_exposure(tmp_path):
    # Converting this committed amount to float USD and back loses one nanodollar.
    spent = 2**53 + 1
    store = SessionStore(tmp_path, "precision")
    store.record("usage_observed", "paid", spent)
    budget = 10_000_000
    br = CircuitBreaker("precision", FuseConfig(max_cost=budget), base_dir=tmp_path)
    remaining = budget * NANO - spent
    assert not br.reserve("over", (remaining + 1) / NANO).allowed
    assert br.reserve("exact", remaining / NANO).allowed
    assert store.read()["reserved"] == {"exact": remaining}


def test_truncated_db_never_reimports_stale_legacy_on_write(tmp_path):
    old = SessionStore(tmp_path / "old", "s")
    old.record("usage_observed", "old", 200_000_000)
    store = SessionStore(tmp_path, "s")
    old.export_jsonl(store.path / "events.jsonl")
    assert store.record("usage_observed", "new", 900_000_000)["confirmed"] == 1_100_000_000
    br = CircuitBreaker("s", FuseConfig(max_cost=1), base_dir=tmp_path)
    assert not br.check_before_request().allowed
    store.db_path.write_bytes(b"")
    for action in (br.check_before_request, store.read, lambda: store.view(diagnostics=True),
                   lambda: store.record("usage_observed", "another", 1)):
        with pytest.raises(ValueError, match="version"):
            action()
        assert store.db_path.read_bytes() == b""


def test_existing_unversioned_database_is_never_initialized(tmp_path):
    store = SessionStore(tmp_path, "s")
    with closing(sqlite3.connect(store.db_path)) as db:
        db.execute("CREATE TABLE unrelated (id INTEGER)")
    original = store.db_path.read_bytes()
    for action in (store.read, lambda: store.view(diagnostics=True),
                   lambda: store.record("usage_observed", "new", 1)):
        with pytest.raises(ValueError, match="version"):
            action()
    assert store.db_path.read_bytes() == original


def test_sequence_gap_rejected_by_all_writers(tmp_path):
    from fusetap.ledger import append_event, save_fuse_state

    store = SessionStore(tmp_path, "s")
    store.record("usage_observed", "one", 10)
    store.record("usage_observed", "two", 20)
    with closing(sqlite3.connect(store.db_path)) as db, db:
        db.execute("DELETE FROM events WHERE sequence=1")
    br = CircuitBreaker("s", base_dir=tmp_path)
    event = RequestEvent(session_id="s", model="gpt-5", usage=UsageRecord(output_tokens=10))
    for action in (lambda: br.record_event(event), lambda: br.reserve("r", .25),
                   lambda: append_event(event, tmp_path), lambda: save_fuse_state(br.state, tmp_path)):
        with pytest.raises(ValueError, match="lost"):
            action()
    with closing(sqlite3.connect(store.db_path)) as db:
        assert db.execute("SELECT sequence FROM events").fetchall() == [(2,)]
        assert db.execute("SELECT sequence FROM session").fetchone() == (2,)


def test_export_sync_before_publish_and_reserved_names(tmp_path, monkeypatch):
    import os

    store = SessionStore(tmp_path, "s")
    store.record("usage_observed", "one", 1)
    dest = tmp_path / "out.jsonl"
    for name in ("STATE.DB", "State.DB-WAL", "State.db-SHM", "STATE.db-Journal"):
        with pytest.raises(ValueError, match="overwrite"):
            store.export_jsonl(tmp_path / name)

    def fail_sync(fd):
        assert os.fstat(fd).st_size > 0
        raise OSError("sync failed")

    monkeypatch.setattr(os, "fsync", fail_sync)
    with pytest.raises(OSError, match="sync failed"):
        store.export_jsonl(dest, overwrite=False)
    assert not dest.exists()
    dest.write_bytes(b"original")
    with pytest.raises(OSError, match="sync failed"):
        store.export_jsonl(dest)
    assert dest.read_bytes() == b"original"
