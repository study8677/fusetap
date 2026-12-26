import json
import multiprocessing as mp
import os
import signal
from contextlib import nullcontext

import pytest

from fusetap.storage import SessionStore


def charge(row):
    return row["cost"]


def worker(home, barrier, index):
    store = SessionStore(home, "shared")
    assert store.read()["tripped"]
    barrier.wait(30)
    if index == 0:
        store.record("fuse_reset", "reset")
    for i in range(10):
        if index % 2:
            store.ingest(home / "input", charge)
        else:
            key = f"{index}-{i}"
            store.record("request_admitted", "start" + key, 5, request_id=key)
            for retry in range(2):
                store.record("request_completed", f"end{retry}-{key}", 4, request_id=key)


def test_mixed_writers_and_reset(tmp_path):
    store = SessionStore(tmp_path, "shared")
    store.record("fuse_tripped", "trip")
    (tmp_path / "input").write_bytes(b'{"cost":3}\n' * 100)
    ctx = mp.get_context("fork")
    barrier = ctx.Barrier(20)
    children = [ctx.Process(target=worker, args=(tmp_path, barrier, i)) for i in range(20)]
    for p in children:
        p.start()
    for p in children:
        p.join(45)
        assert p.exitcode == 0
    state = store.read()
    assert not state["tripped"] and state["trips"] == state["resets"] == 1
    assert state["confirmed"] == 700 and not state["reserved"]
    rows = [json.loads(line) for line in (store.path / "events.jsonl").read_bytes().splitlines()]
    assert [r["sequence"] for r in rows] == list(range(1, 303))
    assert len({r["event_id"] for r in rows}) == 302
    assert set(state["settled"]) == {f"{j}-{i}" for j in range(0, 20, 2) for i in range(10)}
    store.snapshot.unlink()
    assert store.read() == state


def crash(home, target, proxy):
    def kill(point):
        if target == point:
            os.kill(os.getpid(), signal.SIGKILL)
    store = SessionStore(home, "s", fault=kill)
    if proxy:
        store.record("request_completed", "settle", 7, request_id="r")
    else:
        store.ingest(home / "input", charge)


@pytest.mark.parametrize("proxy", [False, True], ids=["hook", "proxy"])
@pytest.mark.parametrize("point", [
    "before_append", "mid_append", "before_newline", "after_newline",
    "after_fsync", "mid_snapshot", "before_replace", "after_replace",
])
def test_sigkill(tmp_path, point, proxy):
    store = SessionStore(tmp_path, "s")
    store.record("usage_observed", "previous", 11)
    if proxy:
        store.record("request_admitted", "admit", 12, request_id="r")
    before = store.read()
    path = tmp_path / "input"
    path.write_bytes(b'{"cost":7}\n')
    child = mp.get_context("fork").Process(target=crash, args=(tmp_path, point, proxy))
    child.start()
    child.join(10)
    assert child.exitcode == -signal.SIGKILL
    disk = json.loads(store.snapshot.read_bytes())
    disk.pop("checksum")
    if point == "after_replace":
        assert disk["confirmed"] == 18
    else:
        assert disk == before
    fresh = SessionStore(tmp_path, "s")
    partial = point in ("mid_append", "before_newline")
    with pytest.warns(UserWarning, match="truncated") if partial else nullcontext():
        recovered = fresh.read()
    assert recovered["confirmed"] == (11 if partial or point == "before_append" else 18)
    if proxy and recovered["confirmed"] == 11:
        assert recovered["reserved"] == {"r": 12}
    for i in range(2):
        if proxy:
            state = fresh.record("request_completed", f"retry{i}", 7, request_id="r")
            assert not state["reserved"]
        else:
            state = fresh.ingest(path, charge)
            assert list(state["cursors"].values()) == [path.stat().st_size]
        assert state["confirmed"] == 18 and state["sequence"] == before["sequence"] + 1
    fresh.snapshot.unlink()
    with pytest.warns(UserWarning, match="corrupt") if partial else nullcontext():
        assert fresh.read() == state


@pytest.mark.parametrize("damage", ["delete", "truncate", "alter"])
def test_rebuild(tmp_path, damage):
    store = SessionStore(tmp_path, "s")
    store.record("usage_observed", "paid", 10)
    store.record("request_admitted", "start", 25, request_id="r")
    store.record("request_interrupted", "missing", request_id="r")
    store.record("fuse_tripped", "trip")
    store.record("request_blocked", "block")
    store.snapshot.unlink()
    assert store.read()["tripped"]
    store.record("fuse_reset", "reset")
    if damage == "delete":
        store.snapshot.unlink()
    elif damage == "truncate":
        store.snapshot.write_bytes(b'{"')
    else:
        data = json.loads(store.snapshot.read_bytes())
        data["confirmed"] = 0
        store.snapshot.write_text(json.dumps(data))
    with pytest.warns(UserWarning, match="rebuilding") if damage != "delete" else nullcontext():
        state = store.read()
    assert state["confirmed"] == 10 and state["unsettled"] == {"r": 25}
    assert state["trips"] == state["resets"] == state["blocks"] == 1
    assert not state["tripped"]
    for i in range(2):
        state = store.record("request_completed", str(i), 16, request_id="r")
        assert state["confirmed"] == 26 and not state["unsettled"]


def test_split_and_corrupt(tmp_path):
    path = tmp_path / "input"
    complete = b'{"cost":1}\n'
    path.write_bytes(complete)
    store = SessionStore(tmp_path, "s")
    for piece in (b'{"co', b'st":2}', b''):
        with path.open("ab") as file:
            file.write(piece)
        state = store.ingest(path, charge)
        assert state["confirmed"] == 1
        assert list(state["cursors"].values()) == [len(complete)]
    with path.open("ab") as file:
        file.write(b'\n')
    with (store.path / "events.jsonl").open("ab") as file:
        file.write(b'bad\n')
    with pytest.warns(UserWarning, match="corrupt"):
        store.ingest(path, charge)
    assert store.ingest(path, charge)["confirmed"] == 3


def test_session_isolation(tmp_path):
    names = ["测试", "会话", "a/b", "a_b", "default"]
    for i, name in enumerate(names):
        SessionStore(tmp_path, name).record("usage_observed", "first", i)
    for i, name in enumerate(names):
        assert SessionStore(tmp_path, name).read()["confirmed"] == i


def test_log_loss_fails_closed(tmp_path):
    store = SessionStore(tmp_path, "s")
    store.record("usage_observed", "paid", 10)
    log = store.path / "events.jsonl"
    log.write_bytes(log.read_bytes()[:30])
    with pytest.warns(UserWarning) as alerts, pytest.raises(ValueError, match="lost"):
        store.read()
    assert any("truncated" in str(w.message) for w in alerts)
    assert json.loads(store.snapshot.read_bytes())["confirmed"] == 10
