import json
import sqlite3
from contextlib import closing

import pytest

from fusetap.ledger import events_path, get_fusetap_dir
from fusetap.storage import SessionStore, _unpack


def failed(result):
    assert result.returncode in (1, 2), result
    assert result.stderr.strip() and "Traceback" not in result.stderr
    assert not result.stdout


@pytest.mark.parametrize("args", [
    ("receipt",), ("status",), ("status", "--all"), ("export",), ("export", "missing"),
    ("receipt", ""), ("status", " "), ("export", "../s"), ("status", "a\nb"),
    ("status", "--session", "x", "y"), ("status", "s", "--all"), ("demo", "--session", ".."),
    ("receipt", "--width", "0"), ("demo", "--width", "1000000000"),
    ("watch", "missing.jsonl"), ("watch", ".", "--poll-interval", "nan"),
    ("export", "--output"), ("proxy", "--port", "65536"),
])
def test_invalid_invocations(cli, args):
    failed(cli(*args))
    assert not get_fusetap_dir().exists()


def test_demo_cache_diagnostics(cli):
    result = cli("demo", "--json", "--no-save")
    assert result.returncode == 0
    demo = json.loads(result.stdout)
    diff, = demo["prefix_diffs"]
    assert diff["turn"] == 6 and diff["cause"] == "system_prompt_mutated"
    assert demo["wasted_tokens"] == 60200
    assert demo["wasted_usd"] == pytest.approx(.16254)


def test_watcher_report_and_export(tmp_path, cli):
    sid = "旧/会话"
    path = tmp_path / "input.jsonl"
    path.write_text("".join(json.dumps({
        "model": "gpt-5", "system": f"PRIVATE {n}",
        "usage": {"input_tokens": 5000, "cached_input_tokens": n},
    }) + "\n" for n in [4096, 0]))
    result = cli("watch", str(path), "--session", sid)
    assert result.returncode == 0 and "[CAUSE: system_prompt_mutated]" in result.stderr

    for command in ("status", "receipt"):
        result = cli(command, "--session", sid, "--json")
        assert result.returncode == 0, result.stderr
        data = json.loads(result.stdout)
        assert data["storage"] == dict(backend="sqlite", journal_mode="wal", event_count=2, health="ok")
        assert data["wasted_tokens"] == 4096
        assert data["wasted_usd"] == pytest.approx(.004608)
        assert data["prefix_diffs"][0]["system_prompt"]["block_index"] == 0
        result = cli(command, sid)
        for expected in ("SQLite WAL", "2 events", "DB ok", "system_prompt block[0]",
                         "[CAUSE: system_prompt_mutated]", "4,096", "$0.004608"):
            assert expected in result.stdout
    assert "SQLite WAL ok" in cli("status", "--all").stdout
    result = cli("export", sid)
    assert result.returncode == 0 and "PRIVATE" not in result.stdout
    dest = tmp_path / "out.jsonl"
    assert cli("export", "--session", sid, "-o", str(dest)).returncode == 0
    raw = dest.read_bytes()
    assert raw.decode() == result.stdout
    assert [_unpack(line) for line in raw.splitlines()] == list(SessionStore(get_fusetap_dir(), sid).iter_events())
    for bad in (dest, tmp_path, tmp_path / "missing" / "out", events_path(sid),
                events_path(sid).with_name("events.jsonl")):
        failed(cli("export", sid, "--output", str(bad)))
    assert dest.read_bytes() == raw


@pytest.mark.parametrize("damage", ["empty", "header", "truncated", "checksum"])
def test_unusable_session(cli, tmp_path, damage):
    store = SessionStore(get_fusetap_dir(), "bad")
    store.read()
    if damage == "header":
        store.db_path.write_bytes(b"not a database")
    if damage == "truncated":
        store.db_path.write_bytes(b"")
    if damage == "checksum":
        store.record("usage_observed", "one", 1)
        store.record("usage_observed", "two", 2)
        with closing(sqlite3.connect(store.db_path)) as db, db:
            db.execute("UPDATE events SET payload='{}' WHERE sequence=2")
    before = store.db_path.read_bytes()
    for command in ("status", "receipt", "reset", "export"):
        failed(cli(command, "bad"))
    failed(cli("status", "--all"))
    dest = tmp_path / "bad.jsonl"
    failed(cli("export", "bad", "-o", str(dest)))
    assert not dest.exists()
    assert store.db_path.read_bytes() == before


def test_bad_paths_and_permissions(cli, tmp_path, monkeypatch, capsys):
    from fusetap.cli import main

    path = tmp_path / "plain-file"
    path.touch()
    failed(cli("demo", "--home", str(path)))
    failed(cli("watch", str(path)))
    failed(cli("status", "--home", ""))
    store = SessionStore(get_fusetap_dir(), "s")
    store.record("usage_observed", "one", 1)

    def deny(*args, **kwargs):
        raise PermissionError("Permission denied")

    # Exercise the same exceptions under root and unprivileged CI users.
    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, "connect", deny)
        assert main(["status", "s"]) == 1
        assert "Permission denied" in capsys.readouterr().err
    monkeypatch.setattr("fusetap.storage.NamedTemporaryFile", deny)
    assert main(["export", "s", "-o", str(tmp_path / "audit.jsonl")]) == 1
    assert "Permission denied" in capsys.readouterr().err


@pytest.mark.parametrize("command", [
    ["hook"], ["watch", "--receipt"], ["receipt", "s"], ["receipt", "--json"],
    ["status", "s"], ["status", "--all", "--json"], ["export", "s"], ["export", "s", "-o"],
    ["demo", "--no-save"], ["reset", "s"], ["storage"],
])
def test_d1_cold_start(cli, tmp_path, golden, command):
    SessionStore(get_fusetap_dir(), "s").record("usage_observed", "one", 1)
    if command[0] == "watch":
        command = [*command, str(golden / "claude.jsonl")]
    elif command[-1] == "-o":
        command = [*command, str(tmp_path / "out.jsonl")]
    probe = """
import sys
forbidden = {"httpx", "h11", "httpcore", "anyio"}
class Guard:
    def find_spec(self, fullname, *args):
        if fullname.split(".")[0] in forbidden:
            raise AssertionError("D1 import: " + fullname)

sys.meta_path.insert(0, Guard())
if sys.argv[1] == "storage":
    from fusetap.storage import SessionStore
    from fusetap.ledger import get_fusetap_dir
    assert SessionStore(get_fusetap_dir(), "s").read()["sequence"] == 1
else:
    from fusetap.cli import main
    assert main(sys.argv[1:]) == 0
assert not forbidden.intersection(sys.modules)
"""
    result = cli("-c", probe, *command, module=False, stdin=(golden / "hook.json").read_text())
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("damaged", [b"not json\n", b'{"partial"'])
def test_status_on_corrupt_only_legacy_does_not_create_db(cli, tmp_path, damaged):
    store = SessionStore(get_fusetap_dir(), "legacy")
    log = store.path / "events.jsonl"
    log.write_bytes(damaged)
    for command in ("status", "receipt", "export"):
        failed(cli(command, "legacy"))
        assert not store.db_path.exists()
    old = SessionStore(tmp_path / "old", "legacy")
    old.record("usage_observed", "paid", 123)
    old.export_jsonl(log)
    result = cli("status", "legacy", "--json")
    assert result.returncode == 0 and store.db_path.exists()
    assert json.loads(result.stdout)["storage"]["journal_mode"] == "wal"
    assert store.read()["confirmed"] == 123


def test_reset_bad_http_response(cli):
    import socket
    from concurrent.futures import ThreadPoolExecutor
    from fusetap.breaker import CircuitBreaker
    from fusetap.control import active_owner

    br = CircuitBreaker("active")
    with socket.socket() as listener, ThreadPoolExecutor(1) as pool:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        listener.settimeout(5)

        def respond():
            conn, _ = listener.accept()
            with conn:
                conn.settimeout(5)
                assert conn.recv(4096).startswith(b"POST /_fusetap/reset ")
                conn.sendall(b"invalid HTTP response\r\n\r\n")

        with active_owner(br, listener.getsockname()[1]):
            response = pool.submit(respond)
            result = cli("reset", "active")
            response.result()
    failed(result)
    assert "control request failed" in result.stderr


@pytest.mark.parametrize("source", ["watch", "hook"])
def test_latest_session_accepts_embedded_id(cli, tmp_path, source):
    sid = "/abs/sess"
    row = dict(session_id=sid, model="gpt-5", usage=dict(input_tokens=5000))
    if source == "watch":
        path = tmp_path / "input.jsonl"
        path.write_text(json.dumps(row) + "\n")
        result = cli("watch", str(path))
    else:
        result = cli("hook", stdin=json.dumps(dict(row, hook_event_name="PreToolUse", tool_name="Bash")))
    assert result.returncode == 0, result.stderr
    all_sessions = cli("status", "--all", "--json")
    assert all_sessions.returncode == 0
    latest, = json.loads(all_sessions.stdout)
    assert latest["session_id"] == sid
    for command in ("status", "receipt"):
        result = cli(command, "--json")
        assert result.returncode == 0, result.stderr
        assert json.loads(result.stdout) == latest
        failed(cli(command, sid))


def test_reset_preserves_status_spend_precision(cli):
    SessionStore(get_fusetap_dir(), "s").record("usage_observed", "one", 1_234_567)
    status = cli("status", "s")
    reset = cli("reset", "s")
    assert status.returncode == reset.returncode == 0
    assert "$0.001234567" in status.stdout
    assert "total spend: $0.001234567" in reset.stdout
