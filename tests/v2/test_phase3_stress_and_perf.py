"""Offline stress gates. Barriers force overlap without relying on sleep timing."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
import http.client
import json
import sqlite3
import threading
import time

from fusetap.breaker import CircuitBreaker
from fusetap.ledger import NANO, get_fusetap_dir, summarize_session
from fusetap.models import FuseConfig, RequestEvent, UsageRecord
from fusetap.storage import SessionStore, _unpack
from test_proxy_contract import GENERATE, reply, serve, upstream


def check_database(store):
    with closing(sqlite3.connect(store.db_path)) as db:
        assert db.execute("PRAGMA journal_mode").fetchone() == ("wal",)
        assert db.execute("PRAGMA integrity_check").fetchall() == [("ok",)]


def test_interleaved_streams_and_wal_writers(upstream):
    count = 24
    ready = threading.Barrier(count + 1, timeout=10)
    release = threading.Event()
    sessions = ["left", "right"]
    stores = [SessionStore(get_fusetap_dir(), sid) for sid in sessions]
    config = FuseConfig(max_loop=0, max_rate_per_min=0, max_cost=5)
    breakers = [CircuitBreaker(sid, config) for sid in sessions]

    def respond(handler, request):
        ready.wait()
        if not release.wait(10):
            return True
        body = request["json"]
        index = int(body["input"])
        reads = 3000 if body["instructions"].endswith("warm") else 0
        payload = {"usage": dict(input_tokens=4000, cached_input_tokens=reads, output_tokens=index+1)}
        if body["stream"]:
            frame = {"type": "response.completed", "response": payload}
            return reply(handler, b"data: " + json.dumps(frame).encode() + b"\n\n")
        handler._send_json(200, payload)
        return True

    def send(i, phase):
        server = proxies[i % 2]
        body = dict(model="gpt-5", stream=bool((i // 2) % 2), input=str(i),
                    instructions="x" * i + phase, max_output_tokens=32)
        with closing(http.client.HTTPConnection(*server.server_address, timeout=12)) as conn:
            conn.request("POST", GENERATE, json.dumps(body), {"X-FuseTap-Agent": str(i)})
            with conn.getresponse() as response:
                assert response.status == 200, response.read()
                assert b'"usage"' in response.read()

    upstream.custom_handler = respond
    upstream._server.socket.listen(64)
    with ExitStack() as stack:
        proxies = [stack.enter_context(serve(upstream, br)) for br in breakers]
        pool = stack.enter_context(ThreadPoolExecutor(count + 4))
        for phase in ("warm", "cold"):
            release.clear()
            jobs = [pool.submit(send, i, phase) for i in range(count)]
            try:
                ready.wait()
                for store in stores:
                    assert len(store.read()["reserved"]) == count // 2
                # Independent SQLite connections contend with proxy settlement.
                jobs.extend(pool.submit(store.record, "cursor", phase + str(i))
                            for store in stores for i in range(4))
            finally:
                release.set()
            for job in jobs:
                job.result()

    for parity, store in enumerate(stores):
        state = store.read()
        assert len(state["settled"]) == count and not state["reserved"] and not state["unsettled"]
        assert state["sequence"] == 1 + 2 * count + 8
        report = summarize_session(store.session)
        assert report.request_count == count
        assert report.total_input_tokens == 5000 * count // 2
        assert report.total_cache_read_tokens == 3000 * count // 2
        indices = list(range(parity, count, 2))
        assert report.total_output_tokens == 2 * sum(i + 1 for i in indices)
        assert sorted(d["system_prompt"]["offset"] for d in report.prefix_diffs) == indices
        # gpt-5 per-token prices in nanodollars for input, cache and output.
        expected = 1250 * report.total_input_tokens + 125 * report.total_cache_read_tokens
        expected += 10000 * report.total_output_tokens
        assert state["confirmed"] == sum(state["settled"].values()) == expected
        assert round(report.total_cost_usd * NANO) == expected
        check_database(store)


def test_large_session_checked_export_and_reports(tmp_path, cli):
    n = 2048
    br = CircuitBreaker("large", FuseConfig(max_loop=0, max_cost=0, max_rate_per_min=0))
    # Batch setup only. Measure the real CLI, including cold start and all I/O.
    with br.transaction():
        for i in range(n):
            br.record_event(RequestEvent(request_id=str(i), model="gpt-5",
                                         usage=UsageRecord(input_tokens=8, output_tokens=1)))
    store = SessionStore(get_fusetap_dir(), br.session_id)
    check_database(store)

    def timed(*args):
        start = time.monotonic()
        result = cli(*args)
        elapsed = time.monotonic() - start
        assert result.returncode == 0, result.stderr
        assert elapsed < 5, (args, elapsed)
        return result.stdout

    dest = tmp_path / "export.jsonl"
    timed("export", "large", "--output", str(dest))
    wire = dest.read_bytes()
    assert wire == timed("export", "large").encode()
    rows = [_unpack(line) for line in wire.splitlines()]
    assert [row["sequence"] for row in rows] == list(range(1, n + 1))
    assert len({row["event_id"] for row in rows}) == n
    assert sum(row["amount"] for row in rows) == n * 20000
    for command in ("receipt", "status"):
        report = json.loads(timed(command, "large", "--json"))
        assert report["storage"]["event_count"] == report["request_count"] == n
        assert report["total_input_tokens"] == 8 * n and report["total_output_tokens"] == n
        assert round(report["total_cost_usd"] * NANO) == n * 20000
    assert store.read()["sequence"] == n
