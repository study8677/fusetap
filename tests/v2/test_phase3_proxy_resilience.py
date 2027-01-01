"""Real HTTP clients, local mock providers and on-disk WAL sessions."""
import gzip
import http.client
import json
import os
import pty
import select
import signal
import socket
import sqlite3
import struct
import subprocess
import sys
import termios
import threading
import time
from contextlib import closing, suppress
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from fusetap.breaker import CircuitBreaker
from fusetap.control import active_owner, ownership, reset_session
from fusetap.ledger import events_path, get_fusetap_dir, load_events
from fusetap.models import FuseConfig, Provider
from fusetap.proxy import FuseTapProxyServer, ProxyConfig, _detect_provider
from fusetap.storage import SessionStore, _pack, _unpack
from test_proxy_contract import GENERATE, _http_json, breaker, post, reply, serve, upstream

CHAT = "/v1/chat/completions"
MESSAGES = "/v1/messages"
GEMINI = "/v1beta/models/gemini-2.5-flash:"
BODY = {"model": "gpt-5", "input": "hello", "max_output_tokens": 40}


def store(sid="live"):
    return SessionStore(get_fusetap_dir(), sid)


def assert_released(sid):
    directory = events_path(sid).parent
    for name in ("owner.lock", "runtime.json", "runtime.tmp"):
        assert not (directory / name).exists()
    assert store(sid).read()["reserved"] == {}


def assert_rebind(address):
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(address)
        listener.listen()


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("provider,path,model", [
    (Provider.OPENAI, CHAT, "gpt-5"),
    (Provider.OPENAI, GENERATE, "gpt-5"),
    (Provider.ANTHROPIC, MESSAGES, "claude-sonnet-4-5"),
    (Provider.GOOGLE, GEMINI, "gemini-2.5-flash"),
])
def test_provider_roundtrip(upstream, breaker, stream, provider, path, model):
    body = {"model": model, "stream": stream}
    payload = {"usage": {"input_tokens": 123, "output_tokens": 9}}
    if path == GEMINI:
        path += "streamGenerateContent?alt=sse" if stream else "generateContent"
        body = {"contents": [{"parts": [{"text": "hello"}]}]}
        payload = {"usageMetadata": {"promptTokenCount": 123, "candidatesTokenCount": 9}}
    elif path == GENERATE:
        body.update(input="hello")
        if stream:
            payload = {"type": "response.completed", "response": payload}
    else:
        body.update(messages=[{"role": "user", "content": "hello"}], max_tokens=40)
        if path == CHAT:
            payload = {"usage": {"prompt_tokens": 123, "completion_tokens": 9}}
        elif stream:
            payload["type"] = "message_delta"
    wire = json.dumps(payload).encode()
    if stream:
        wire = b"data: " + wire + b"\n\n"
        if path == CHAT:
            wire += b"data: [DONE]\n\n"

    def respond(handler, req):
        if stream:
            return reply(handler, wire)
        handler._send_json(200, payload)
        return True

    upstream.custom_handler = respond
    cfg = ProxyConfig(port=0, openai_upstream=upstream.url, anthropic_upstream=upstream.url,
                      google_upstream=upstream.url)
    with FuseTapProxyServer(cfg, breaker) as proxy:
        assert post(proxy, path, body) == wire
    request, = upstream.requests
    assert request["path"] == path
    if path == CHAT and stream:
        assert request["json"]["stream_options"] == {"include_usage": True}
    event, = load_events("live")
    assert (event.provider, event.model, event.streaming) == (provider, model, stream)
    assert (event.usage.input_tokens, event.usage.output_tokens) == (123, 9)
    assert event.metering_status == "COMPLETE" and event.cost.total_cost > 0
    assert not store().read()["unsettled"]
    assert_released("live")


@pytest.mark.parametrize("action", ["disconnect", "shutdown", "disconnect_json"])
def test_idle_upstream_cancelled(upstream, breaker, action):
    stream = action != "disconnect_json"
    first = b'data: {"type":"message_start","message":{"usage":{"input_tokens":3000}}}\n\n'
    waiting, closed = threading.Event(), threading.Event()
    errors = []

    def hold(handler, req):
        handler.close_connection = True
        handler.connection.settimeout(5)
        if stream:
            handler.send_response(200)
            handler.send_header("Content-Type", "text/event-stream")
            handler.end_headers()
            handler.wfile.write(first)
            handler.wfile.flush()
        waiting.set()
        try:
            if not handler.connection.recv(1):
                closed.set()
        except ConnectionResetError:
            closed.set()
        return True

    upstream.custom_handler = hold
    with serve(upstream, breaker) as proxy:
        proxy.loop.call_soon_threadsafe(proxy.loop.set_exception_handler,
                                       lambda loop, context: errors.append(context))
        with socket.create_connection(proxy.server_address, timeout=4) as sock:
            body = json.dumps(dict(model="claude-sonnet-4-5", stream=stream, max_tokens=10)).encode()
            sock.sendall(b"POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nContent-Length: %d\r\n\r\n"
                         % len(body) + body)
            assert waiting.wait(3)
            if stream:
                response = http.client.HTTPResponse(sock)
                response.begin()
                assert response.read(len(first)) == first
                response.close()
            if action == "shutdown":
                proxy.shutdown()
            else:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        assert closed.wait(3), "idle upstream socket remained open"
        if action != "shutdown":
            upstream.custom_handler = None
            assert _http_json(proxy.url, "POST", GENERATE, BODY)[0] == 200
    assert not errors and not proxy.tasks and proxy.client.is_closed and proxy.loop.is_closed()
    assert_rebind(proxy.server_address)
    assert_released("live")
    event = load_events("live")[0]
    assert event.metering_status == ("PARTIAL" if stream else "MISSING")
    assert event.usage.input_tokens == (3000 if stream else 0)
    assert event.request_id in store().read()["unsettled"]


@pytest.mark.parametrize("mode,code", [("timeout", 504), ("body_timeout", 504),
                                      ("reset", 502), ("refused", 502),
                                      ("reject", 429), ("failure", 500)])
def test_upstream_failures(upstream, breaker, mode, code):
    payload = {"error": {"message": "upstream busy"}}

    def respond(handler, req):
        handler.close_connection = True
        if mode.endswith("timeout"):
            if mode == "body_timeout":
                handler.send_response(200)
                handler.send_header("Content-Length", "100")
                handler.end_headers()
            handler.connection.settimeout(3)
            handler.connection.recv(1)
        elif mode == "reset":
            handler.connection.shutdown(socket.SHUT_RDWR)
        else:
            data = json.dumps(payload).encode()
            handler.send_response(code)
            handler.send_header("Retry-After", "7")
            handler.send_header("Content-Length", str(len(data)))
            handler.end_headers()
            handler.wfile.write(data)
        return True

    upstream.custom_handler = respond
    with socket.socket() as unused:
        unused.bind(("127.0.0.1", 0))
        server = serve(upstream, breaker)
        if mode == "refused":
            server.config.upstream = "http://127.0.0.1:%d" % unused.getsockname()[1]
        if mode.endswith("timeout"):
            server.config.timeout = .15
        with server as proxy:
            status, headers, result = _http_json(proxy.url, "POST", GENERATE, BODY)
    assert status == code
    if code in (429, 500):
        assert headers["retry-after"] == "7" and result == payload
    else:
        assert result["error"]["type"] == "fusetap_upstream_error"
    assert_released("live")
    event, = load_events("live")
    assert event.status_code == code and breaker.total_cost == 0
    assert bool(store().read()["unsettled"]) == (mode not in ("refused", "reject"))


@pytest.mark.parametrize("tail", [b'data: {"text":"\xe4\xb8', b'data: {"usage":',
                                  b'data: {"choices":[{"index":"bad"}]}\n\n', b""])
def test_malformed_or_unfinished_chat_preserves_usage(upstream, breaker, tail):
    wire = b'data: {"usage":{"prompt_tokens":25,"completion_tokens":2}}\n\n' + tail
    upstream.custom_handler = lambda handler, req: reply(handler, wire)
    with serve(upstream, breaker) as proxy:
        assert post(proxy, CHAT, {"model": "gpt-5", "stream": True}) == wire
    event, = load_events("live")
    assert event.metering_status == "PARTIAL" and event.usage.input_tokens == 25
    assert event.request_id in store().read()["unsettled"]
    assert_released("live")


def test_unrepresentable_usage_releases_reservation(upstream, breaker):
    def respond(handler, req):
        handler._send_json(200, {"usage": {"output_tokens": 10**80}})
        return True

    upstream.custom_handler = respond
    with serve(upstream, breaker) as proxy:
        assert _http_json(proxy.url, "POST", GENERATE, BODY)[0] == 200
    assert_released("live")
    event, = load_events("live")
    assert event.termination == "unreadable_usage" and event.metering_status == "MISSING"
    assert store().read()["unsettled"] and breaker.total_cost == 0


def test_request_errors_before_admission(upstream, breaker):
    start = b"POST /v1/responses HTTP/1.1\r\nHost: localhost\r\n"
    compressed = gzip.compress(b'{"input":"' + b"x" * 256 + b'"}')
    with FuseTapProxyServer(ProxyConfig(port=0, upstream=upstream.url, max_request_bytes=64), breaker) as proxy:
        for code, wire in [
            (413, start + b"Content-Length: 9999999999\r\nExpect: 100-continue\r\n\r\n"),
            (413, start + b"Transfer-Encoding: chunked\r\n\r\n40\r\n" + b"x"*64 + b"\r\n1\r\ny\r\n0\r\n\r\n"),
            (413, start + b"Content-Encoding: gzip\r\nContent-Length: %d\r\n\r\n" % len(compressed) + compressed),
            (400, start + b"Content-Length: -2\r\n\r\n"),
            (400, start + b"Content-Length: foo\r\n\r\n"),
            (400, start + b"Content-Length: 2\r\nTransfer-Encoding: chunked\r\n\r\n"),
            (400, start + b"Content-Length: 1\r\n\r\n{"),
            (400, start + b"Content-Length: 2\r\n\r\n[]"),
            (400, start + b'Content-Length: 9\r\n\r\n{"x":NaN}'),
            (400, b"Host: localhost\r\n\r\n"),
            (400, b"BAD LINE\r\n\r\n"),
            (400, b""),
        ]:
            with socket.create_connection(proxy.server_address, timeout=3) as sock:
                sock.sendall(wire)
                if not wire:
                    sock.shutdown(socket.SHUT_WR)
                with http.client.HTTPResponse(sock) as response:
                    response.begin()
                    assert response.status == code, wire
                    assert response.getheader("Content-Type") == "application/json"
                    assert json.loads(response.read())["error"]["type"]
        assert not proxy.protected and not upstream.hit_count
        assert _http_json(proxy.url, "POST", GENERATE, {"model": "gpt-5"})[0] == 200


def test_live_cycle_and_prefix_reports(upstream, cli):
    def respond(handler, req):
        reads = 8000 if upstream.hit_count == 1 else 0
        handler._send_json(200, {"usage": {"input_tokens": 10000, "cached_input_tokens": reads}})
        return True

    upstream.custom_handler = respond
    with serve(upstream, CircuitBreaker("cycle", FuseConfig(max_loop=3))) as proxy:
        codes = []
        for step in "ABAB":
            body = dict(BODY, instructions=step, input=step)
            code, headers, result = _http_json(proxy.url, "POST", GENERATE, body)
            codes.append(code)
        assert codes == [200, 200, 200, 429] and upstream.hit_count == 3
        assert headers["x-should-retry"] == "false" and "A-B-A-B" in result["error"]["message"]
    for command in ("receipt", "status"):
        report = cli(command, "cycle", "--json")
        assert report.returncode == 0, report.stderr
        data = json.loads(report.stdout)
        assert data["fuse_state"]["reason"] == "loop_detected"
        assert data["prefix_diffs"][0]["tag"] == "[CAUSE: system_prompt_mutated]"
        assert data["wasted_tokens"] == 8000 and data["storage"]["health"] == "ok"
    events = load_events("cycle")
    assert events[-1].blocked and events[1].prefix_diff["system_prompt"]["offset"] == 0
    assert store("cycle").read()["trips"] == 1


@pytest.mark.parametrize("command", ["proxy", "run"])
def test_port_conflict(cli, command):
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        port = str(busy.getsockname()[1])
        child = ["--", sys.executable, "-V"] if command == "run" else []
        result = cli(command, "--port", port, *child)
    assert result.returncode and "127.0.0.1:" + port in result.stderr
    assert "--port" in result.stderr and "Traceback" not in result.stderr


@pytest.mark.parametrize("code", [0, 23])
def test_run_private_proxy(cli, upstream, monkeypatch, code):
    monkeypatch.delenv("GOOGLE_GEMINI_BASE_URL", raising=False)
    monkeypatch.setenv("GEMINI_API_BASE_URL", upstream.url)
    def respond(handler, req):
        handler._send_json(200, {"usageMetadata": {"promptTokenCount": 75}})
        return True
    upstream.custom_handler = respond
    child = """
import os, sys, urllib.request
env = os.environ
url = env['GEMINI_API_BASE_URL']
assert url == env['GOOGLE_GEMINI_BASE_URL'] == env['ANTHROPIC_BASE_URL']
assert env['OPENAI_BASE_URL'] == url + '/v1'
assert '127.0.0.1' in env['NO_PROXY'].split(',')
with urllib.request.urlopen(url + sys.argv[1], b'{"contents":[]}', timeout=3) as response:
    assert response.status == 200
print(url)
sys.exit(int(sys.argv[2]))
"""
    path = GEMINI + "generateContent"
    result = cli("run", "--", sys.executable, "-c", child, path, str(code))
    assert result.returncode == code, result.stderr
    url = urlsplit(result.stdout.strip())
    assert url.hostname == "127.0.0.1" and url.port
    assert upstream.requests[0]["path"] == path
    sid = result.stderr.split("session=")[1].split()[0]
    assert load_events(sid)[0].usage.input_tokens == 75
    assert_released(sid)
    assert_rebind((url.hostname, url.port))


@pytest.mark.parametrize("command,sig", [("proxy", signal.SIGTERM), ("proxy", signal.SIGINT),
                                         ("run", signal.SIGINT)])
def test_cli_shutdown(command, sig):
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).parents[2] / "src"))
    args = [sys.executable, "-m", "fusetap", command, "--port", "0"]
    if command == "run":
        args += ["--", sys.executable, "-c",
                 "import signal, time, os; signal.signal(signal.SIGINT, signal.SIG_DFL); "
                 "print(os.getpid(), flush=True); time.sleep(10)"]
    with subprocess.Popen(args, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          stdin=subprocess.DEVNULL, text=True) as proc:
        try:
            assert select.select([proc.stderr], [], [], 5)[0]
            line = proc.stderr.readline()
            sid = line.split("session=")[1].strip()
            port = json.loads((store(sid).path / "runtime.json").read_text())["port"]
            if command == "run":
                assert select.select([proc.stdout], [], [], 5)[0]
                pid = int(proc.stdout.readline())
            proc.send_signal(sig)
            _, err = proc.communicate(timeout=5)
        finally:
            if proc.poll() is None:
                proc.kill()
    assert "Traceback" not in err
    if command == "run":
        assert proc.returncode == -sig
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
    else:
        assert proc.returncode == 0
    assert_released(sid)
    assert_rebind(("127.0.0.1", port))


def test_owner_publication_failure_cleans_temporary_files(monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("disk full")
    monkeypatch.setattr("fusetap.control.json.dump", fail)
    with pytest.raises(OSError, match="disk full"), active_owner(CircuitBreaker("live"), 1234):
        pytest.fail("published incomplete control state")
    assert_released("live")


def test_reset_during_startup_and_control_file_protection():
    session = store()
    session.record("fuse_tripped", "trip")
    with ownership(session.path) as acquired:
        assert acquired
        with pytest.raises(RuntimeError, match="Retry reset"):
            reset_session("live", None)
        for name in ("owner.lock", "runtime.tmp", "runtime.json"):
            with pytest.raises(ValueError, match="overwrite"):
                session.export_jsonl(session.path / name)
    assert session.read()["tripped"]
    assert_released("live")


@pytest.mark.skipif(not Path("/proc/self/fd").exists(), reason="Linux descriptor inspection")
def test_repeated_proxy_lifecycle_closes_descriptors(upstream, breaker):
    def handles():
        paths = set()
        for fd in Path("/proc/self/fd").iterdir():
            try:
                target = os.readlink(fd)
            except FileNotFoundError:
                continue
            if target.startswith(("socket:", str(get_fusetap_dir()))):
                paths.add(target)
        return paths

    before = handles()
    server = serve(upstream, breaker)
    server.config.host = "localhost"
    for _ in range(3):
        with server as proxy:
            assert _http_json(proxy.url, "POST", GENERATE, BODY)[0] == 200
            assert not reset_session("live", None).tripped
        assert proxy.client.is_closed and not proxy.tasks
        assert_released("live")
    assert handles() <= before


@pytest.mark.parametrize("value", ["0", "-1"])
def test_invalid_request_limit(cli, value):
    result = cli("proxy", "--max-request-bytes", value)
    assert result.returncode == 1 and "--max-request-bytes" in result.stderr
    assert not get_fusetap_dir().exists()


def test_proxy_extra_missing(cli):
    probe = """
import sys
from fusetap.cli import main
from fusetap.proxy import ProxyConfig
assert 'httpx' not in sys.modules and 'h11' not in sys.modules
sys.modules['httpx'] = None
sys.exit(main(['proxy', '--port', '0']))
"""
    result = cli("-c", probe, module=False)
    assert result.returncode == 1 and "fusetap[proxy]" in result.stderr
    assert "Traceback" not in result.stderr


def test_watch_bad_timestamps_and_partial_tail(cli, tmp_path):
    path = tmp_path / "events.jsonl"
    rows = [json.dumps(dict(timestamp=t, model="gpt-5", usage={"input_tokens": 20}))
            for t in ("Infinity", 10**400, "bad")]
    path.write_text("bad json\n" + "\n".join(rows))
    for expected in (2, 3, 3):
        result = cli("watch", str(path), "--session", "times")
        assert result.returncode == 0, result.stderr
        report = cli("status", "times", "--json")
        assert report.returncode == 0, report.stderr
        assert json.loads(report.stdout)["total_input_tokens"] == 20 * expected
        with path.open("a") as log:
            log.write("\n")


@pytest.mark.parametrize("offered,expected", [
    (None, "identity"),
    ("br", "identity"),
    ("zstd, *, custom", "identity"),
    ("gzip, deflate, br, zstd", "gzip, deflate"),
    ("br, GZip;q=0.5, identity;q=0.1", "GZip;q=0.5, identity;q=0.1"),
])
def test_accept_encoding_and_metering(upstream, breaker, offered, expected):
    data = b'{"usage":{"input_tokens":123,"output_tokens":9}}'
    compressed = gzip.compress(data)

    def respond(handler, req):
        gzip_ok = "gzip" in req["headers"]["accept-encoding"].lower()
        wire = compressed if gzip_ok else data
        handler.send_response(200)
        if gzip_ok:
            handler.send_header("Content-Encoding", "gzip")
        handler.send_header("Content-Length", str(len(wire)))
        handler.end_headers()
        handler.wfile.write(wire)
        return True

    upstream.custom_handler = respond
    with serve(upstream, breaker) as proxy, closing(http.client.HTTPConnection(
            *proxy.server_address, timeout=5)) as conn:
        body = json.dumps(BODY).encode()
        # http.client normally adds identity on its own.
        conn.putrequest("POST", GENERATE, skip_accept_encoding=True)
        if offered is not None:
            conn.putheader("Accept-Encoding", offered)
        conn.putheader("Content-Length", str(len(body)))
        conn.endheaders(body)
        with conn.getresponse() as response:
            assert response.status == 200
            assert response.read() == (compressed if "gzip" in expected.lower() else data)
    assert upstream.requests[0]["headers"]["accept-encoding"] == expected
    event, = load_events("live")
    assert event.metering_status == "COMPLETE" and event.cost.total_cost > 0
    assert not store().read()["unsettled"]


def test_half_close_still_receives_response(upstream, breaker):
    with serve(upstream, breaker) as proxy, socket.create_connection(proxy.server_address, timeout=5) as sock:
        body = json.dumps(BODY).encode()
        sock.sendall(b"POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n"
                     b"Content-Length: %d\r\n\r\n" % len(body) + body)
        sock.shutdown(socket.SHUT_WR)
        with http.client.HTTPResponse(sock) as response:
            response.begin()
            assert response.status == 200 and json.loads(response.read())["usage"]
    assert load_events("live")[0].metering_status == "COMPLETE"
    assert_released("live")


@pytest.mark.parametrize("path,provider,model", [
    (CHAT, Provider.OPENAI, "gpt-5"),
    (GENERATE, Provider.OPENAI, "gpt-5"),
    (MESSAGES, Provider.ANTHROPIC, "claude-sonnet-4-5"),
])
def test_explicit_route_beats_google_header(upstream, breaker, path, provider, model):
    headers = {"X-Goog-Api-Key": "mock"}
    assert _detect_provider("/custom", headers) == Provider.GOOGLE
    cfg = ProxyConfig(port=0, openai_upstream=upstream.url, anthropic_upstream=upstream.url,
                      google_upstream="http://127.0.0.1:1")
    # No model in the response to repair an incorrectly extracted request model.
    def respond(handler, req):
        handler._send_json(200, {"usage": {"input_tokens": 25, "output_tokens": 5}})
        return True

    upstream.custom_handler = respond
    with FuseTapProxyServer(cfg, breaker) as proxy:
        assert _http_json(proxy.url, "POST", path, dict(BODY, model=model), headers)[0] == 200
    event, = load_events("live")
    assert (event.provider, event.model, event.metering_status) == (provider, model, "COMPLETE")


def test_gemini_nullable_generation_config(upstream, breaker):
    def respond(handler, req):
        handler._send_json(200, {"usageMetadata": {"promptTokenCount": 15}})
        return True

    upstream.custom_handler = respond
    with serve(upstream, breaker) as proxy:
        for config, expected in [(None, 200), ([], 400), (False, 400), ({"maxOutputTokens": -1}, 400)]:
            body = {"contents": [], "generationConfig": config}
            assert _http_json(proxy.url, "POST", GEMINI + "generateContent", body)[0] == expected
    event, = load_events("live")
    assert event.model == "gemini-2.5-flash" and event.usage.input_tokens == 15


@pytest.fixture
def short_busy_timeout(monkeypatch):
    def open_store(home, session_id):
        return SessionStore(home, session_id, timeout=.04)
    monkeypatch.setattr("fusetap.breaker.SessionStore", open_store)


def test_busy_admission_and_control_with_readable_status(upstream, breaker, short_busy_timeout):
    session = store()
    with serve(upstream, breaker) as proxy:
        auth = {"Authorization": "Bearer " + proxy.token}
        session.record("usage_observed", "paid", 1000000)
        with session._locked() as (db, data):
            session._commit(db, data, "usage_observed", "uncommitted", 4000000)
            code, _, status = _http_json(proxy.url, "GET", "/_fusetap/status", headers=auth)
            assert code == 200 and status["state"]["total_cost_usd"] == .001
            for path in (GENERATE, "/_fusetap/reset"):
                code, _, error = _http_json(proxy.url, "POST", path, BODY, auth)
                assert code == 503 and error["error"]["type"] == "ledger_unavailable"
        assert proxy.output.getvalue().count("session database busy") == 2
        assert not upstream.hit_count
        assert reset_session("live", None).total_cost_usd == .005
    assert_released("live")


def test_busy_settlement_finishes_response_then_retries(upstream, breaker, short_busy_timeout):
    session = store()
    with serve(upstream, breaker) as proxy, closing(sqlite3.connect(
            session.db_path, check_same_thread=False)) as writer:
        def hold_after_admission(handler, req):
            writer.execute("BEGIN IMMEDIATE")
            handler._send_json(200, {"usage": {"input_tokens": 20}})
            return True

        upstream.custom_handler = hold_after_admission
        code, _, payload = _http_json(proxy.url, "POST", GENERATE, BODY)
        assert code == 200 and payload["usage"]["input_tokens"] == 20
        assert "Settlement database error" in proxy.output.getvalue()
        assert "session database busy" in proxy.output.getvalue()
        assert session.read()["reserved"]
        writer.rollback()
        deadline = time.monotonic() + 3
        while session.read()["reserved"] and time.monotonic() < deadline:
            time.sleep(.02)
        assert not session.read()["reserved"]
    event, = load_events("live")
    assert event.metering_status == "COMPLETE" and event.cost.total_cost > 0
    assert_released("live")


@pytest.mark.parametrize("bind,control", [
    ("::1", "::1"), ("::", "::1"), ("0.0.0.0", "127.0.0.1"), ("127.0.0.2", "127.0.0.2")
])
def test_active_reset_on_bind_host(breaker, bind, control):
    if ":" in bind:
        try:
            with socket.socket(socket.AF_INET6) as sock:
                sock.bind(("::1", 0))
        except OSError:
            pytest.skip("IPv6 loopback is unavailable")
    with FuseTapProxyServer(ProxyConfig(host=bind, port=0), breaker):
        runtime = json.loads((store().path / "runtime.json").read_text())
        assert runtime["host"] == control
        assert reset_session("live", None).reset_count == 1
    assert_released("live")


def test_separate_control_listener_rejects_forwarding(upstream, breaker, monkeypatch):
    # Exercise the specific-interface branch without binding an external NIC.
    monkeypatch.setattr("fusetap.proxy.is_loopback", lambda host: host == "127.0.0.1")
    cfg = ProxyConfig(host="127.0.0.2", port=0, upstream=upstream.url)
    with FuseTapProxyServer(cfg, breaker) as proxy:
        runtime = json.loads((store().path / "runtime.json").read_text())
        assert runtime["host"] == "127.0.0.1"
        assert reset_session("live", None).reset_count == 1
        control = f"http://127.0.0.1:{runtime['port']}"
        assert _http_json(control, "POST", GENERATE, BODY)[0] == 404
        assert _http_json(proxy.url, "POST", GENERATE, BODY)[0] == 200
        assert upstream.hit_count == 1
    assert_released("live")


@pytest.mark.parametrize("peer,code", [(None, 403), (("192.0.2.1", 123), 403),
                                       (("::ffff:127.0.0.2", 123), 200)])
def test_control_peer_validation(breaker, peer, code, monkeypatch):
    from unittest.mock import Mock
    proxy = FuseTapProxyServer(ProxyConfig(), breaker)
    proxy.token = "mock"
    writer = Mock()
    writer.get_extra_info.return_value = peer
    monkeypatch.setattr(proxy, "_json", Mock())
    proxy._control("POST", "/_fusetap/reset", {"authorization": "Bearer mock"}, b"", writer, None)
    assert proxy._json.call_args.args[2] == code


def test_reset_snapshot_in_single_transaction(breaker, monkeypatch):
    writes = []
    session = store()
    session.fault = lambda point: writes.append(point) if point == "after_begin" else None
    monkeypatch.setattr("fusetap.breaker.SessionStore", lambda *args: session)
    with FuseTapProxyServer(ProxyConfig(port=0), breaker):
        writes.clear()
        assert reset_session("live", None).reset_count == 1
        assert writes == ["after_begin"]


def test_reset_corrupt_and_stale_runtime():
    session = store()
    session.record("fuse_tripped", "trip")
    path = session.path / "runtime.json"
    with ownership(session.path) as acquired:
        assert acquired
        for bad in ("{", "[]", "{}", '{"port":null}', '{"port":1,"host":"192.0.2.1"}'):
            path.write_text(bad)
            with pytest.raises(RuntimeError, match="control request failed"):
                reset_session("live", None)
    path.with_suffix(".tmp").write_text("partial")
    assert reset_session("live", None).reset_count == 1
    assert_released("live")


def _start_cli(*args, setup="", stdin=subprocess.DEVNULL):
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).parents[2] / "src"))
    launcher = setup + "\nfrom fusetap.cli import main\nraise SystemExit(main())"
    return subprocess.Popen([sys.executable, "-c", launcher, *args], env=env,
                            stdin=stdin, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, start_new_session=True)


def _read_ready(stream):
    assert select.select([stream], [], [], 5)[0], "process did not signal readiness"
    line = stream.readline()
    assert line, "process exited before signalling readiness"
    return line.strip()


def test_interactive_run_ctrl_c_only_once():
    child = """
import os, signal, time
assert os.isatty(0) and os.tcgetpgrp(0) == os.getpgrp()
interrupts = []
signal.signal(signal.SIGINT, lambda *args: interrupts.append(1))
print('ready', flush=True)
deadline = time.monotonic() + 5
while not interrupts and time.monotonic() < deadline:
    time.sleep(.01)
time.sleep(2.2)  # Stay interactive beyond the wrapper's shutdown grace period.
print(len(interrupts))
"""
    master, slave = pty.openpty()
    try:
        # No reader drains the echoed Ctrl+C. On macOS that can block
        # terminal teardown while the parent waits for the child to exit.
        attrs = termios.tcgetattr(slave)
        attrs[3] &= ~termios.ECHO
        termios.tcsetattr(slave, termios.TCSANOW, attrs)
        setup = "import fcntl, termios; fcntl.ioctl(0, termios.TIOCSCTTY, 0)"
        with _start_cli("run", "--", sys.executable, "-c", child, setup=setup, stdin=slave) as proc:
            try:
                assert _read_ready(proc.stdout) == "ready"
                os.write(master, b"\x03")
                out, err = proc.communicate(timeout=6)
                assert proc.returncode == 0 and out.strip() == "1", (out, err)
            finally:
                if proc.poll() is None:
                    with suppress(ProcessLookupError):
                        os.killpg(proc.pid, signal.SIGKILL)
    finally:
        os.close(slave)
        os.close(master)


def test_unattended_run_kills_stubborn_helper():
    child = """
import os, signal, sys, time
signal.signal(signal.SIGTERM, lambda *args: sys.exit(0))
if os.fork() == 0:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    print(os.getpgrp(), flush=True)
time.sleep(15)
"""
    with _start_cli("run", "--", sys.executable, "-c", child) as proc:
        group = None
        try:
            group = int(_read_ready(proc.stdout))
            proc.terminate()
            # The helper inherits both pipes. EOF requires it to exit too.
            _, err = proc.communicate(timeout=5)
            assert proc.returncode == 0 and "Traceback" not in err
            assert_released(err.split("session=")[1].split()[0])
        finally:
            if group is not None and proc.returncode is None:
                with suppress(ProcessLookupError):
                    os.killpg(group, signal.SIGKILL)
            if proc.poll() is None:
                proc.kill()


def test_proxy_preserves_nohup():
    setup = "import signal; signal.signal(signal.SIGHUP, signal.SIG_IGN)"
    with _start_cli("proxy", "--port", "0", "--session", "live", setup=setup) as proc:
        try:
            assert "session=live" in _read_ready(proc.stderr)
            proc.send_signal(signal.SIGHUP)
            with pytest.raises(subprocess.TimeoutExpired):
                proc.wait(timeout=.5)
            assert reset_session("live", None).reset_count == 1
            proc.terminate()
            assert proc.wait(timeout=5) == 0
        finally:
            if proc.poll() is None:
                proc.kill()
    assert_released("live")


def test_watch_large_finite_epochs(cli, tmp_path):
    seconds = 1700000000
    path = tmp_path / "epochs.jsonl"
    timestamps = (seconds * 10**6, str(seconds * 10**9), 1e100)
    path.write_text("".join(json.dumps(dict(timestamp=t, model="gpt-5", usage={"input_tokens": 2}))
                            + "\n" for t in timestamps))
    result = cli("watch", str(path), "--session", "epochs")
    assert result.returncode == 0, result.stderr
    first, second, fallback = load_events("epochs")
    assert first.timestamp == second.timestamp == seconds
    assert 0 < fallback.timestamp <= time.time()


def test_status_line_rejects_unrepresentable_datetime(breaker):
    from fusetap.models import RequestEvent
    from fusetap.watcher import _format_status_line
    event = RequestEvent(model="gpt-5", timestamp=1e100)
    assert "gpt-5" in _format_status_line(event, breaker.check_before_request(), breaker)


@pytest.mark.parametrize("from_start", [False, True])
def test_follow_quoted_tilde_directory(tmp_path, monkeypatch, from_start):
    from fusetap.cli import main
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "logs").mkdir()
    calls = []
    monkeypatch.setattr("fusetap.watcher.watch_paths", lambda *a, **kw: calls.append(kw))
    args = ["watch", "~/logs", "--follow"]
    if from_start:
        args.append("--from-start")
    assert main(args) == 0
    assert calls[0]["from_end"] is not from_start


@pytest.mark.parametrize("name", ["state.json", "events.jsonl"])
def test_export_protects_existing_sibling_legacy_files(name):
    dest = store("other").path / name
    dest.write_bytes(b"legacy data")
    with pytest.raises(ValueError, match="overwrite"):
        store().export_jsonl(dest, overwrite=True)
    assert dest.read_bytes() == b"legacy data"


def test_export_missing_schema_version(tmp_path):
    session = store()
    session.record("usage_observed", "paid", 123)
    with closing(sqlite3.connect(session.db_path)) as db, db:
        event = _unpack(db.execute("SELECT payload FROM events").fetchone()[0])
        del event["schema_version"]
        db.execute("UPDATE events SET payload=?", (_pack(event),))
    dest = tmp_path / "export.jsonl"
    with pytest.raises(ValueError, match="event index mismatch"):
        session.export_jsonl(dest)
    assert not dest.exists()
