import json
import multiprocessing as mp

import pytest

from fusetap.ledger import load_events
from fusetap.models import FuseConfig
from fusetap.watcher import handle_hook_payload, watch_paths

pytestmark = pytest.mark.v2_tdd


def hook(payload):
    return handle_hook_payload(dict(session_id="sample", **payload),
                               config=FuseConfig(max_loop=3, max_rate_per_min=0))


def ingest(path, barrier=None):
    if barrier:
        barrier.wait(30)
    hook(dict(hook_event_name="Stop", transcript_path=str(path)))


def tokens():
    return sum(e.usage.input_tokens for e in load_events("sample"))


def test_concurrent_hooks(tmp_path, golden):
    path = tmp_path / "log.jsonl"
    template = json.loads((golden / "claude.jsonl").read_text().splitlines()[0])
    with path.open("w") as log:
        for i in range(20):
            template["message"]["id"] = str(i)
            log.write(json.dumps(template) + "\n")
    ctx = mp.get_context("fork")
    barrier = ctx.Barrier(20)
    children = [ctx.Process(target=ingest, args=(path, barrier)) for _ in range(20)]
    for child in children:
        child.start()
    for child in children:
        child.join(30)
        assert child.exitcode == 0
    assert tokens() == 200000


@pytest.mark.parametrize("split", [40, -1])
def test_complete_line_only(tmp_path, golden, split):
    path = tmp_path / "log.jsonl"
    row = (golden / "claude.jsonl").read_bytes().splitlines()[0] + b"\n"
    path.write_bytes(row[:split])
    ingest(path)
    assert tokens() == 0
    with path.open("ab") as log:
        log.write(row[split:])
    ingest(path)
    ingest(path)
    assert tokens() == 10000


def test_codex_across_processes(cli, golden, tmp_path):
    path = tmp_path / "log.jsonl"
    for line in (golden / "codex.jsonl").read_text().splitlines():
        with path.open("a") as log:
            log.write(line + "\n")
        payload = dict(session_id="sample", hook_event_name="Stop", transcript_path=str(path))
        result = cli("hook", stdin=json.dumps(payload))
        assert result.returncode == 0, result.stderr
    assert tokens() == 30000


def test_claude_blocks(tmp_path, golden):
    path = tmp_path / "log.jsonl"
    first, second = (golden / "claude.jsonl").read_text().splitlines()
    extra = json.loads(first)
    extra["requestId"] = "different"
    other = json.loads(first)
    other["message"]["id"] = "different"
    path.write_text("\n".join([first, second, json.dumps(extra), json.dumps(other)]) + "\n")
    watch_paths(path, session_id="sample")
    assert sum(len(e.tool_calls) for e in load_events("sample")) == 1
    assert tokens() == 30000


def test_watch_ten_times(tmp_path, golden):
    path = tmp_path / "log.jsonl"
    path.write_text((golden / "claude.jsonl").read_text().splitlines()[0] + "\n")
    for _ in range(10):
        watch_paths(path, session_id="sample")
    assert tokens() == 10000


def test_paired_failure_loop():
    for i in range(4):
        tool = dict(tool_name="Bash", tool_input={"command": "pytest"}, tool_use_id=str(i))
        result = hook(dict(tool, hook_event_name="PreToolUse"))
        if not result["continue"]:
            assert i >= 2 and result["fusetap"]["reason"] == "loop_detected"
            return
        hook(dict(tool, hook_event_name="PostToolUseFailure", error="12 failed"))
    pytest.fail("four identical attempts allowed despite paired failures")


def test_converging_errors():
    for i, n in enumerate([12, 6, 1]):
        result = hook(dict(hook_event_name="PostToolUseFailure", tool_use_id=str(i),
                           tool_name="Bash", error=f"{n} failed"))
        assert result["continue"] and not result["fusetap"]["tripped"]


def test_periodic_loop():
    for i, command in enumerate(["pytest", "make"] * 2):
        result = hook(dict(hook_event_name="PreToolUse", tool_name="Bash",
                           tool_use_id=str(i), tool_input={"command": command}))
        if i < 3:
            assert result["continue"]
    assert not result["continue"] and result["fusetap"]["reason"] == "loop_detected"
