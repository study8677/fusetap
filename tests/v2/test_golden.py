import json

from fusetap.models import extract_usage_from_google
from fusetap.watcher import LogStreamParser


def test_protocol_samples(golden):
    parser = LogStreamParser(default_session_id="sample")
    events = [parser.parse_line(line) for line in (golden / "codex.jsonl").read_text().splitlines()]
    assert [e.usage.input_tokens for e in events] == [10000] * 3
    first, second = (golden / "claude.jsonl").read_text().splitlines()
    for line in first, second:
        row = json.loads(line)
        assert (row["message"]["id"], row["requestId"]) == ("m", "r")
        assert LogStreamParser(default_session_id="sample").parse_line(line).usage.input_tokens == 10000
    assert json.loads(second)["message"]["content"][0]["type"] == "tool_use"
    usage = extract_usage_from_google(json.loads((golden / "gemini.json").read_text()))
    assert (usage.input_tokens, usage.cache_read_tokens, usage.output_tokens) == (60, 40, 10)


def test_lazy_imports_and_hook_capture(cli, golden):
    probe = """
import sys
import fusetap.cli
assert not {'httpx', 'h11'}.intersection(sys.modules)
import fusetap.receipt, fusetap.watcher
assert fusetap.cli.main(['hook']) == 0
assert not {'httpx', 'h11'}.intersection(sys.modules)
"""
    result = cli("-c", probe, module=False, stdin=(golden / "hook.json").read_text())
    assert result.returncode == 0, result.stderr
    output = json.loads(result.stdout)
    expected = json.loads((golden / "allow.json").read_text())
    assert expected["decision"] == "allow" and expected["continue"] is True
    assert output["decision"] == expected["decision"] and output["continue"] is True
    assert output["fusetap"]["total_cost_usd"] == expected["fusetap"]["total_cost_usd"] == 0
