import time

import pytest

from fusetap.ledger import events_path
from fusetap.models import RequestEvent, SessionSummary, UsageRecord
from fusetap.pricing import PricingEngine
from fusetap.proxy import PrefixMonitor
from fusetap.receipt import render_receipt


@pytest.mark.parametrize("case", ["messages", "tools", "user", "noise"])
def test_prefix_evidence(case, monkeypatch):
    monitor = PrefixMonitor()
    now = 1000
    monkeypatch.setattr(time, "time", lambda: now)
    body = {"messages": [{"role": "system", "content": "a"}, {"role": "user", "content": "b"}],
            "tools": [{"name": "read"}]}
    if case in ("messages", "tools"):
        body[case][-1]["cache_control"] = {"ttl": "1h"}
    event = RequestEvent(usage=UsageRecord(input_tokens=3000, cache_read_tokens=9000))
    assert not monitor.observe(event, body)
    now += 310
    if case == "user":
        body["messages"][1]["content"] = "c"
    if case == "noise":
        body["messages"][0]["content"] = "c"
    event.usage.cache_read_tokens = 8999 if case == "noise" else 0
    assert monitor.observe(event, body) == ("prefix_mutated" if case == "user" else "")


def test_ledger_hint():
    card = render_receipt(SessionSummary(session_id="sample"), width=44)
    assert str(events_path("sample")) in "".join(line[1:-1].strip() for line in card.splitlines())


def test_run_help(cli):
    help_text = cli("run", "--help").stdout
    assert "positive" in help_text.split("Session USD budget")[1].split("--max-")[0]


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf")])
def test_clone_multiplier(value):
    with pytest.raises(ValueError):
        PricingEngine().with_multiplier(value)
