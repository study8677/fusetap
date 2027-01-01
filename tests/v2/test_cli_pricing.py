import sys
import tomllib
from pathlib import Path

import pytest

from fusetap.breaker import CircuitBreaker
from fusetap.ledger import events_path, fuse_state_path
from fusetap.models import RequestEvent, UsageRecord, extract_usage_from_anthropic
from fusetap.pricing import PricingEngine

pytestmark = pytest.mark.v2_tdd


def test_o1_mini():
    cost = PricingEngine().calculate("o1-mini", UsageRecord(input_tokens=10**6, output_tokens=10**6))
    assert (cost.input_cost, cost.output_cost) == pytest.approx((1.10, 4.40))
    assert cost.pricing_model != "o1"


def test_write_ttls():
    def cost(short, long):
        usage = extract_usage_from_anthropic({
            "cache_creation_input_tokens": short + long,
            "cache_creation": {"ephemeral_5m_input_tokens": short, "ephemeral_1h_input_tokens": long},
        })
        return PricingEngine().calculate("claude-sonnet-4-5", usage).cache_write_cost

    assert cost(1000000, 0) == pytest.approx(3.75)
    assert cost(0, 1000000) == pytest.approx(6)
    assert cost(500000, 500000) == pytest.approx(4.875)


def test_demo_collision(cli):
    CircuitBreaker("real").record_event(RequestEvent(model="gpt-5", usage=UsageRecord(input_tokens=500)))
    files = [events_path("real"), fuse_state_path("real")]
    before = [p.read_bytes() for p in files]
    result = cli("demo", "--session", "real")
    assert [p.read_bytes() for p in files] == before, result.stderr


def test_missing_reset(cli):
    result = cli("reset", "absent")
    assert (result.returncode != 0, fuse_state_path("absent").exists()) == (True, False)


def test_dependency_extras():
    project = tomllib.loads((Path(__file__).parents[2] / "pyproject.toml").read_text())["project"]
    assert project["dependencies"] == []
    extras = project["optional-dependencies"]
    assert {dep.split(">")[0] for dep in extras["proxy"]} == {"httpx", "h11"}
    assert set(extras["proxy"]) <= set(extras["dev"])
    assert any(dep.startswith("pytest") for dep in extras["dev"])


def test_run_child(cli):
    child = "import sys; print('child output'); sys.exit(17)"
    result = cli("run", "--max-cost", "1", "--", sys.executable, "-c", child)
    assert result.returncode == 17, result.stderr
    assert result.stdout == "child output\n"
    assert "Confirmed" in result.stderr and "Unsettled" in result.stderr
    assert "未确认代理接管" in result.stderr or "unconfirmed" in result.stderr.lower()
