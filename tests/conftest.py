"""Shared pytest fixtures ensuring 100% offline, isolated FuseTap test runs."""

from __future__ import annotations

from pathlib import Path

import pytest

from fusetap.pricing import get_default_engine


@pytest.fixture(autouse=True)
def isolated_fusetap_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Isolate ledger & pricing lookup away from ~/.fusetap for every test."""
    home = tmp_path / "fusetap_home"
    monkeypatch.setenv("FUSETAP_HOME", str(home))
    monkeypatch.delenv("FUSETAP_PRICING_FILE", raising=False)
    monkeypatch.delenv("FUSETAP_PRICING_JSON", raising=False)
    monkeypatch.delenv("FUSETAP_PRICE_MULTIPLIER", raising=False)
    get_default_engine(reload=True)
    yield home
    get_default_engine(reload=True)
