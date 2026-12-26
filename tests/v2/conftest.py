import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.fixture
def golden():
    return Path(__file__).parents[1] / "golden"


@pytest.fixture
def cli():
    def invoke(*args, stdin="", module=True):
        env = dict(os.environ, PYTHONPATH=str(Path(__file__).parents[2] / "src"))
        return subprocess.run(
            [sys.executable, *(["-m", "fusetap"] if module else []), *args],
            env=env, input=stdin, capture_output=True, text=True, timeout=15,
        )
    return invoke
