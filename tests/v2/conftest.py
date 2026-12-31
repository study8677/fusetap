import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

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


@pytest.fixture
def drop_projection():
    """Discard only the derived checkpoint, retaining the committed event stream."""
    from fusetap.ledger import fuse_state_path

    def drop(session, home=None):
        with closing(sqlite3.connect(fuse_state_path(session, home))) as db, db:
            assert db.execute("UPDATE session SET projection=NULL").rowcount == 1

    return drop
