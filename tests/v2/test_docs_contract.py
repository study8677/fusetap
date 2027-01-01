"""Cross-check published command inventories and examples against argparse."""
import argparse
import re
import shlex
import tomllib
from pathlib import Path

import pytest

from fusetap import __version__
from fusetap.cli import build_parser

ROOT = Path(__file__).resolve().parents[2]
FLAG = re.compile(r"(?<![\w-])--?[a-zA-Z][\w-]*")
HELP = {"-h", "--help"}


def options(parser):
    return {name for action in parser._actions for name in action.option_strings}


@pytest.mark.parametrize("file", ["README.md", "docs/CLI_REFERENCE.md"])
def test_documented_commands(file):
    parser = build_parser()
    commands = next(a.choices for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    doc = (ROOT / file).read_text(encoding="utf-8")
    # The README has one table row per command. The reference has one section.
    if file == "README.md":
        entries = re.findall(r"^\| `fusetap ([\w-]+)` \| (.*)$", doc, re.M)
    else:
        entries = re.findall(r"^## `fusetap ([\w-]+)`\n(.*?)(?=^## |\Z)", doc, re.M | re.S)
    assert len(entries) == len(commands)
    assert set(dict(entries)) == set(commands)
    assert options(parser) <= set(FLAG.findall(doc))
    for name, section in entries:
        assert set(FLAG.findall(section)) - HELP == options(commands[name]) - HELP, name

    # Also catch stale options in prose, inline examples and full shell commands.
    allowed = options(parser).union(*(options(command) for command in commands.values()))
    # Exclude the Python installer and test runner's own command lines.
    prose = re.sub(r"^python -m pip .*|`\.venv/bin/pytest [^`]+`", "", doc, flags=re.M)
    assert set(FLAG.findall(prose)) <= allowed
    for invocation in re.findall(r"`fusetap ([^\n`]+)`", doc):
        name = invocation.split()[0]
        if name.startswith("-"):
            assert name in options(parser)
        else:
            assert name in commands
            assert set(FLAG.findall(invocation)) <= options(commands[name])
    for line in doc.splitlines():
        if line.startswith("fusetap ") or "| fusetap " in line:
            line = line.split("| ")[-1].split(" < ")[0]
            argv = shlex.split(line, comments=True)[1:]
            if argv[0] not in options(parser):
                assert argv[0] in commands
                assert set(FLAG.findall(line.split(" -- ")[0])) <= options(commands[argv[0]])
                parser.parse_args(argv)


def test_release_version(cli):
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert __version__ == project["version"] == "2.0.0"
    result = cli("--version")
    assert result.returncode == 0 and result.stdout.strip() == f"fusetap {__version__}"
