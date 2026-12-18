"""Verify the installed distribution's public version."""

import tomllib
from importlib.metadata import version
from pathlib import Path

from lconrg import __version__


def test_version():
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    project = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]
    assert project["name"] == "lconrg-uk"
    assert __version__ == version("lconrg-uk") == project["version"]
