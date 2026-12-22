"""Exercise the published example against the public debt and settlement APIs."""

from pathlib import Path
from runpy import run_path


def test_cross_border_example():
    path = Path(__file__).resolve().parents[1] / "docs/examples/debt/cross_border.py"
    run_path(str(path), run_name="__main__")
