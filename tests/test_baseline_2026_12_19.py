"""Compare the source checkout with outputs captured from the published wheel."""

import csv
import json
from io import StringIO
from pathlib import Path

import pytest

from tests.baseline_2026_12_19 import CAPTURES, audit_csv

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests/fixtures/baseline-2026.12.19"


def _check(actual, expected, location):
    if isinstance(expected, dict):
        assert isinstance(actual, dict), location
        assert actual.keys() == expected.keys(), location
        for key, value in expected.items():
            _check(actual[key], value, f"{location}.{key}")
    elif isinstance(expected, list):
        assert isinstance(actual, list), location
        assert len(actual) == len(expected), location
        for index, (actual_item, expected_item) in enumerate(
            zip(actual, expected, strict=True)
        ):
            _check(actual_item, expected_item, f"{location}[{index}]")
    elif isinstance(expected, float):
        assert actual == pytest.approx(expected, rel=1e-12, abs=1e-12), location
    else:
        assert type(actual) is type(expected), location
        assert actual == expected, location


@pytest.mark.parametrize("name", CAPTURES)
def test_release_baseline(name, tmp_path):
    expected = json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))
    # Capture the entire tag, but allow additional cases in newer checkouts.
    options = {}
    if name == "desnz":
        assert len(expected) == 30
        options["cases"] = expected.keys()
    actual = CAPTURES[name](ROOT, tmp_path, **options)
    if name in {"cli-json", "portfolio"}:
        # The release predates this additive market provenance field.
        summaries = actual if name == "cli-json" else actual["cli"]
        for summary in summaries.values():
            summary.pop("market_price_bases", None)
    _check(actual, expected, name)


def _audit_rows(source):
    reader = csv.DictReader(StringIO(source))
    rows = list(reader)
    for row in rows:
        for field in ("base_cpi", "payment_cpi", "applied_multiplier"):
            if row[field]:
                row[field] = float(row[field])
    return {"headers": reader.fieldnames, "rows": rows}


def test_release_audit_baseline(tmp_path):
    expected = (FIXTURES / "audit.csv").read_text(encoding="utf-8")
    actual = audit_csv(ROOT, tmp_path)
    current = _audit_rows(actual)
    assert current["headers"].pop() == "market_price_bases"
    for row in current["rows"]:
        del row["market_price_bases"]
    _check(current, _audit_rows(expected), "audit")
