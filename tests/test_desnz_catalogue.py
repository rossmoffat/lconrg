"""Check the reference extracts independently of the runnable sample cases."""

import csv
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "samples" / "desnz"


def _load(edition, table):
    return json.loads(
        (ROOT / str(edition) / f"{table}.json").read_text(encoding="utf-8")
    )


@pytest.mark.parametrize(
    ("edition", "table", "count", "price_year"),
    [
        (2020, "technical-assumptions", 168, 2018),
        (2020, "published-estimates", 492, 2018),
        (2023, "technical-assumptions", 168, 2021),
        (2023, "published-estimates", 212, 2021),
        (2025, "technical-assumptions", 151, 2024),
        (2025, "published-estimates", 151, 2024),
    ],
)
def test_reference_csv_matches_json_and_retains_source(
    edition, table, count, price_year
):
    dataset = _load(edition, table)
    assert dataset["price_basis"] == "real"
    assert dataset["price_base_year"] == price_year
    assert len(dataset["rows"]) == count
    assert all(
        source["url"].startswith("https://assets.publishing.service.gov.uk/")
        and len(source["sha256"]) == 64
        for source in dataset["sources"]
    )
    columns = dataset["columns"]
    assert len(set(columns)) == len(columns)
    assert all(len(row) == len(columns) for row in dataset["rows"])
    assert all(row[:2] == [edition, price_year] for row in dataset["rows"])
    if table == "technical-assumptions":
        assert [d["field"] for d in dataset["field_definitions"]] == columns[7:]
        assert len({tuple(row[:7]) for row in dataset["rows"]}) == count
    else:
        assert len({tuple(row[:7]) for row in dataset["rows"]}) == count
    with (ROOT / str(edition) / f"{table}.csv").open(encoding="utf-8", newline="") as f:
        header, *rows = csv.reader(f)
    assert header == columns
    assert rows == [
        ["" if cell is None else str(cell) for cell in row] for row in dataset["rows"]
    ]


def test_published_catalogue_spot_checks_and_missing_values():
    records_2020 = _load(2020, "published-estimates")["rows"]
    assert sum(row[-1] is None for row in records_2020) == 16
    assert len({row[3] for row in records_2020}) == 41
    assert any(
        row[2:5] == [2035, "Recip Gas 2000 hrs", "Central"] and row[-1] == 181
        for row in records_2020
    )
    records_2023 = _load(2023, "published-estimates")["rows"]
    assert sum(row[6] == "annex_a" for row in records_2023) == 164
    assert any(
        row[2:5] == [2030, "CCGT H Class", "High"] and row[-1] == 141
        for row in records_2023
    )
    assert any(row[3] == "Pumped storage" and row[-1] == 151 for row in records_2023)
    records_2025 = _load(2025, "published-estimates")["rows"]
    assert any(
        row[2:4] == [2030, "Gas CCGT 93% Load Factor"]
        and row[7] == "<1"
        and row[-1] == 111
        for row in records_2025
    )
    assert any(
        row[2:4] == [2035, "Deep Granite Geothermal"] and row[-1] == 60
        for row in records_2025
    )
