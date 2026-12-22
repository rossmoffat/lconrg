"""Regression checks for joint external inputs and offline replay."""

import csv
import json
from datetime import date
from decimal import Decimal, localcontext
from hashlib import sha256
from pathlib import Path

import pytest

from lconrg import capture_market_paths, load_market_paths, replay_market_paths

EXAMPLE = Path(__file__).resolve().parents[1] / "docs/examples/risk"


@pytest.fixture
def inputs():
    manifest = json.loads((EXAMPLE / "market_paths.json").read_bytes())
    with (EXAMPLE / "market_paths.csv").open(newline="", encoding="utf-8") as table:
        return manifest, list(csv.DictReader(table))


def _write(tmp_path, data, rows, *, name="manifest.json"):
    manifest = tmp_path / name
    manifest.write_text(json.dumps(data), encoding="utf-8")
    table = tmp_path / data["observations_file"]
    with table.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return manifest, table


def test_load_joint_values_and_replay(tmp_path, inputs):
    data, rows = inputs
    manifest, table = _write(tmp_path, data, rows[::-1], name="-vendor.json")
    loaded = load_market_paths(manifest)
    (calm, windy), (stress,) = loaded.weighted_paths, loaded.stresses
    assert (calm.path_id, windy.path_id, stress.path_id) == (
        "calm",
        "windy",
        "high-gas",
    )
    assert (calm.weight, windy.weight, stress.weight) == (
        Decimal("0.25"),
        Decimal("0.75"),
        None,
    )
    assert [item.on for item in windy.observations] == [
        date(2028, 2, 28),
        date(2028, 2, 29),
    ]
    assert windy.observations[-1].values == {
        "gb-power": -6,
        "gb-gas": 23,
        "gb-carbon": 27,
        "wind": 19,
        "gb-demand": 98,
        "eur-to-gbp": 0.89,
        "gbp-rate": -0.002,
        "gb-inflation": 0.017,
    }
    assert stress.observations[-1].values["gb-gas"] == 99
    assert loaded.source_hashes == {
        path.name: sha256(path.read_bytes()).hexdigest() for path in (manifest, table)
    }
    snapshot = tmp_path / "replay.json"
    saved = capture_market_paths(manifest)
    snapshot.write_text(json.dumps(saved), encoding="utf-8")
    manifest.unlink()
    table.unlink()
    assert replay_market_paths(snapshot) == loaded
    saved["sources"][table.name]["base64"] += "A"
    snapshot.write_text(json.dumps(saved), encoding="utf-8")
    with pytest.raises(ValueError, match="checksum mismatch"):
        replay_market_paths(snapshot)


@pytest.mark.parametrize(
    ("weight", "error"),
    [
        ("-0.01", "weight"),
        ("NaN", "weight"),
        ("1.01", "weight"),
        (0.25, "weight"),
        (True, "weight"),
        ("0.250000000000000001", "sum to exactly"),
        ("0.249999999999999999", "sum to exactly"),
    ],
)
def test_invalid_weights(tmp_path, inputs, weight, error):
    data, rows = inputs
    data["paths"][0]["weight"] = weight
    manifest, _ = _write(tmp_path, data, rows)
    with localcontext() as context:
        context.prec = 1
        with pytest.raises(ValueError, match=error):
            load_market_paths(manifest)


def test_zero_weight_and_single_day(tmp_path, inputs):
    data, rows = inputs
    data["paths"][0]["weight"] = "0"
    data["paths"][1]["weight"] = "1.000000000000000000"
    data["calendar"]["start"] = data["calendar"]["end"]
    manifest, _ = _write(
        tmp_path, data, [row for row in rows if row["date"].endswith("29")]
    )
    calm, windy = load_market_paths(manifest).weighted_paths
    assert calm.weight == 0
    assert windy.weight == 1
    assert len(calm.observations) == 1
    assert windy.observations[0].on == date(2028, 2, 29)


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("value", "", "finite"),
        ("value", "1_000", "finite"),
        ("value", "1e-9999", "representable"),
        ("unit", "EUR/GBP", "FX quote direction"),
        ("price_basis", "nominal", "price basis"),
        ("price_base_month", "2027-11", "price base month"),
        ("date", "2028-03-01", "outside the calendar"),
        ("date", "2028-02-30", "valid date"),
        ("path_id", "unknown", "Undeclared path"),
        ("series_id", "unknown", "Undeclared series"),
    ],
)
def test_malformed_observations(tmp_path, inputs, field, value, error):
    data, rows = inputs
    row = (
        next(row for row in rows if row["series_id"] == "eur-to-gbp")
        if field == "unit"
        else rows[0]
    )
    row[field] = value
    manifest, _ = _write(tmp_path, data, rows)
    with pytest.raises(ValueError, match=error):
        load_market_paths(manifest)


@pytest.mark.parametrize(
    ("missing", "error"), [(1, "missing series"), (8, "calendar has gaps")]
)
def test_incomplete_path(tmp_path, inputs, missing, error):
    data, rows = inputs
    manifest, _ = _write(tmp_path, data, rows[missing:])
    with pytest.raises(ValueError, match=error):
        load_market_paths(manifest)


def test_duplicate_ids_and_observations(tmp_path, inputs):
    data, rows = inputs
    data["stresses"].append(data["paths"][0]["id"])
    manifest, _ = _write(tmp_path, data, rows)
    with pytest.raises(ValueError, match="Duplicate path ID"):
        load_market_paths(manifest)
    data["stresses"].pop()
    manifest, _ = _write(tmp_path, data, [*rows, rows[0]])
    with pytest.raises(ValueError, match="Duplicate observation"):
        load_market_paths(manifest)


def test_parquet_typed_dates_and_binary_replay(tmp_path, inputs):
    arrow = pytest.importorskip("pyarrow")
    parquet = pytest.importorskip("pyarrow.parquet")
    data, rows = inputs
    csv_manifest, _ = _write(tmp_path, data, rows)
    csv_result = load_market_paths(csv_manifest)
    data["observations_file"] = "table.parquet"
    parquet_manifest = tmp_path / "parquet.json"
    parquet_manifest.write_text(json.dumps(data), encoding="utf-8")
    table = tmp_path / "table.parquet"
    parquet.write_table(
        arrow.Table.from_pylist(
            [
                {
                    **row,
                    "date": date.fromisoformat(row["date"]),
                    "value": float(row["value"]),
                    "price_basis": row["price_basis"] or None,
                    "price_base_month": row["price_base_month"] or None,
                }
                for row in rows
            ]
        ),
        table,
    )
    result = load_market_paths(parquet_manifest)
    assert result.weighted_paths == csv_result.weighted_paths
    assert result.stresses == csv_result.stresses
    assert result.series == csv_result.series
    assert result.source_hashes[table.name] == sha256(table.read_bytes()).hexdigest()
    snapshot = tmp_path / "replay.json"
    snapshot.write_text(
        json.dumps(capture_market_paths(parquet_manifest)), encoding="utf-8"
    )
    table.unlink()
    parquet_manifest.unlink()
    assert replay_market_paths(snapshot) == result


@pytest.mark.parametrize(
    ("frequency", "dates", "off_grid"),
    [
        ("monthly", ("2028-12-01", "2029-01-01"), "2028-12-31"),
        ("annual", ("2028-01-01", "2029-01-01"), "2028-12-01"),
    ],
)
def test_calendar_rollover(tmp_path, inputs, frequency, dates, off_grid):
    data, rows = inputs
    start, end = dates
    data["calendar"] = {"frequency": frequency, "start": start, "end": end}
    for row in rows:
        row["date"] = end if row["date"].endswith("29") else start
    manifest, _ = _write(tmp_path, data, rows)
    observed = load_market_paths(manifest).weighted_paths[-1].observations
    assert tuple(value.on.isoformat() for value in observed) == dates
    rows[0]["date"] = off_grid
    manifest, _ = _write(tmp_path, data, rows)
    with pytest.raises(ValueError, match=f"{frequency} calendar"):
        load_market_paths(manifest)


def test_reciprocal_quotes_must_agree_per_path_date(tmp_path, inputs):
    data, rows = inputs
    data["series"]["gbp-to-eur"] = {"kind": "fx", "unit": "EUR/GBP"}
    reverse_quotes = [
        {
            **row,
            "series_id": "gbp-to-eur",
            "unit": "EUR/GBP",
            "value": str(1 / float(row["value"])),
        }
        for row in rows
        if row["series_id"] == "eur-to-gbp"
    ]
    manifest, _ = _write(tmp_path, data, rows + reverse_quotes)
    assert (
        load_market_paths(manifest)
        .weighted_paths[0]
        .observations[0]
        .values["gbp-to-eur"]
        == 1 / 0.85
    )
    reverse_quotes[0]["value"] = reverse_quotes[-1]["value"]
    manifest, _ = _write(tmp_path, data, rows + reverse_quotes)
    with pytest.raises(ValueError, match="calm, 2028-02-28:.*reciprocal"):
        load_market_paths(manifest)
