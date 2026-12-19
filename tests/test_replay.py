"""Exercise calculation snapshots and atomic exports with saved inputs."""

import json
import os
from pathlib import Path

import pytest
from click.testing import CliRunner

from lconrg import capture_replay, load_replay
from lconrg.cli import main

from .test_dated_pricing import settings


def test_dated_comparison_replays_without_original_files(tmp_path):
    case, comparison, source = (
        tmp_path / name for name in ("a.json", "b.json", "a.csv")
    )
    data = settings()
    data["scenario"].pop("fuel_price_gbp_per_mwh", None)
    data["scenario"]["market_data_csv"] = source.name
    case.write_text(json.dumps(data), encoding="utf-8")
    comparison.write_text(json.dumps(settings()), encoding="utf-8")
    years = range(
        data["plant"]["start_year"],
        data["plant"]["start_year"] + data["plant"]["lifetime_years"],
    )
    forecast = (
        "\ufeffyear,price_basis,price_base_year,price_base_date,fuel_price_gbp_per_mwh\r\n"
        + "".join(f"{year},real,2023,2023-12,3\r\n" for year in years)
    )
    source.write_bytes(forecast.encode())
    manifest, ledger, audit = (
        tmp_path / n for n in ("replay.json", "l.csv", "a-out.csv")
    )
    args = ["--json", "--csv", str(ledger), "--inflation-audit-csv", str(audit)]
    runner = CliRunner()
    initial = runner.invoke(
        main,
        [
            "run",
            str(case),
            "--compare",
            str(comparison),
            "--replay-manifest",
            str(manifest),
            *args,
        ],
    )
    assert initial.exit_code == 0, initial.output
    inputs = load_replay(manifest)
    assert inputs.include_inflation_audit
    assert list(inputs.entries) == ["Base", "Comparison"]
    assert inputs.entries["Base"].case.scenario.fuel_price_gbp_per_mwh == dict.fromkeys(
        years, 3.0
    )
    document = json.loads(manifest.read_bytes())
    assert document["sources"][str(source)]["text"] == forecast
    assert (
        document["resolved"]["Base"]["case"]["financial"]["price_basis_overrides"][
            "fuel_price_gbp_per_mwh"
        ]
        == "real"
    )
    expected = ledger.read_bytes(), audit.read_bytes()
    source.write_bytes(b"edited outside the snapshot")
    for path in (case, comparison, ledger, audit):
        path.unlink()
    replay = runner.invoke(main, ["replay", str(manifest), *args])
    assert replay.exit_code == 0, replay.output
    assert replay.stdout == initial.stdout
    assert (ledger.read_bytes(), audit.read_bytes()) == expected

    document["sources"][str(source)]["text"] = forecast.replace(",3", ",4")
    manifest.write_text(json.dumps(document), encoding="utf-8")
    rejected = runner.invoke(main, ["replay", str(manifest), "--json"])
    assert rejected.exit_code == 1
    assert "Source checksum mismatch" in rejected.output
    assert str(source) in rejected.output
    assert rejected.stdout == ""


def test_portfolio_replays_order_and_market_provenance(tmp_path, monkeypatch):
    case = tmp_path / "case.json"
    data = settings()
    data["scenario"].pop("fuel_price_gbp_per_mwh", None)
    case.write_text(json.dumps(data), encoding="utf-8")
    market = tmp_path / "fuel.csv"
    years = range(
        data["plant"]["start_year"],
        data["plant"]["start_year"] + data["plant"]["lifetime_years"],
    )
    market.write_text(
        "year,price_basis,price_base_year,price_base_date,fuel_price_gbp_per_mwh\n"
        + "".join(f"{year},real,2023,2023-12,3\n" for year in years),
        encoding="utf-8",
    )
    portfolio = tmp_path / "portfolio.json"
    portfolio.write_text(
        json.dumps(
            {
                "markets": {"fuel": market.name},
                "cases": {
                    "z": {"case_file": case.name, "market": "fuel"},
                    "a": {"case_file": case.name, "market": "fuel"},
                },
            }
        ),
        encoding="utf-8",
    )
    manifest = tmp_path / "snapshot.json"
    runner = CliRunner()
    original_read = Path.read_bytes
    reads = []

    def track_read(path):
        if path.parent == tmp_path:
            reads.append(path)
        return original_read(path)

    monkeypatch.setattr(Path, "read_bytes", track_read)
    captured = runner.invoke(
        main,
        ["portfolio", str(portfolio), "--json", "--replay-manifest", str(manifest)],
    )
    assert captured.exit_code == 0, captured.output
    assert reads == [portfolio, case, market]
    for path in reads:
        path.unlink()
    replay = runner.invoke(main, ["replay", str(manifest), "--json"])
    assert replay.exit_code == 0, replay.output
    assert replay.stdout == captured.stdout
    assert list(json.loads(replay.stdout)) == ["z", "a"]


def test_schedule_keys_are_canonical_across_year_widths(tmp_path):
    data = settings()
    data["plant"].update(
        start_year=999, lifetime_years=2, capital_cost_gbp={"999": 20, "1000": 30}
    )
    data["plant"].pop("price_base_date")
    data["financial"] = {"base_year": 999, "discount_rate": 0}
    case, snapshot = tmp_path / "case.json", tmp_path / "snapshot.json"
    case.write_text(json.dumps(data), encoding="utf-8")
    runner = CliRunner()
    captured = runner.invoke(
        main, ["run", str(case), "--json", "--replay-manifest", str(snapshot)]
    )
    assert captured.exit_code == 0, captured.output
    replayed = runner.invoke(main, ["replay", str(snapshot), "--json"])
    assert replayed.exit_code == 0, replayed.output
    assert replayed.stdout == captured.stdout


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({"schema_version": True}, "Unsupported replay schema version"),
        ({"resolved": {}}, "Replay manifest checksum mismatch"),
    ],
)
def test_invalid_manifests_are_rejected(tmp_path, change, error):
    case = tmp_path / "case.json"
    case.write_text(json.dumps(settings()), encoding="utf-8")
    _, contents = capture_replay(case)
    document = json.loads(contents)
    document.update(change)
    snapshot = tmp_path / "capture.json"
    snapshot.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        load_replay(snapshot)


@pytest.mark.parametrize("collision", ["existing", "duplicate", "race"])
def test_snapshot_and_csv_publication_rolls_back(tmp_path, monkeypatch, collision):
    case = tmp_path / "case.json"
    case.write_text(json.dumps(settings()), encoding="utf-8")
    ledger, audit, snapshot = (
        tmp_path / n for n in ("l.csv", "a.csv", "snapshot.json")
    )
    if collision == "existing":
        snapshot.write_text("existing", encoding="utf-8")
    elif collision == "duplicate":
        snapshot = ledger
    else:
        link = os.link

        def race(source, target):
            if target == snapshot:
                target.write_text("existing", encoding="utf-8")
            link(source, target)

        monkeypatch.setattr(os, "link", race)

    result = CliRunner().invoke(
        main,
        [
            "run",
            str(case),
            "--json",
            "--csv",
            str(ledger),
            "--inflation-audit-csv",
            str(audit),
            "--replay-manifest",
            str(snapshot),
        ],
    )
    assert result.exit_code == 1
    assert result.stdout == ""
    assert not ledger.exists()
    assert not audit.exists()
    if collision != "duplicate":
        assert snapshot.read_text(encoding="utf-8") == "existing"
    assert not list(tmp_path.glob(".*.tmp"))
