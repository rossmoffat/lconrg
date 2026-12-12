"""Staging, upload binding and atomic commit tests."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from lconrg import load_case
from lconrg_app import intake
from lconrg_app.evaluation import ValidCase, evaluate_case
from lconrg_app.intake import ImportRequest, UploadedAsset, commit_import, stage_import
from lconrg_app.portfolio import CaseKey, Portfolio, ScenarioId, TechnologyId

BASE = CaseKey(TechnologyId("ccgt"), ScenarioId("base"))
SHOCK = CaseKey(TechnologyId("ccgt"), ScenarioId("shock"))


def case_asset(*, plant=None, scenario=None, financial=None):
    data = {
        "plant": {
            "capacity_mw": 100,
            "efficiency": 0.5,
            "start_year": 2030,
            "lifetime_years": 2,
            **(plant or {}),
        },
        "scenario": {"load_factor": 0.5, **(scenario or {})},
        "financial": {"base_year": 2030, "discount_rate": 0.0, **(financial or {})},
    }
    return UploadedAsset("case", "project.json", json.dumps(data).encode())


def csv_asset(price=20, *, rows=None):
    header = "year,price_basis,price_base_year,fuel_price_gbp_per_mwh\n"
    rows = f"2030,real,2029,{price}\n2031,real,2029,{price}\n" if rows is None else rows
    return UploadedAsset("market", "received.csv", (header + rows).encode())


def test_explicit_binding_replays_local_loader_without_web_filesystem(
    tmp_path, monkeypatch
):
    script_case = case_asset(scenario={"market_data_csv": "forecast.csv"})
    received = csv_asset()
    local_case = tmp_path / script_case.name
    local_case.write_bytes(script_case.content)
    (tmp_path / "forecast.csv").write_bytes(received.content)
    expected = load_case(local_case)

    def fail(*args, **kwargs):
        pytest.fail("An uploaded reference attempted to read a host path")

    with monkeypatch.context() as mp:
        mp.setattr(Path, "read_text", fail)
        mp.setattr(Path, "open", fail)
        same_window = ImportRequest(BASE, "case", "market")
        second_window = ImportRequest(SHOCK, "case", "market")
        staged = stage_import([script_case, received], [same_window, second_window])

    assert not staged.asset_errors
    assert all(preview.error is None for preview in staged.previews)
    portfolio = commit_import(staged)
    assert portfolio.keys() == (BASE, SHOCK)
    assert portfolio.case_for(BASE) == expected
    evaluated = evaluate_case(portfolio, BASE)
    assert isinstance(evaluated, ValidCase)
    assert evaluated.result.lcoe_gbp_per_mwh == 40.0


@pytest.mark.parametrize(
    "name",
    ["../forecast.csv", "/etc/forecast.csv", "C:\\forecast.csv", "s3://bucket/f.csv"],
)
def test_non_basename_reference_never_reads_host_paths(name, monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("A malicious case reached the market parser")

    monkeypatch.setattr(intake, "load_market_profile", fail)
    staged = stage_import(
        [case_asset(scenario={"market_data_csv": name}), csv_asset()],
        [ImportRequest(BASE, "case", "market")],
    )
    assert "not a path" in staged.previews[0].error
    with pytest.raises(ValueError, match="clean subset"):
        commit_import(staged)


@pytest.mark.parametrize(
    ("binding", "reason"),
    [("absent-id", "Missing uploaded .csv"), (None, "explicit CSV binding")],
)
def test_no_automatic_filename_binding(binding, reason):
    case = case_asset(scenario={"market_data_csv": "received.csv"})
    staged = stage_import([case, csv_asset()], [ImportRequest(BASE, "case", binding)])
    assert reason in staged.previews[0].error


def test_invalid_and_valid_requests_can_commit_only_an_explicit_clean_subset():
    good = case_asset(scenario={"fuel_price_gbp_per_mwh": 20})
    bad = replace(
        case_asset(scenario={"load_factor": 0}), asset_id="bad", name="bad.json"
    )
    current = Portfolio({})
    requests = [ImportRequest(BASE, "case"), ImportRequest(SHOCK, "bad")]
    staged = stage_import([good, bad], requests, current)
    assert staged.previews[0].error is None
    assert "generation" in staged.previews[1].error
    assert staged.previews[1].filename == "bad.json"
    assert staged.previews[1].request.key == SHOCK
    with pytest.raises(ValueError, match="clean subset"):
        commit_import(staged, current)
    with pytest.raises(ValueError, match="not ready"):
        commit_import(staged, current, selected=[BASE, SHOCK])
    clean = commit_import(staged, current, selected=[BASE])
    assert clean.keys() == (BASE,)
    assert current.keys() == ()
    with pytest.raises(ValueError, match="already exists"):
        commit_import(staged, clean, selected=[BASE])


def test_upload_ids_filenames_and_case_keys_cannot_overwrite():
    case = case_asset()
    for second, expected in [
        (replace(case, name="second.json"), "duplicate upload ID"),
        (replace(case, name="PROJECT.JSON", asset_id="another"), "duplicate filename"),
    ]:
        stage = stage_import([case, second], [ImportRequest(BASE, "case")])
        assert expected in stage.previews[0].error
        assert stage.asset_errors
    stage = stage_import([case], [ImportRequest(BASE, "case")] * 2)
    assert all("Duplicate technology/scenario" in p.error for p in stage.previews)
    clean = commit_import(stage_import([case], [ImportRequest(BASE, "case")]))
    stage = stage_import([case], [ImportRequest(BASE, "case")], clean)
    assert "Duplicate technology/scenario" in stage.previews[0].error


@pytest.mark.parametrize(
    ("asset", "market", "reason"),
    [
        (case_asset(plant={"capacity_mw": -5}), None, "Capacity"),
        (case_asset(plant={"lifetime_years": 2**50}), None, "plant.lifetime_years"),
        (
            case_asset(plant={"decommissioning_gbp": {"88888888": 0}}),
            None,
            "plant.decommissioning_gbp year 88888888",
        ),
        (
            case_asset(scenario={"load_factor": {"2030": 0.5, "02030": 0.8}}),
            None,
            "load_factor has more than one value for 2030",
        ),
        (
            case_asset(
                scenario={"market_data_csv": "m.csv", "fuel_price_gbp_per_mwh": 1}
            ),
            csv_asset(),
            "fuel_price_gbp_per_mwh appears in JSON and CSV",
        ),
        (
            case_asset(
                scenario={"market_data_csv": "m.csv"},
                financial={"price_base_year": 2020},
            ),
            csv_asset(),
            "conflicts with case price_base_year",
        ),
        (
            case_asset(scenario={"market_data_csv": "m.csv"}),
            csv_asset(rows="2030,real,2029,20\n2030,real,2029,30\n"),
            "2030",
        ),
        (
            case_asset(scenario={"market_data_csv": "m.csv"}),
            csv_asset(rows="2030,real,2029,20\n"),
            "2031",
        ),
        (case_asset(), csv_asset(), "scenario.market_data_csv is missing"),
    ],
)
def test_case_field_and_year_diagnostics(asset, market, reason):
    assets = [asset] if market is None else [asset, market]
    request = ImportRequest(BASE, "case", None if market is None else market.asset_id)
    staged = stage_import(assets, [request])
    assert reason in staged.previews[0].error


def test_resource_limits_are_checked_before_parsing(monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("Input bytes were parsed before resource limits were checked")

    monkeypatch.setattr(intake, "_parse_case_text", fail)
    case = case_asset()
    request = ImportRequest(BASE, "case")
    with pytest.raises(ValueError, match="at most"):
        stage_import([case], [request] * (intake.MAX_CASES + 1))
    with pytest.raises(ValueError, match="at most"):
        stage_import([case] * (intake.MAX_ASSETS + 1), [request])
    monkeypatch.setattr(intake, "MAX_ASSET_BYTES", 10)
    with pytest.raises(ValueError, match="per file"):
        stage_import([case], [request])
    monkeypatch.setattr(intake, "MAX_ASSET_BYTES", 1024)
    monkeypatch.setattr(intake, "MAX_BATCH_BYTES", len(case.content) * 2 - 1)
    with pytest.raises(ValueError, match="across all uploaded files"):
        stage_import([case, case], [request])


def test_two_batches_with_identical_asset_ids_are_independent():
    case = case_asset(scenario={"market_data_csv": "m.csv"})
    request = ImportRequest(BASE, "case", "market")
    first = stage_import([case, csv_asset(20)], [request])
    second = stage_import([case, csv_asset(30)], [request])
    first_value = evaluate_case(commit_import(first), BASE)
    second_value = evaluate_case(commit_import(second), BASE)
    assert isinstance(first_value, ValidCase)
    assert isinstance(second_value, ValidCase)
    assert first_value.result.lcoe_gbp_per_mwh == 40.0
    assert second_value.result.lcoe_gbp_per_mwh == 60.0


def test_one_market_file_serves_two_windows_without_interpolation():
    first = case_asset(scenario={"market_data_csv": "curve.csv"})
    second = replace(
        case_asset(
            plant={"start_year": 2031}, scenario={"market_data_csv": "curve.csv"}
        ),
        asset_id="second",
        name="later.json",
    )
    csv = csv_asset(rows="2030,real,2029,20\n2031,real,2029,25\n2032,real,2029,30\n")
    staged = stage_import(
        [first, second, csv],
        [
            ImportRequest(BASE, "case", "market"),
            ImportRequest(SHOCK, "second", "market"),
        ],
    )
    book = commit_import(staged)
    assert book.case_for(BASE).scenario.fuel_price_gbp_per_mwh == {2030: 20, 2031: 25}
    assert book.case_for(SHOCK).scenario.fuel_price_gbp_per_mwh == {2031: 25, 2032: 30}


def test_market_accepts_only_known_unit_columns():
    asset = case_asset(scenario={"market_data_csv": "curve.csv"})
    wrong_unit = replace(
        csv_asset(),
        content=csv_asset().content.replace(
            b"fuel_price_gbp_per_mwh", b"fuel_price_gbp_per_kwh"
        ),
    )
    staged = stage_import([asset, wrong_unit], [ImportRequest(BASE, "case", "market")])
    assert "fuel_price_gbp_per_kwh" in staged.previews[0].error
