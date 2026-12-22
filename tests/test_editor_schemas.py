"""Check the offline editor schemas against public input entry points."""

import json
import shutil
from dataclasses import asdict
from pathlib import Path

import pytest
from click.testing import CliRunner
from jsonschema import Draft7Validator
from referencing import Registry, Resource

from lconrg import (
    calculate_lcoe,
    calculate_portfolio,
    compare_measures,
    load_case,
    load_portfolio,
    load_replay,
)
from lconrg.cli import main

ROOT = Path(__file__).resolve().parents[1]
SCHEMAS = ROOT / "schemas/v1"
SAMPLES = ROOT / "samples"
CCGT = SAMPLES / "desnz/2025/annex-b/market-csv-example/ccgt_h_class__2025_medium.json"
PORTFOLIOS = SAMPLES / "portfolio"
NAMED = PORTFOLIOS / "named-capacity.json"
DATED = PORTFOLIOS / "shared-dated-gbp.json"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, contents):
    path.write_text(json.dumps(contents), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def validators():
    schemas = {path: read_json(path) for path in SCHEMAS.glob("*.schema.json")}
    for schema in schemas.values():
        Draft7Validator.check_schema(schema)
    # An in-memory registry resolves only registered local file URIs. An
    # accidental remote or missing reference fails the tests.
    registry = Registry().with_resources(
        (path.as_uri(), Resource.from_contents(schema))
        for path, schema in schemas.items()
    )
    return {
        name: Draft7Validator(
            {"$ref": (SCHEMAS / f"{name}.schema.json").as_uri()},
            registry=registry,
            format_checker=Draft7Validator.FORMAT_CHECKER,
        )
        for name in (
            "case",
            "portfolio",
            "override",
            "split-case",
            "plant",
            "scenario",
            "finance",
            "receipt",
            "review",
        )
    }


def run_cli(*args):
    result = CliRunner().invoke(main, [str(arg) for arg in args])
    assert result.exit_code == 0, result.output
    return json.loads(result.output)


@pytest.mark.parametrize(
    "path",
    sorted((SAMPLES / "desnz").rglob("*.json")),
    ids=lambda path: str(path.relative_to(SAMPLES)),
)
def test_existing_single_asset_cases(validators, path):
    validators["case"].validate(read_json(path))
    case = load_case(path)
    assert calculate_lcoe(case.plant, case.scenario, case.financial)


def test_dated_case_and_plant_hurdle(validators, tmp_path):
    manifest = read_json(DATED)
    member = manifest["cases"]["ccgt"]
    data = {
        "plant": member["plant"],
        "scenario": member["scenario"],
        "financial": manifest["financial"],
    }
    data["plant"].update(
        discount_rate=data["financial"].pop("discount_rate"),
        discount_rate_basis="nominal",
    )
    # The standalone loader inherits a plant hurdle when finance omits it.
    validators["case"].validate(data)
    case = load_case(save_json(tmp_path / "dated.case.json", data))
    result = calculate_lcoe(case.plant, case.scenario, case.financial)
    assert result.pricing_metadata.valuation_date == "2027-04-01"
    assert result.pricing_metadata.reporting_price_date == "2027-04"
    data["financial"]["use_common_discount_rate"] = True
    assert not validators["case"].is_valid(data)


def test_dated_capacity_settlement_schema(validators):
    manifest = read_json(SAMPLES / "portfolio/dated-capacity/portfolio.json")
    validators["portfolio"].validate(manifest)
    terms = manifest["cases"]["synthetic"]["annual_receipts"]["streams"]["contract"]
    receipt = {
        "format": "lconrg.receipt",
        "schema_version": 1,
        "id": "contract",
        "terms": terms,
    }
    validators["receipt"].validate(receipt)
    terms["settlement_dates"]["2028"] = "January 2029"
    assert not validators["portfolio"].is_valid(manifest)
    assert not validators["receipt"].is_valid(receipt)


def test_dated_shared_real_hurdle_requires_the_dated_member_schema(
    validators, tmp_path
):
    manifest = read_json(DATED)
    member = manifest["cases"]["ccgt"]
    member["dcf"].update(discount_rate=0.07, discount_rate_basis="real")
    validators["portfolio"].validate(manifest)
    assert (
        load_portfolio(save_json(tmp_path / "real.json", manifest))[
            "ccgt"
        ].dcf_project.discount_rate_basis
        == "real"
    )
    finance = {
        "format": "lconrg.finance",
        "schema_version": 1,
        "financial": {
            key: value
            for key, value in manifest["financial"].items()
            if key not in {"discount_rate", "discount_rate_basis", "price_base_year"}
        },
        "dcf": {key: value for key, value in member["dcf"].items() if key != "revenue"},
        "shared_annual_costs": member["shared_annual_costs"],
    }
    validators["finance"].validate(finance)
    member["shared_annual_costs"]["dcf_valuation_date"] = None
    assert not validators["portfolio"].is_valid(manifest)
    assert not validators["finance"].is_valid(finance)


@pytest.mark.parametrize(
    "path",
    sorted(
        path for path in PORTFOLIOS.rglob("*.json") if path.parent.name != "refresh"
    ),
    ids=lambda path: str(path.relative_to(PORTFOLIOS)),
)
def test_existing_portfolios(validators, path):
    validators["portfolio"].validate(read_json(path))
    entries = load_portfolio(path)
    assert calculate_portfolio(
        entries, include_dcf=any(entry.dcf_project for entry in entries.values())
    )


@pytest.mark.parametrize("name", ["fuel", "capex"])
def test_existing_sparse_overlays(validators, name):
    path = PORTFOLIOS / "refresh" / f"{name}.json"
    validators["override"].validate(read_json(path))
    report = compare_measures(NAMED, overrides=path)
    assert report["assumptions_changed"]


def test_complete_and_replayed_ccgt_agree_with_python(validators, tmp_path):
    source = tmp_path / "inputs"
    shutil.copytree(CCGT.parent, source)
    path = source / CCGT.name
    validators["case"].validate(read_json(path))
    original, market = path.read_bytes(), (source / "ccgt-market.csv").read_bytes()
    case = load_case(path)
    result = calculate_lcoe(case.plant, case.scenario, case.financial)
    summary = run_cli("run", path, "--json")
    replay_path = tmp_path / "replay.json"
    assert run_cli("run", path, "--replay-manifest", replay_path, "--json") == summary
    assert summary["Base"]["lcoe_gbp_per_mwh"] == result.lcoe_gbp_per_mwh
    expected_bases = {
        field: asdict(basis) for field, basis in result.market_price_bases.items()
    }
    assert summary["Base"]["market_price_bases"] == json.loads(
        json.dumps(expected_bases)
    )
    assert result.market_price_bases
    assert path.read_bytes() == original
    assert (source / "ccgt-market.csv").read_bytes() == market

    source.rename(tmp_path / "archived-inputs")
    assert run_cli("replay", replay_path, "--json") == summary
    restored = load_replay(replay_path).entries["Base"].case
    replayed = calculate_lcoe(restored.plant, restored.scenario, restored.financial)
    assert replayed.lcoe_gbp_per_mwh == result.lcoe_gbp_per_mwh
    assert replayed.market_price_bases == result.market_price_bases


@pytest.mark.parametrize(
    ("section", "field", "value"),
    [
        ("scenario", "load_factor", None),
        ("scenario", "load_factor", {"not-a-year": 0.3}),
        ("scenario", "load_factor", [0.3]),
        ("plant", "capital_cost_gbp", 1000),
        ("plant", "capacity_mww", 1000),
        ("financial", "discount_rate_basis", "escalated"),
    ],
)
def test_bad_case_fields_rejected_by_editor_and_runtime(
    validators, tmp_path, section, field, value
):
    shutil.copy(CCGT.parent / "ccgt-market.csv", tmp_path)
    raw = read_json(CCGT)
    raw[section][field] = value
    assert not validators["case"].is_valid(raw)
    with pytest.raises(ValueError):
        case = load_case(save_json(tmp_path / "bad.case.json", raw))
        calculate_lcoe(case.plant, case.scenario, case.financial)


def test_missing_case_section_rejected_by_editor_and_loader(validators, tmp_path):
    raw = read_json(CCGT)
    del raw["scenario"]
    assert not validators["case"].is_valid(raw)
    with pytest.raises(ValueError, match="Expected plant, scenario and financial"):
        load_case(save_json(tmp_path / "bad.case.json", raw))


def test_bad_dcf_only_member_rejected_by_editor_and_loader(validators, tmp_path):
    raw = {"cases": {"project": {"dcf": {"currency": "GBP", "discount_rate": 0.08}}}}
    assert not validators["portfolio"].is_valid(raw)
    with pytest.raises(ValueError, match="requires dcf.base_year"):
        load_portfolio(save_json(tmp_path / "bad.portfolio.json", raw))

    raw["cases"]["project"]["dcf"].update(
        base_year=2028, cash_flow_basis="real", discount_rate_basis="nominal"
    )
    assert not validators["portfolio"].is_valid(raw)
    with pytest.raises(ValueError, match="does not match"):
        load_portfolio(save_json(tmp_path / "bad.portfolio.json", raw))


@pytest.mark.parametrize(
    ("changes", "error"),
    [
        ({"case_file": "other.json"}, "Unknown"),
        ({"scenario": {"load_factor": None}}, "cannot be null"),
        ({"plant": {"fixed_opex_gbp": {"2030": None}}}, "cannot be null"),
        ({"dcf": {"revenue": None}}, "cannot be null"),
        (
            {"annual_receipts": {"streams": {"market": {"cash": None}}}},
            "cannot be null",
        ),
    ],
)
def test_bad_overlay_fields_rejected_by_editor_and_application(
    validators, tmp_path, changes, error
):
    raw = {"cases": {"ccgt": changes}}
    assert not validators["override"].is_valid(raw)
    with pytest.raises(ValueError, match=error):
        compare_measures(
            NAMED, overrides=save_json(tmp_path / "bad.override.json", raw)
        )


def test_runtime_checks_raw_keys_coverage_and_csv_references(validators, tmp_path):
    data = read_json(CCGT)
    data["scenario"]["load_factor"] = {"2030": 0.3, "02030": 0.3}
    validators["case"].validate(data)
    path = save_json(tmp_path / "bad.case.json", data)
    with pytest.raises(ValueError, match="more than one value for 2030"):
        load_case(path)

    data["scenario"]["load_factor"] = {"2030": 0.3}
    validators["case"].validate(data)
    save_json(path, data)
    with pytest.raises(ValueError, match="ccgt-market.csv"):
        load_case(path)
    shutil.copy(CCGT.parent / "ccgt-market.csv", tmp_path)
    case = load_case(path)
    with pytest.raises(ValueError, match="missing years"):
        calculate_lcoe(case.plant, case.scenario, case.financial)

    repeated_key = path.read_text(encoding="utf-8").replace(
        '"load_factor":', '"load_factor": 0.3, "load_factor":'
    )
    validators["case"].validate(json.loads(repeated_key))
    path.write_text(repeated_key, encoding="utf-8")
    with pytest.raises(ValueError, match="Repeated JSON key"):
        load_case(path)


def test_legacy_annual_year_labels_and_nullable_overlay(validators, tmp_path):
    raw = {
        "plant": {
            "capacity_mw": 1,
            "efficiency": 1,
            "start_year": 1701,
            "lifetime_years": 1,
            "capital_cost_gbp": {"1700": 10},
        },
        "scenario": {"load_factor": 1},
        "financial": {
            "base_year": 1700,
            "price_base_year": 1700,
            "discount_rate": 0,
            "inflation_rate": 0.02,
        },
    }
    validators["case"].validate(raw)
    case = load_case(save_json(tmp_path / "legacy.case.json", raw))
    assert (
        calculate_lcoe(case.plant, case.scenario, case.financial).lcoe_gbp_per_mwh > 0
    )

    edits = {"financial": {"dated": None}}
    validators["override"].validate(edits)
    report = compare_measures(
        NAMED, overrides=save_json(tmp_path / "no-dates.override.json", edits)
    )
    assert report["assumptions_changed"][0]["field"] == "financial.dated"


def test_override_csv_path_is_relative_to_override(validators, tmp_path):
    path = tmp_path / "case.case.json"
    shutil.copy(CCGT, path)
    shutil.copy(CCGT.parent / "ccgt-market.csv", tmp_path)
    manifest = tmp_path / "base.portfolio.json"
    raw = {"cases": {"ccgt": {"case_file": path.name}}}
    validators["portfolio"].validate(raw)
    save_json(manifest, raw)

    patches = tmp_path / "patches"
    patches.mkdir()
    shutil.copy(CCGT.parent / "ccgt-market.csv", patches)
    patch = {"cases": {"ccgt": {"scenario": {"market_data_csv": "ccgt-market.csv"}}}}
    validators["override"].validate(patch)
    override = save_json(patches / "replacement.override.json", patch)
    report = compare_measures(manifest, overrides=override, measures=("lcoe",))
    assert report["assumptions_changed"][0]["source"] == str(override)


@pytest.mark.parametrize("path", sorted((SAMPLES / "split-case").rglob("*.json")))
def test_split_samples_use_offline_component_schemas(validators, path):
    name = path.name.split(".")[-2]
    validators[name].validate(read_json(path))
    mappings = read_json(ROOT / ".vscode/settings.json")["json.schemas"]
    assert {
        "fileMatch": [f"**/*.{name}.json"],
        "url": f"./schemas/v1/{name}.schema.json",
    } in mappings


def test_split_schemas_enforce_local_field_ownership(validators):
    root = SAMPLES / "split-case"
    scenario = read_json(root / "scenarios/gross.scenario.json")
    scenario["scenario"]["market_data_csv"] = "ambiguous.csv"
    assert not validators["scenario"].is_valid(scenario)
    finance = read_json(root / "finance/gbp.finance.json")
    finance["financial"]["price_basis_overrides"] = {"capital_cost_gbp": "nominal"}
    assert not validators["finance"].is_valid(finance)
    receipt = read_json(root / "receipts/capacity.receipt.json")
    receipt["terms"]["price_per_kw_year"] = 42
    assert not validators["receipt"].is_valid(receipt)


def test_review_example_has_local_association_and_valid_schema(validators):
    path = SAMPLES / "review" / "plants.review.json"
    raw = read_json(path)
    validators["review"].validate(raw)
    settings = read_json(ROOT / ".vscode/settings.json")
    assert {
        "fileMatch": ["**/*.review.json"],
        "url": "./schemas/v1/review.schema.json",
    } in settings["json.schemas"]
    raw["markets"]["high-gas"]["weight"] = 0.5
    assert not validators["review"].is_valid(raw)
