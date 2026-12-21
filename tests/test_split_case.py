"""Exercise split input assembly through installed public interfaces."""

import json
import os
import shutil
from hashlib import sha256
from pathlib import Path

import pandas as pd
import pytest
from click.testing import CliRunner

from lconrg import (
    calculate_lcoe,
    calculate_measure,
    calculate_portfolio,
    capture_replay,
    compare_measures,
    load_case,
    load_portfolio,
    load_replay,
)
from lconrg.cli import main

SAMPLE = Path(__file__).resolve().parents[1] / "samples" / "split-case"


def _json(path):
    return json.loads(path.read_bytes())


def _write(path, data):
    path.write_bytes((json.dumps(data, indent=2) + "\r\n").encode())
    return path


@pytest.fixture
def source(tmp_path, monkeypatch):
    inputs = tmp_path / "inputs"
    shutil.copytree(SAMPLE, inputs)
    caller = tmp_path / "caller"
    caller.mkdir()
    monkeypatch.chdir(caller)
    return Path(os.path.relpath(inputs))


def _cli(*args):
    result = CliRunner().invoke(main, [str(arg) for arg in args])
    assert result.exit_code == 0, result.output
    return result.stdout_bytes


def _materialize(source, label, *, dated=False):
    """Enter equivalent monolithic inputs with sources declared at that layer."""
    plant = _json(source / "plants/ccgt.plant.json")["plant"]
    scenario_doc = _json(source / f"scenarios/{label}.scenario.json")
    finance = _json(source / "finance/gbp.finance.json")
    scenario = scenario_doc["scenario"]
    financial = finance["financial"]
    market = source / "scenarios" / scenario_doc["markets"][scenario_doc["market"]]
    scenario["market_data_csv"] = str(market.absolute())
    if dated:
        financial["dated"]["first_operating_date"] = scenario_doc[
            "first_operating_date"
        ]
    split = _json(source / f"cases/{label}.split-case.json")
    definitions = {
        name: _json(source / "cases" / reference)["terms"]
        for name, reference in split["receipt_files"].items()
    }
    revenue = list(dict.fromkeys(scenario_doc["revenue_sources"].values()))
    complete = {"plant": plant, "scenario": scenario, "financial": financial}
    single = _write(Path("complete.case.json"), complete)
    member = {
        **complete,
        "dcf": finance["dcf"],
        "shared_annual_costs": finance.get("shared_annual_costs", {}),
        "annual_receipts": {
            "schema_version": 1,
            "currency": "GBP",
            "cash_flow_basis": "nominal",
            "streams": definitions,
        },
        "revenue_data_csv": [
            str((source / "scenarios" / reference).absolute()) for reference in revenue
        ],
    }
    return single, _write(Path("complete.portfolio.json"), {"cases": {"ccgt": member}})


def _measure_record(path, measure, **options):
    # Different declared paths intentionally carry different provenance.
    data = calculate_measure(path, measure=measure, **options).to_dict()
    for stream in data["receipts"].values():
        stream.pop("source", None)
    return data


def _lcoe(case):
    return calculate_lcoe(case.plant, case.scenario, case.financial)


@pytest.mark.parametrize("label", ["gross", "net"])
def test_split_ccgt_public_parity_and_replay(source, label):
    split = source / f"cases/{label}.split-case.json"
    market_file = source / "curves/fuel-carbon.csv"
    raw_market = b"\xef\xbb\xbf" + market_file.read_bytes().replace(b"\n", b"\r\n")
    market_file.write_bytes(raw_market)
    raw_manifest = split.read_bytes().replace(b"\n", b"\r\n")
    split.write_bytes(raw_manifest)
    complete, portfolio = _materialize(source, label)
    plain_case = load_case(complete)
    split_case = load_case(split)
    assert split_case == plain_case
    result = _lcoe(split_case)
    assert result.lcoe_gbp_per_mwh == pytest.approx(171, abs=1e-10)
    pd.testing.assert_frame_equal(
        result.annual_cashflows, _lcoe(plain_case).annual_cashflows
    )
    opposite = load_case(
        source / f"cases/{'gross' if label == 'net' else 'net'}.split-case.json"
    )
    assert result.lcoe_gbp_per_mwh == _lcoe(opposite).lcoe_gbp_per_mwh

    entries = load_portfolio(split)
    entry = entries["ccgt"]
    assert entry.case == plain_case
    assert entry.dcf_project == load_portfolio(portfolio)["ccgt"].dcf_project
    market_origin = entry.field_origins["scenario.fuel_price_gbp_per_mwh"]
    assert Path(market_origin).resolve() == market_file.resolve()
    assert (
        Path(entry.field_origins["financial.effective_hurdle"]).name
        == "ccgt.plant.json"
    )
    assert (
        Path(entry.field_origins["annual_receipts.streams.capacity.kind"]).name
        == "capacity.receipt.json"
    )

    measure = calculate_measure(entries, measure="project-npv")
    assert measure.npv == pytest.approx(-10_000_000 + 3_400_000 / 1.1, abs=0.005)
    ledger = measure.to_dict()["annual_cashflows"][1]
    if label == "gross":
        assert ledger["revenue"] == 9_500_000
        assert ledger["operating_costs"] == 6_100_000
    else:
        assert ledger["revenue"] == 4_000_000
        assert ledger["operating_costs"] == 600_000
        assert measure.to_dict()["receipts"]["market_profit"]["market_profit"][
            "avoided_double_counting"
        ] == {"fuel": {"2027": 5_000_000}, "carbon_emissions": {"2027": 500_000}}
    assert _measure_record(split, "project-npv") == _measure_record(
        portfolio, "project-npv"
    )
    quote_args = {"target": "capacity", "start_year": 2027, "term_years": 1}
    quote = calculate_measure(entries, measure="capacity-break-even", **quote_args)
    assert quote.quote.rate_per_kw_year == pytest.approx(172, abs=1e-10)
    assert quote.quote.repriced_npv == pytest.approx(0, abs=0.005)
    assert _measure_record(
        split, "capacity-break-even", **quote_args
    ) == _measure_record(portfolio, "capacity-break-even", **quote_args)
    for path in (split, portfolio):
        rendered = json.loads(
            _cli("portfolio", path, "--measure", "project-npv", "--json")
        )
        assert rendered == json.loads(
            json.dumps(calculate_measure(path, measure="project-npv").to_dict())
        )

    complete_json = _cli("run", complete, "--json", "--csv", "complete.csv")
    assert complete_json == _cli("run", split, "--json", "--csv", "split.csv")
    assert Path("split.csv").read_bytes() == Path("complete.csv").read_bytes()

    output = _cli(
        "portfolio",
        split,
        "--json",
        "--dcf-csv",
        "dcf.csv",
        "--csv",
        "portfolio.csv",
        "--replay-manifest",
        "replay.json",
    )
    snapshot = _json(Path("replay.json"))
    expected = {
        path.resolve(): path.read_bytes()
        for path in source.rglob("*")
        if path.is_file()
    }
    for name, record in snapshot["sources"].items():
        data = record["text"].encode("utf-8")
        assert data == expected[Path(name).resolve()]
        assert record["sha256"] == sha256(data).hexdigest()
    assert len(snapshot["sources"]) == 10  # Manifest, six components, three CSVs.
    assert snapshot["sources"][str(split)]["text"].encode() == raw_manifest
    assert snapshot["sources"][market_origin]["text"].encode() == raw_market
    resolved = snapshot["resolved"]["ccgt"]
    assert resolved["field_origins"] == entry.field_origins
    assert (
        resolved["effective_pricing"]["cost_bases"]["fuel_price_gbp_per_mwh"]["basis"]
        == "nominal"
    )
    assert resolved["case"]["scenario"]["fuel_price_gbp_per_mwh"] == {"2027": 25.0}

    # Editing the live source affects a fresh load, but the replay uses captured bytes.
    market_file.write_bytes(raw_market.replace(b",25,25", b",30,25"))
    assert load_case(split).scenario.fuel_price_gbp_per_mwh == {2027: 30}
    source.rename(source.with_name("moved"))
    assert (
        calculate_measure(
            load_replay("replay.json").entries, measure="project-npv"
        ).to_dict()
        == measure.to_dict()
    )
    assert output == _cli(
        "replay",
        "replay.json",
        "--json",
        "--csv",
        "replayed.csv",
        "--dcf-csv",
        "replayed-dcf.csv",
    )
    assert Path("replayed.csv").read_bytes() == Path("portfolio.csv").read_bytes()
    assert Path("replayed-dcf.csv").read_bytes() == Path("dcf.csv").read_bytes()

    snapshot["sources"][market_origin]["text"] += "\n"
    with pytest.raises(ValueError, match="Source checksum mismatch.*fuel-carbon"):
        load_replay(_write(Path("changed.json"), snapshot))


def test_dated_mixed_costs_and_month_precedence(source):
    split = source / "cases/gross.split-case.json"
    plant_file = source / "plants/ccgt.plant.json"
    plant = _json(plant_file)
    plant["plant"]["price_basis_overrides"] = {"capital_cost_gbp": "real"}
    plant["plant"]["price_base_date_overrides"] = {"capital_cost_gbp": "2025-12"}
    _write(plant_file, plant)
    finance_path = source / "finance/gbp.finance.json"
    finance = _json(finance_path)
    financial = finance["financial"]
    del financial["inflation_rate"]
    del financial["reporting_price_base_year"]
    financial["dated"] = {
        "valuation_date": "2026-12-31",
        "reporting_price_date": "2026-12",
        "year_end": "12-31",
        "inflation_actuals": {
            "source": "uk_cpi",
            "vintage": "synthetic",
            "months": {"2025-12": 100},
        },
        "inflation_forecast": 0.02,
    }
    finance["dcf"]["base_year"] = 2026
    finance["shared_annual_costs"] = {"dcf_valuation_date": "2026-12-31"}
    _write(finance_path, finance)
    scenario_file = source / "scenarios/gross.scenario.json"
    scenario = _json(scenario_file)
    scenario["first_operating_date"] = "2027-03-01"
    _write(scenario_file, scenario)
    market = source / "curves/fuel-carbon.csv"
    market.write_text(
        "year,price_basis,price_base_year,price_base_date,fuel_price_gbp_per_mwh,carbon_price_gbp_per_tonne\n"
        "2027,real,2025,2026-12,25,25\n",
        encoding="utf-8",
    )
    complete, portfolio = _materialize(source, "gross", dated=True)
    assert load_case(split) == load_case(complete)
    basis = _lcoe(load_case(split)).market_price_bases["fuel_price_gbp_per_mwh"]
    assert basis.price_base_month == "2026-12"
    assert basis.ignored_legacy_years == (2025,)
    results = calculate_portfolio(load_portfolio(split), include_dcf=True)["ccgt"]
    conventional = calculate_portfolio(load_portfolio(portfolio), include_dcf=True)[
        "ccgt"
    ]
    pd.testing.assert_frame_equal(
        results.dcf.annual_cashflows, conventional.dcf.annual_cashflows
    )
    assert results.dcf.annual_cashflows.loc[2026, "capex"] == pytest.approx(
        10_200_000, abs=0.005
    )
    expected = _cli(
        "run", complete, "--json", "--inflation-audit-csv", "complete-audit.csv"
    )
    assert expected == _cli(
        "run",
        split,
        "--json",
        "--inflation-audit-csv",
        "split-audit.csv",
        "--replay-manifest",
        "dated.json",
    )
    assert (
        Path("split-audit.csv").read_bytes() == Path("complete-audit.csv").read_bytes()
    )
    assert load_replay("dated.json").entries["Base"].case == load_case(split)
    source.rename(source.with_name("moved"))
    assert expected == _cli(
        "replay", "dated.json", "--json", "--inflation-audit-csv", "again.csv"
    )
    assert Path("again.csv").read_bytes() == Path("complete-audit.csv").read_bytes()


def test_split_named_market_override_resolves_from_replacement_file(source):
    split = source / "cases/gross.split-case.json"
    manifest = _json(split)
    del manifest["receipt_files"]
    _write(split, manifest)
    scenario_path = source / "scenarios/gross.scenario.json"
    scenario = _json(scenario_path)
    del scenario["revenue_sources"]
    _write(scenario_path, scenario)
    replacement = Path("patch")
    replacement.mkdir()
    csv = replacement / "fuel-carbon.csv"
    csv.write_bytes(
        (source / "curves/fuel-carbon.csv").read_bytes().replace(b",25,25", b",35,25")
    )
    override = _write(
        replacement / "fuel.override.json", {"markets": {"central": csv.name}}
    )
    options = {"overrides": override, "measures": ("lcoe", "project-npv")}
    report = compare_measures(split, **options)
    base = report["base"]["sources"]["field_origins"]
    alternate = report["alternative"]["sources"]["field_origins"]
    assert (
        Path(base["scenario.fuel_price_gbp_per_mwh"]).resolve()
        == (source / "curves/fuel-carbon.csv").resolve()
    )
    assert Path(alternate["scenario.fuel_price_gbp_per_mwh"]).resolve() == csv.resolve()
    assert alternate["markets.central"] == str(override)
    captured = _cli(
        "portfolio",
        split,
        "--overrides",
        override,
        "--measure",
        "lcoe",
        "--measure",
        "project-npv",
        "--json",
        "--replay-manifest",
        "compare.json",
    )
    source.rename(source.with_name("moved"))
    replacement.rename("moved-patch")
    assert captured == _cli("replay", "compare.json", "--json")


@pytest.mark.parametrize(
    ("file", "section", "field", "value", "diagnostic"),
    [
        (
            "plants/ccgt.plant.json",
            "plant",
            "variable_opex_gbp_per_hour",
            1,
            "variable_opex_gbp_per_hour.*conflicts",
        ),
        (
            "receipts/capacity.receipt.json",
            "terms",
            "billed_kw",
            {"2027": 1},
            "terms.billed_kw.*conflicts",
        ),
        (
            "finance/gbp.finance.json",
            "financial",
            "price_base_year",
            2026,
            "financial.price_base_year.*ambiguous",
        ),
        ("cases/gross.split-case.json", None, "schema_version", 2, "schema_version"),
        ("plants/ccgt.plant.json", None, "schema_version", True, "schema_version"),
        (
            "cases/gross.split-case.json",
            None,
            "plant_file",
            "missing.json",
            "plant_file.*missing.json",
        ),
        (
            "cases/gross.split-case.json",
            None,
            "plant_file",
            "gross.split-case.json",
            "plant_file.*cycle",
        ),
        ("cases/gross.split-case.json", None, "plant", {}, "unexpected fields plant"),
        (
            "cases/gross.split-case.json",
            None,
            "finance_file",
            "../plants/ccgt.plant.json",
            "finance_file.*plant",
        ),
        (
            "scenarios/gross.scenario.json",
            None,
            "market",
            "unbound",
            "market.*unknown ID",
        ),
        (
            "scenarios/gross.scenario.json",
            "scenario",
            "market_data_csv",
            "other.csv",
            "scenario.*market_data_csv",
        ),
        (
            "scenarios/gross.scenario.json",
            "scenario",
            "fuel_price_gbp_per_mwh",
            1,
            "fuel_price_gbp_per_mwh.*JSON and CSV",
        ),
        (
            "scenarios/gross.scenario.json",
            "revenue_sources",
            "unbound",
            "no.csv",
            "revenue_sources.*unknown receipt IDs",
        ),
        (
            "scenarios/gross.scenario.json",
            "revenue_sources",
            "merchant",
            "../curves/services.csv",
            "revenue_sources.merchant",
        ),
        (
            "scenarios/gross.scenario.json",
            "revenue_sources",
            "merchant",
            "../curves/missing.csv",
            "revenue_sources.merchant.*missing.csv",
        ),
        (
            "receipts/capacity.receipt.json",
            None,
            "id",
            "merchant",
            "id.*receipt_files.capacity",
        ),
        (
            "receipts/capacity.receipt.json",
            "terms",
            "price_per_kw_year",
            42,
            "terms.*price_per_kw_year",
        ),
        (
            "finance/gbp.finance.json",
            "financial",
            "discount_rate",
            0.2,
            "financial.discount_rate.*use_common",
        ),
        (
            "finance/gbp.finance.json",
            "financial",
            "price_basis_overrides",
            {"capital_cost_gbp": "nominal"},
            "financial.price_basis_overrides.*capital_cost",
        ),
        (
            "finance/gbp.finance.json",
            "financial",
            "price_basis_overrides",
            {"fuel_price_gbp_per_mwh": "real"},
            "price_basis_overrides for fuel.*conflicts",
        ),
    ],
)
def test_split_conflicts_include_declaring_file(
    source, file, section, field, value, diagnostic
):
    target = source / file
    contents = _json(target)
    (contents if section is None else contents[section])[field] = value
    _write(target, contents)
    with pytest.raises(ValueError, match=diagnostic) as exc:
        capture_replay(source / "cases/gross.split-case.json", portfolio=True)
    assert target.name in str(exc.value)


def test_split_duplicate_nested_keys(source):
    target = source / "receipts/capacity.receipt.json"
    text = target.read_text()
    target.write_text(
        text.replace('"kind": "capacity"', '"kind": "capacity", "kind": "energy"')
    )
    with pytest.raises(
        ValueError, match="capacity.receipt.json.*Repeated JSON key: 'kind'"
    ):
        load_case(source / "cases/gross.split-case.json")


def test_split_alternative_and_finance_override_ownership(source):
    base = source / "cases/gross.split-case.json"
    manifest = _json(base)
    del manifest["receipt_files"]
    _write(base, manifest)
    scenario_path = source / "scenarios/gross.scenario.json"
    scenario = _json(scenario_path)
    del scenario["revenue_sources"]
    _write(scenario_path, scenario)
    scenario["scenario"]["load_factor"] = 0.35
    _write(scenario_path.with_name("other.scenario.json"), scenario)
    manifest["scenario_file"] = "../scenarios/other.scenario.json"
    alternative = _write(base.with_name("other.split-case.json"), manifest)
    result = compare_measures(base, compare=alternative, measures=("lcoe",))
    (change,) = result["assumptions_changed"]
    assert change["field"] == "member.scenario.load_factor"
    assert Path(change["base_source"]).name == "gross.scenario.json"
    assert Path(change["alternative_source"]).name == "other.scenario.json"

    for change, message in [
        ({"discount_rate": 0.5}, "discount_rate.*use_common_discount_rate"),
        (
            {"price_basis_overrides": {"capital_cost_gbp": "real"}},
            "price_basis_overrides.*capital_cost",
        ),
    ]:
        patch = _write(
            Path("bad.override.json"), {"cases": {"ccgt": {"financial": change}}}
        )
        with pytest.raises(ValueError, match=f"bad.override.json.*{message}"):
            compare_measures(base, overrides=patch, measures=("lcoe",))


def test_scenario_at_a_different_depth_resolves_its_own_csvs(source):
    split = source / "cases/gross.split-case.json"
    manifest = _json(split)
    scenario_file = split.parent / manifest["scenario_file"]
    nested = scenario_file.parent / "nested"
    nested.mkdir()
    scenario = _json(scenario_file)
    for field in ("markets", "revenue_sources"):
        scenario[field] = {key: f"../{value}" for key, value in scenario[field].items()}
    _write(nested / scenario_file.name, scenario)
    manifest["scenario_file"] = f"../scenarios/nested/{scenario_file.name}"
    _write(split, manifest)
    assert not (split.parent / scenario["markets"]["central"]).exists()
    inputs, saved = capture_replay(split, portfolio=True, include_dcf=True)
    assert inputs.entries["ccgt"].case.scenario.fuel_price_gbp_per_mwh == {2027: 25}
    source.rename(source.with_name("moved"))
    Path("nested-replay.json").write_text(saved, encoding="utf-8")
    assert load_replay("nested-replay.json").entries == inputs.entries
