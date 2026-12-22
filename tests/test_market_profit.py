"""Reconcile full-scope net market profit against a gross CCGT control."""

import json
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from shutil import copytree

import pandas as pd
import pytest
from click.testing import CliRunner

from lconrg import (
    RevenueSchedule,
    calculate_measure,
    calculate_portfolio,
    capture_replay,
    load_portfolio,
    load_replay,
)
from lconrg.cli import main

SAMPLE = Path(__file__).resolve().parents[1] / "samples/portfolio/market-profit"
NPV = {"measure": "project-npv"}
QUOTE = {
    "measure": "capacity-break-even",
    "target": "cm_contract",
    "start_year": 2028,
    "term_years": 1,
}
PENNY = {"abs": 0.005, "rel": 0}


@pytest.fixture
def manifest(tmp_path):
    return copytree(SAMPLE, tmp_path / "inputs") / "project.json"


def _edit(path, edit):
    data = json.loads(path.read_text())
    edit(data["cases"]["ccgt"])
    path.write_text(json.dumps(data))


def _load(path):
    return load_portfolio(path)["ccgt"]


def _measure(entry, options=NPV):
    return calculate_measure({"ccgt": entry}, **options)


def _portfolio(entry):
    return calculate_portfolio({"ccgt": entry}, include_dcf=True)["ccgt"]


def _gross(entry, price=80):
    block = entry.annual_receipts
    streams = {
        name: terms
        for name, terms in block["streams"].items()
        if name != "market_profit"
    }
    streams["merchant"] = {"kind": "energy"}
    schedules = tuple(s for s in entry.revenue_schedules if s.stream != "market_profit")
    gross = RevenueSchedule(
        stream="merchant",
        unit="per_mwh",
        values=price,
        currency="GBP",
        price_basis="nominal",
    )
    return replace(
        entry,
        annual_receipts={**block, "streams": streams},
        revenue_schedules=(*schedules, gross),
    )


def _profit(entry, **changes):
    return replace(
        entry,
        revenue_schedules=tuple(
            replace(s, **changes) if s.stream == "market_profit" else s
            for s in entry.revenue_schedules
        ),
    )


def _npv_reference(annual_cash, *, days=None):
    term = Decimal(1) if days is None else Decimal(days) / Decimal("365.25")
    return float(Decimal(annual_cash) / Decimal("1.10") ** term - 3_000_000)


def _annual_case(member):
    del member["financial"]["dated"]
    member["financial"]["reporting_price_base_year"] = 2027
    member["financial"]["inflation_rate"] = 0
    member["shared_annual_costs"] = {}
    member["scenario"]["hours_in_year"] = 1000
    member["plant"]["fixed_opex_gbp"] = 400_000


@pytest.mark.parametrize(
    ("filename", "value", "quantity"),
    [
        ("margin-amount.csv", 2_000_000, None),
        ("margin-energy.csv", 20, 100_000),
        ("margin-installed.csv", 20_000, 100),
        ("single-file.csv", 20, 100_000),
    ],
)
def test_dated_gross_and_net_reconcile_with_csv_and_direct_profiles(
    manifest, filename, value, quantity
):
    _edit(
        manifest,
        lambda member: member.update(
            revenue_data_csv=filename
            if filename == "single-file.csv"
            else [filename, "services.csv"]
        ),
    )
    entry = _load(manifest)
    result = _measure(entry)
    audit = result.receipts["market_profit"]
    assert audit["cash"] == {"2028": 2_000_000}
    netting = audit["market_profit"]
    assert netting["scope"] == "all_modelled_merchant_energy"
    assert netting["billing_quantity"] == (
        None if quantity is None else {"2028": quantity}
    )
    assert netting["operating_year_fraction"] == {"2028": 0.5}
    assert netting["net_mwh"] == {"2028": 100_000}
    assert netting["installed_mw"] == 200
    assert netting["avoided_double_counting"] == {
        "fuel": {"2028": 5_000_000},
        "carbon_emissions": {"2028": 1_000_000},
    }
    for direct in (value, {2028: value}, pd.Series({2028: value})):
        direct_result = _measure(_profit(entry, values=direct, source="Python"))
        source = direct_result.receipts["market_profit"].pop("source")
        assert source == "Python"
        assert direct_result.receipts["market_profit"] == {
            k: v for k, v in audit.items() if k != "source"
        }
        pd.testing.assert_frame_equal(
            result.base.annual_cashflows, direct_result.base.annual_cashflows
        )

    gross, net = _portfolio(_gross(entry)), _portfolio(entry)
    assert result.npv == pytest.approx(_npv_reference(3_000_000, days=366), **PENNY)
    assert gross.dcf.npv == pytest.approx(result.npv, **PENNY)
    assert net.dcf.npv == result.npv
    assert net.receipts == result.receipts
    assert net.dcf.annual_cashflows["revenue"].tolist() == [0, 3_500_000]
    assert net.dcf.annual_cashflows["operating_costs"].tolist() == [0, 500_000]
    assert net.dcf.annual_cashflows["capex"].tolist() == [3_000_000, 0]
    assert result.receipts["cm_contract"]["billed_kw"] == {"2028": 50_000}
    assert result.receipts["cm_contract"]["cash"] == {"2028": 1_000_000}
    pd.testing.assert_frame_equal(
        net.result.annual_cashflows, gross.result.annual_cashflows
    )
    pd.testing.assert_frame_equal(
        net.normalized_project_costs, gross.normalized_project_costs
    )
    # The dispatch cost numerator still includes fuel, emissions and variable O&M.
    dispatch = net.result.annual_cashflows.loc[2028]
    assert (
        dispatch.fuel_gbp + dispatch.carbon_emissions_gbp + dispatch.variable_opex_gbp
    ) / dispatch.generation_mwh == pytest.approx(61)
    gross_quote = _measure(_gross(entry), QUOTE)
    net_quote = _measure(entry, QUOTE)
    assert gross_quote.quote.rate_per_kw_year == pytest.approx(26.01291804406069)
    assert net_quote.quote.rate_per_kw_year == gross_quote.quote.rate_per_kw_year
    assert abs(net_quote.quote.repriced_npv) <= net_quote.quote.npv_tolerance
    assert net_quote.receipts["market_profit"] == audit
    assert net_quote.repriced.annual_cashflows["operating_costs"].tolist() == [
        0,
        500_000,
    ]


@pytest.mark.parametrize(
    ("unit", "values"),
    [
        ("cash", 2_000_000),
        ("per_mwh", 20),
        ("per_installed_mw_year", 20_000),
    ],
)
def test_annual_quote_matches_gross_and_full_precision_repricing(
    manifest, unit, values
):
    _edit(manifest, _annual_case)
    entry = _load(manifest)
    plant = replace(entry.case.plant, capacity_mw=100)
    scenario = replace(entry.case.scenario, hours_in_year=2000)
    annual = replace(entry, case=replace(entry.case, plant=plant, scenario=scenario))
    annual.annual_receipts["streams"]["cm_contract"].update(
        contracted_mw=100,
        eligibility_factor=1,
    )
    net = _profit(annual, unit=unit, values=values)
    assert _measure(net).receipts["market_profit"]["cash"] == {"2028": 2_000_000}
    gross = _measure(_gross(annual), QUOTE)
    result = _measure(net, QUOTE)
    assert gross.npv == result.npv == pytest.approx(_npv_reference(3_000_000), **PENNY)
    assert _portfolio(net).dcf.npv == result.npv
    assert gross.quote.billed_kw == result.quote.billed_kw
    assert gross.quote.rate_per_kw_year == pytest.approx(
        result.quote.rate_per_kw_year, abs=1e-9, rel=0
    )
    assert gross.quote.repriced_npv == pytest.approx(0, **PENNY)
    assert result.quote.rate_per_kw_year == pytest.approx(26, abs=1e-9, rel=0)
    assert result.quote.repriced_npv == pytest.approx(0, **PENNY)
    strike = result.quote.rate_per_kw_year
    repriced = replace(
        net,
        revenue_schedules=tuple(
            replace(s, values=strike) if s.stream == "cm_contract" else s
            for s in net.revenue_schedules
        ),
    )
    assert _measure(repriced).npv == pytest.approx(0, **PENNY)


@pytest.mark.parametrize(
    ("load", "generation", "by_volume"),
    [
        (0.4, 80_000, 1_600_000),
        (0, 0, 0),
    ],
)
def test_generation_changes_only_per_mwh_margin(manifest, load, generation, by_volume):
    entry = _load(manifest)
    case = replace(entry.case, scenario=replace(entry.case.scenario, load_factor=load))
    changed = replace(entry, case=case)
    for unit, amount, expected in (
        ("cash", 2_000_000, 2_000_000),
        ("per_mwh", 20, by_volume),
        ("per_installed_mw_year", 20_000, 2_000_000),
    ):
        result = _measure(_profit(changed, unit=unit, values=amount))
        assert result.receipts["market_profit"]["cash"] == {"2028": expected}
        assert result.receipts["market_profit"]["market_profit"]["net_mwh"] == {
            "2028": generation
        }
        assert result.receipts["cm_contract"]["cash"] == {"2028": 1_000_000}
        assert (
            result.base.annual_cashflows.at[2028, "operating_costs"]
            == 400_000 + generation
        )


def test_independent_contract_billing_and_ccs_cost(manifest):
    entry = _load(manifest)
    case = replace(
        entry.case,
        plant=replace(entry.case.plant, carbon_capture_rate=0.5),
        scenario=replace(entry.case.scenario, co2_transport_storage_gbp_per_tonne=10),
    )
    entry.annual_receipts["streams"]["cm_contract"]["eligibility_factor"] = 0.5
    result = _measure(_profit(replace(entry, case=case), values=25_000))
    assert result.receipts["cm_contract"]["billed_kw"] == {"2028": 37_500}
    assert result.receipts["cm_contract"]["cash"] == {"2028": 750_000}
    margin = result.receipts["market_profit"]
    assert margin["cash"] == {"2028": 2_500_000}
    assert margin["market_profit"]["billing_quantity"] == {"2028": 100}
    assert margin["market_profit"]["avoided_double_counting"] == {
        "fuel": {"2028": 5_000_000},
        "carbon_emissions": {"2028": 500_000},
    }
    assert result.base.annual_cashflows.at[2028, "operating_costs"] == 700_000


@pytest.mark.parametrize(
    ("unit", "quantity"),
    [
        ("cash", 1),
        ("per_mwh", 100_000),
        ("per_installed_mw_year", 200),
    ],
)
@pytest.mark.parametrize("value", [0, -1_000_000])
def test_signed_margin_and_audit(manifest, unit, quantity, value):
    _edit(manifest, _annual_case)
    entry = _profit(_load(manifest), values=value / quantity, unit=unit)
    result = _measure(entry, QUOTE)
    assert result.receipts["market_profit"]["cash"] == {"2028": value}
    assert result.npv == pytest.approx(_npv_reference(1_000_000 + value), **PENNY)
    assert result.quote.rate_per_kw_year == pytest.approx((3_300_000 - value) / 50_000)


@pytest.mark.parametrize("case_layout", ["single", "multiple"])
@pytest.mark.parametrize(
    ("metadata", "base", "reason"),
    [
        ("price_base_date", "2027-12", "explicit_month"),
        ("price_base_date,price_base_year", "2027-12,2020", "explicit_month"),
        ("price_base_year", "2027", "year_to_december"),
        ("price_base_date,price_base_year", "2027-13,2027", None),
    ],
)
def test_price_date_parity_with_net_inputs(
    manifest, case_layout, metadata, base, reason
):
    multi = case_layout == "multiple"
    headers = "" if multi else ",ancillary_gbp,cm_contract_gbp_per_kw_year"
    values = "" if multi else ",500000,20"
    filename = "dated-net.csv"
    refs = [filename, "services.csv"] if multi else filename
    _edit(manifest, lambda member: member.update(revenue_data_csv=refs))
    (manifest.parent / filename).write_text(
        f"year,price_basis,{metadata},market_profit_gbp{headers}\n"
        f"2028,real,{base},2000000{values}\n"
    )
    if reason is None:
        with pytest.raises(ValueError, match="price_base_date"):
            _load(manifest)
        return
    result = _measure(_load(manifest))
    price = result.receipts["market_profit"]["price_source"]
    assert price["reason"] == reason
    assert price["effective_price_base_month"] == "2027-12"
    assert price["ignored_legacy_years"] == ([2020] if "," in base else [])
    assert price["base_cpi_source"] == "actual"
    assert price["payment_cpi_source"] == {"2028": "forecast"}
    assert result.npv == pytest.approx(_npv_reference(3_000_000, days=366), **PENNY)


def test_real_margin_normalizes_before_dcf_and_audits_normalized_costs(manifest):
    entry = _load(manifest)
    dated = entry.case.financial.dated | {"inflation_forecast": 0.02}
    case = replace(entry.case, financial=replace(entry.case.financial, dated=dated))
    entry = _profit(
        replace(entry, case=case),
        unit="per_mwh",
        values=20,
        price_basis="real",
        price_base_date="2027-11",
    )
    result = _measure(entry)
    assert result.receipts["market_profit"]["cash"]["2028"] == pytest.approx(
        2_000_000 * 102 / 98, **PENNY
    )
    assert result.receipts["market_profit"]["market_profit"][
        "avoided_double_counting"
    ] == {"fuel": {"2028": 5_000_000}, "carbon_emissions": {"2028": 1_000_000}}


def test_missing_years_extra_years_and_ambiguous_scope(manifest):
    entry = _load(manifest)
    longer = replace(entry.case, plant=replace(entry.case.plant, lifetime_years=2))
    with pytest.raises(ValueError, match="missing years.*2029"):
        _measure(replace(entry, case=longer))
    with pytest.raises(ValueError, match="extra years.*2027"):
        _measure(_profit(entry, values={2027: 1, 2028: 20_000}))
    entry.annual_receipts["streams"]["gross"] = {
        "kind": "energy",
        "source": "inline",
        "cash": {2028: 8_000_000},
    }
    with pytest.raises(ValueError, match="overlaps a gross energy"):
        _measure(entry)
    del entry.annual_receipts["streams"]["gross"]
    entry.annual_receipts["streams"]["market_profit"]["kind"] = "other"
    with pytest.raises(ValueError, match="requires kind 'market_profit'"):
        _measure(entry)
    entry.annual_receipts["streams"]["market_profit"]["kind"] = "market_profit"
    entry.annual_receipts["streams"]["market_profit"]["cash"] = {2028: 0}
    with pytest.raises(ValueError, match="appears in a schedule and inline"):
        _measure(entry)
    _edit(
        manifest, lambda member: member["revenue_data_csv"].append("margin-energy.csv")
    )
    with pytest.raises(ValueError, match="Duplicate revenue stream 'market_profit'"):
        _load(manifest)
    (manifest.parent / "two-forms.csv").write_text(
        "year,price_basis,price_base_year,market_profit_gbp,market_profit_gbp_per_mwh\n"
        "2028,nominal,,2000000,20\n"
    )
    _edit(manifest, lambda member: member.update(revenue_data_csv="two-forms.csv"))
    with pytest.raises(ValueError, match="exactly one heading"):
        _load(manifest)


def test_reject_non_gbp_and_independent_costs(manifest):
    _edit(manifest, _annual_case)
    entry = _load(manifest)
    with pytest.raises(ValueError, match="Market profit requires GBP"):
        _profit(entry, currency="EUR")
    with pytest.raises(ValueError, match="Market profit requires shared plant costs"):
        _measure(replace(entry, shared_annual_costs=None))


@pytest.mark.parametrize("dated", [False, True])
def test_net_market_profit_cli_replay_after_sources_move(manifest, dated):
    if not dated:
        _edit(manifest, _annual_case)
    result = CliRunner().invoke(
        main,
        [
            "portfolio",
            str(manifest),
            "--measure",
            "project-npv",
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    inputs, snapshot = capture_replay(manifest, portfolio=True, measure_request=NPV)
    assert inputs.measure.to_dict() == json.loads(result.output)
    replay = manifest.parent.parent / "replay.json"
    replay.write_text(snapshot)
    manifest.parent.rename(manifest.parent.with_name("moved"))
    assert load_replay(replay).measure.to_dict() == inputs.measure.to_dict()
    replay_result = CliRunner().invoke(main, ["replay", str(replay), "--json"])
    assert replay_result.exit_code == 0, replay_result.output
    assert replay_result.output == result.output


@pytest.mark.parametrize(
    ("heading", "unit", "quantity"),
    [
        ("market_profit_gbp", "cash", 1),
        ("market_profit_gbp_per_mwh", "per_mwh", 100_000),
        ("market_profit_gbp_per_installed_mw_year", "per_installed_mw_year", 100),
    ],
)
@pytest.mark.parametrize("basis", ["real", "nominal"])
@pytest.mark.parametrize("amount", [0, -1_000_000])
def test_signed_csv_and_direct_basis_parity(
    manifest, heading, unit, quantity, basis, amount
):
    date = "2027-11" if basis == "real" else None
    unit_value = amount / quantity
    (manifest.parent / "signed.csv").write_text(
        f"year,price_basis,price_base_date,{heading}\n"
        f"2028,{basis},{date or ''},{unit_value}\n"
    )
    _edit(
        manifest,
        lambda member: member.update(revenue_data_csv=["signed.csv", "services.csv"]),
    )
    entry = _load(manifest)
    csv = _measure(entry)
    direct = _measure(
        _profit(
            entry,
            unit=unit,
            values=unit_value,
            price_basis=basis,
            price_base_date=date,
            source="Python",
        )
    )
    left, right = csv.to_dict(), direct.to_dict()
    assert left["receipts"]["market_profit"].pop("source") != "Python"
    assert right["receipts"]["market_profit"].pop("source") == "Python"
    assert left == right
    expected = amount * 100 / 98 if basis == "real" else amount
    assert csv.receipts["market_profit"]["cash"]["2028"] == pytest.approx(
        expected, **PENNY
    )
