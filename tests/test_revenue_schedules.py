"""Reconcile gross project receipts independently of the valuation engine."""

import json
from dataclasses import replace
from decimal import Decimal as D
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
    compare_measures,
    load_portfolio,
    load_replay,
    load_revenue_schedules,
)
from lconrg.cli import main

SAMPLE = Path(__file__).resolve().parents[1] / "samples/portfolio/gross-revenue"
QUOTE = {
    "measure": "capacity-break-even",
    "target": "cm_contract",
    "start_year": 2027,
    "term_years": 1,
}
PENNY = {"abs": 0.005, "rel": 0}


@pytest.fixture
def manifest(tmp_path):
    return copytree(SAMPLE, tmp_path / "relative") / "project.json"


def _edit(path, edit):
    raw = json.loads(path.read_text())
    edit(raw["cases"]["ccgt"])
    path.write_text(json.dumps(raw))
    return path


def _entry(path):
    return load_portfolio(path)["ccgt"]


def _project(entry, **options):
    return calculate_measure({"ccgt": entry}, **(options or QUOTE))


def _portfolio(entry):
    return calculate_portfolio({"ccgt": entry}, include_dcf=True)["ccgt"]


def _nominal_npv(energy, *, dated=False):
    """Independent two-year reference using plant output and financial terms."""
    terms = [D(365) / D("365.25"), D(731) / D("365.25")] if dated else [1, 2]
    cash = []
    for offset, other in ((1, D(1_520_000)), (2, D(750_000))):
        cash.append(100_000 * D(energy) * D("1.02") ** offset + other - 4_000_000)
    return float(
        -10_000_000
        + sum(
            amount / D("1.10") ** term for amount, term in zip(cash, terms, strict=True)
        )
    )


def test_shared_and_independent_files_match_direct_and_control(manifest):
    entry = _entry(manifest)
    scalar = replace(
        entry,
        revenue_schedules=(
            RevenueSchedule(
                stream="merchant_power",
                currency="GBP",
                unit="per_mwh",
                price_basis="real",
                price_base_year=2026,
                values=80,
            ),
            RevenueSchedule(
                stream="ancillary",
                currency="GBP",
                unit="cash",
                price_basis="nominal",
                values=pd.Series([500000, 500000], index=[2027, 2028]),
            ),
            RevenueSchedule(
                stream="cm_contract",
                currency="GBP",
                unit="per_kw_year",
                price_basis="real",
                price_base_year=2026,
                values=20,
            ),
            RevenueSchedule(
                stream="residual_capacity",
                currency="GBP",
                unit="cash",
                price_basis="nominal",
                values={2028: 250000},
            ),
        ),
    )
    mixed = _project(entry)
    direct = _project(scalar)
    assert direct.npv == mixed.npv == pytest.approx(_nominal_npv(80), **PENNY)
    assert [row["revenue"] for row in mixed.to_dict()["annual_cashflows"]] == [
        0,
        9_680_000,
        9_073_200,
    ]
    assert direct.quote == mixed.quote
    assert mixed.quote.rate_per_kw_year == pytest.approx(34.56, rel=0, abs=1e-9)
    assert mixed.quote.repriced_npv == pytest.approx(0, **PENNY)

    for name, audit in direct.receipts.items():
        assert {k: v for k, v in audit.items() if k != "source"} == {
            k: v for k, v in mixed.receipts[name].items() if k != "source"
        }
    assert _portfolio(entry).receipts == mixed.receipts
    assert _portfolio(entry).dcf.npv == mixed.npv

    _edit(manifest, lambda case: case.update(revenue_data_csv="single-file.csv"))
    single = _project(_entry(manifest))
    assert single.npv == pytest.approx(mixed.npv, **PENNY)
    assert single.receipts["cm_contract"]["cash"]["2027"] == pytest.approx(1_020_000)
    assert single.receipts["ancillary"]["price_source"]["applied_multipliers"] == {
        "2027": 1,
        "2028": 1,
    }


def test_swapping_merchant_curve_changes_only_receipts_and_dcf(manifest):
    entry = _entry(manifest)
    base = _portfolio(entry)
    _edit(
        manifest,
        lambda case: case["revenue_data_csv"].__setitem__(0, "merchant-downside.csv"),
    )
    downside = _entry(manifest)
    alternate = _portfolio(downside)
    pd.testing.assert_frame_equal(
        base.result.annual_cashflows, alternate.result.annual_cashflows
    )
    assert alternate.dcf.npv == pytest.approx(_nominal_npv(70), **PENNY)
    assert _project(downside).quote.rate_per_kw_year == pytest.approx(73.8763636364)
    assert {k: v for k, v in base.receipts.items() if k != "merchant_power"} == {
        k: v for k, v in alternate.receipts.items() if k != "merchant_power"
    }


def test_equivalent_cash_keeps_contract_identity_and_post_window_receipts(manifest):
    entry = _entry(manifest)
    base = _project(entry)
    cash = {
        "merchant_power": {2027: 8_000_000, 2028: 8_000_000},
        "cm_contract": {2027: 1_000_000},
    }
    schedules = tuple(
        replace(schedule, values=cash[schedule.stream], unit="cash")
        if schedule.stream in cash
        else schedule
        for schedule in entry.revenue_schedules
    )
    total = replace(entry, revenue_schedules=schedules)
    assert _project(total).quote == base.quote
    changed = replace(
        total,
        revenue_schedules=tuple(
            replace(
                schedule,
                values={2027: base.quote.rate_per_kw_year * 50_000, 2028: 100_000},
                price_basis="nominal",
                price_base_year=None,
            )
            if schedule.stream == "cm_contract"
            else schedule
            for schedule in schedules
        ),
    )
    same_contract_tail = _project(changed)
    assert same_contract_tail.receipts["cm_contract"]["cash"]["2028"] == 100_000
    assert same_contract_tail.quote.residual_cost_pv == pytest.approx(
        base.quote.residual_cost_pv - 100_000 / 1.10**2, **PENNY
    )
    strike = same_contract_tail.quote.rate_per_kw_year
    repriced = replace(
        changed,
        revenue_schedules=tuple(
            replace(schedule, values={2027: strike * 50_000, 2028: 100_000})
            if schedule.stream == "cm_contract"
            else schedule
            for schedule in changed.revenue_schedules
        ),
    )
    assert _project(repriced, measure="project-npv").npv == pytest.approx(0, **PENNY)
    with pytest.raises(ValueError, match="billed kW"):
        _project(total, **(QUOTE | {"target": "residual_capacity", "start_year": 2028}))


@pytest.mark.parametrize("load_factor", [0, 0.125, 0.25])
def test_generation_derating_and_paid_fraction_only_change_rate_receipts(
    manifest, load_factor
):
    def change(case):
        case["scenario"]["load_factor"] = load_factor
        target = case["annual_receipts"]["streams"]["cm_contract"]
        target.update(eligibility_factor=0.25, paid_year_fraction={"2027": 0.5})

    _edit(manifest, change)
    entry = _entry(manifest)
    rate = _project(entry)
    assert rate.receipts["cm_contract"]["billed_kw"] == {"2027": 12_500}
    assert rate.receipts["cm_contract"]["cash"]["2027"] == 255_000
    assert (
        rate.receipts["merchant_power"]["cash"]["2027"] == load_factor * 4 * 8_160_000
    )
    assert rate.receipts["ancillary"]["cash"]["2027"] == 500_000

    inline = entry.annual_receipts["streams"]
    inline["cm_contract"] |= {"price_per_kw_year": 20.4, "source": "inline forecast"}
    inline["merchant_power"] |= {
        "cash": {2027: 8_160_000, 2028: 8_323_200},
        "source": "inline forecast",
    }
    schedules = tuple(
        s
        for s in entry.revenue_schedules
        if s.stream not in {"merchant_power", "cm_contract"}
    )
    result = _project(replace(entry, revenue_schedules=schedules))
    assert result.receipts["merchant_power"]["cash"]["2027"] == 8_160_000
    assert result.receipts["ancillary"]["cash"]["2027"] == 500_000

    inline["cm_contract"].pop("price_per_kw_year")
    original_capacity = next(
        s for s in entry.revenue_schedules if s.stream == "cm_contract"
    )
    capacity_cash = replace(original_capacity, unit="cash", values=1_000_000)
    cash_result = _project(
        replace(entry, revenue_schedules=(*schedules, capacity_cash))
    )
    assert cash_result.receipts["cm_contract"]["billed_kw"] == {"2027": 12_500}
    assert cash_result.receipts["cm_contract"]["cash"]["2027"] == 1_020_000


def _dated(case):
    financial = case["financial"]
    del financial["inflation_rate"], financial["reporting_price_base_year"]
    financial["dated"] = {
        "valuation_date": "2026-12-31",
        "reporting_price_date": "2026-12",
        "year_end": "12-31",
        "inflation_actuals": {
            "source": "uk_cpi",
            "vintage": "synthetic-2026-12",
            "months": {"2026-11": 98, "2026-12": 100},
        },
        "inflation_forecast": 0.02,
    }
    case["dcf"]["base_year"] = 2026
    case["shared_annual_costs"]["dcf_valuation_date"] = "2026-12-31"


@pytest.mark.parametrize("many", [False, True])
@pytest.mark.parametrize(
    ("columns", "cells", "reason"),
    [
        ("price_base_date", "2026-12", "explicit_month"),
        ("price_base_date,price_base_year", "2026-12,2023", "explicit_month"),
        ("price_base_year", "2026", "year_to_december"),
        ("price_base_date,price_base_year", "2026-13,2026", None),
    ],
)
def test_revenue_date_precedence_and_invalid_date(
    manifest, many, columns, cells, reason
):
    _edit(manifest, _dated)
    if many:
        merchant = f"year,price_basis,{columns},merchant_power_gbp_per_mwh\n"
        merchant += f"2027,real,{cells},80\n2028,real,{cells},80\n"
    else:
        _edit(manifest, lambda case: case.update(revenue_data_csv="merchant.csv"))
        merchant = (
            f"year,price_basis,{columns},merchant_power_gbp_per_mwh,"
            "cm_contract_gbp_per_kw_year,ancillary_gbp,residual_capacity_gbp\n"
        )
        merchant += f"2027,real,{cells},80,20,490196.07843137253,\n"
        merchant += f"2028,real,{cells},80,,480584.39061899268,240292.19530949634\n"
    (manifest.parent / "merchant.csv").write_text(merchant)
    if reason is None:
        with pytest.raises(ValueError, match="price_base_date"):
            _entry(manifest)
        return
    entry = _entry(manifest)
    result = _project(entry, measure="project-npv")
    price = result.receipts["merchant_power"]["price_source"]
    assert price["reason"] == reason
    assert price["effective_price_base_month"] == "2026-12"
    assert price["price_base_year"] == 2026
    assert price["ignored_legacy_years"] == ([2023] if "," in cells else [])
    assert price["base_cpi_source"] == "actual"
    assert price["payment_cpi_source"] == {"2027": "forecast", "2028": "forecast"}
    assert price["payment_cpi"] == pytest.approx({"2027": 102, "2028": 104.04})
    assert result.npv == pytest.approx(_nominal_npv(80, dated=True), **PENNY)
    assert _portfolio(entry).dcf.npv == result.npv
    with pytest.raises(ValueError, match="explicit billed quantities or contracted MW"):
        _project(entry)


def test_cli_and_offline_replay_with_all_csv_files_moved(manifest):
    options = [
        "--measure",
        "capacity-break-even",
        "--target",
        "cm_contract",
        "--start-year",
        "2027",
        "--term-years",
        "1",
        "--json",
    ]
    result = CliRunner().invoke(main, ["portfolio", str(manifest), *options])
    assert result.exit_code == 0, result.output
    captured, document = capture_replay(manifest, portfolio=True, measure_request=QUOTE)
    assert json.loads(result.output) == captured.measure.to_dict()
    replay = manifest.parent.parent / "replay.json"
    replay.write_text(document)
    manifest.parent.rename(manifest.parent.with_name("moved"))
    assert load_replay(replay).measure.to_dict() == captured.measure.to_dict()
    restored = CliRunner().invoke(main, ["replay", str(replay), "--json"])
    assert restored.exit_code == 0, restored.output
    assert restored.output == result.output


@pytest.mark.parametrize(
    ("contents", "message"),
    [
        ("2027,real,2026,80\n2027,real,2026,81\n", "Duplicate year"),
        ("2027,real,2026,80\n2028,real,2025,81\n", "inconsistent"),
        ("2027,nominal,2026,80\n", "must be empty"),
        ("2027,real,2026,nan\n", "finite"),
    ],
)
def test_parser_errors(manifest, contents, message):
    source = manifest.parent / "market.csv"
    source.write_text(
        "year,price_basis,price_base_year,merchant_power_gbp_per_mwh\n" + contents
    )
    with pytest.raises(ValueError, match=message):
        load_revenue_schedules(source)


@pytest.mark.parametrize(
    ("headings", "message"),
    [
        ("merchant_power_gbp,merchant_power_gbp_per_mwh", "exactly one heading"),
        ("merchant_power_gbp,ancillary_eur", "one revenue currency"),
        ("other_gbp_per_unit,ancillary_gbp", "Unsupported revenue heading"),
        ("market_profit_gbp_per_kw_year,ancillary_gbp", "Market profit requires GBP"),
    ],
)
def test_ambiguous_or_unsupported_headings(manifest, headings, message):
    source = manifest.parent / "inputs.csv"
    source.write_text(
        f"year,price_basis,price_base_year,{headings}\n2027,real,2026,1,2\n"
    )
    with pytest.raises(ValueError, match=message):
        load_revenue_schedules(source)


def test_missing_year_conflicts_and_unsupported_billing(manifest):
    entry = _entry(manifest)
    energy, capacity, services, residual = entry.revenue_schedules
    with pytest.raises(ValueError, match="missing years.*2028"):
        _project(
            replace(
                entry,
                revenue_schedules=(
                    replace(energy, values={2027: 0}),
                    capacity,
                    services,
                    residual,
                ),
            )
        )
    with pytest.raises(ValueError, match="unsupported for kind 'ancillary'"):
        _project(
            replace(
                entry,
                revenue_schedules=(
                    energy,
                    capacity,
                    replace(services, unit="per_mwh"),
                    residual,
                ),
            )
        )
    with pytest.raises(ValueError, match="Duplicate revenue stream"):
        _project(replace(entry, revenue_schedules=(*entry.revenue_schedules, energy)))
    with pytest.raises(ValueError, match="duplicate year"):
        replace(energy, values=pd.Series([0, 1], index=[2027, 2027]))
    case = replace(
        entry.case, financial=replace(entry.case.financial, inflation_rate=None)
    )
    with pytest.raises(ValueError, match="requires a GBP annual inflation rate"):
        _project(replace(entry, case=case))
    _edit(manifest, lambda case: case["revenue_data_csv"].append("merchant.csv"))
    with pytest.raises(ValueError, match="Duplicate revenue stream"):
        _entry(manifest)
    _edit(
        manifest,
        lambda case: (
            case["revenue_data_csv"].pop(),
            case["annual_receipts"]["streams"]["merchant_power"].update(
                cash={"2027": 1}
            ),
        ),
    )
    with pytest.raises(ValueError, match="appears in a schedule and inline"):
        _entry(manifest)


def test_signed_values_and_refresh_scope(manifest):
    entry = _entry(manifest)
    energy, capacity, services, residual = entry.revenue_schedules
    adjusted = replace(
        entry,
        revenue_schedules=(
            replace(energy, values={2027: 0, 2028: -10}),
            capacity,
            replace(services, values=0),
            residual,
        ),
    )
    receipt = _project(adjusted).receipts
    assert receipt["merchant_power"]["cash"] == {"2027": 0, "2028": -1_040_400}
    assert receipt["ancillary"]["cash"] == {"2027": 0, "2028": 0}
    with pytest.raises(ValueError, match="not supported by refresh"):
        compare_measures(manifest, compare=manifest)


def test_extrapolated_cash_uses_full_amount_in_a_partial_operating_year(manifest):
    _edit(manifest, _dated)
    entry = _entry(manifest)
    finance = entry.case.financial
    case = replace(
        entry.case,
        financial=replace(
            finance, dated=finance.dated | {"first_operating_date": "2027-07-01"}
        ),
    )
    energy, capacity, ancillary, residual = entry.revenue_schedules
    energy = replace(energy, price_base_date="2026-11", price_base_year=2020)
    adjusted = replace(
        entry, case=case, revenue_schedules=(energy, capacity, ancillary, residual)
    )
    result = _project(adjusted, measure="project-npv")
    row = result.base.annual_cashflows.loc[2027]
    assert 0 < row.generation_mwh < 100_000
    price = result.receipts["merchant_power"]["price_source"]
    assert price["effective_price_base_month"] == "2026-11"
    assert price["ignored_legacy_years"] == [2020]
    assert price["applied_multipliers"]["2027"] == pytest.approx(102 / 98)
    assert result.receipts["merchant_power"]["cash"]["2027"] == pytest.approx(
        row.generation_mwh * 80 * 102 / 98, **PENNY
    )
    assert result.receipts["ancillary"]["cash"]["2027"] == 500_000
    assert result.receipts["cm_contract"]["cash"]["2027"] == pytest.approx(1_020_000)


def test_dated_missing_cpi_does_not_fall_back_to_annual(manifest):
    _edit(manifest, _dated)
    entry = _entry(manifest)
    energy, *others = entry.revenue_schedules
    adjusted = replace(
        entry, revenue_schedules=(replace(energy, price_base_date="2026-10"), *others)
    )
    with pytest.raises(ValueError, match="CPI actuals do not cover 2026-10"):
        _project(adjusted, measure="project-npv")


def test_annual_dcf_only_cash_works_without_a_plant_or_contract_denominator(tmp_path):
    path = tmp_path / "case.json"
    path.write_text(
        json.dumps(
            {
                "cases": {
                    "ccgt": {
                        "dcf": {
                            "currency": "EUR",
                            "base_year": 2026,
                            "discount_rate": 0,
                            "cash_flow_basis": "real",
                            "discount_rate_basis": "real",
                        },
                        "annual_receipts": {
                            "schema_version": 1,
                            "currency": "EUR",
                            "cash_flow_basis": "real",
                            "price_base_year": 2026,
                            "streams": {"other": {"kind": "other"}},
                        },
                        "revenue_data_csv": "other.csv",
                    }
                }
            }
        )
    )
    (tmp_path / "other.csv").write_text(
        "year,price_basis,price_base_year,other_eur\n2027,real,2026,100\n"
    )
    entry = _entry(path)
    assert _project(entry, measure="project-npv").npv == 100
    (schedule,) = entry.revenue_schedules
    with pytest.raises(ValueError, match="currency must match"):
        _project(
            replace(entry, revenue_schedules=(replace(schedule, currency="GBP"),)),
            measure="project-npv",
        )
