"""Reconcile dated capacity quotes with an independent cash-by-date calculation."""

import json
from dataclasses import replace
from datetime import date
from decimal import Decimal as D
from pathlib import Path
from shutil import copytree

import pandas as pd
import pytest
from click.testing import CliRunner

from lconrg import (
    DatedCapacityQuote,
    calculate_measure,
    calculate_portfolio,
    load_portfolio,
    load_replay,
)
from lconrg.cli import main

SAMPLE = Path(__file__).resolve().parents[1] / "samples/portfolio/dated-capacity"
QUOTE = {
    "measure": "capacity-break-even",
    "target": "contract",
    "start_year": 2028,
    "term_years": 2,
}
NPV = {"measure": "project-npv"}
CAPACITY_YEARS = ["2027", "2028", "2029", "2030"]


@pytest.fixture
def manifest(tmp_path):
    return copytree(SAMPLE, tmp_path / "inputs") / "portfolio.json"


def _edit(path, edit):
    raw = json.loads(path.read_text())
    member = raw["cases"]["synthetic"]
    edit(raw["financial"], member, member["annual_receipts"]["streams"]["contract"])
    path.write_text(json.dumps(raw))


def _reference(index, capex=1000):
    origin = date(2027, 12, 31)
    # Cash by settlement date after stripping only service years 2028/29.
    retained = {
        date(2027, 12, 31): (-capex, 110),
        date(2028, 12, 31): (90, 130),
        date(2029, 1, 31): (40 + 30, 140),
        date(2029, 12, 31): (50, 150),
        date(2030, 12, 31): (60, 160),
    }
    discounts = {
        day: D(100) / cpi / D("1.1") ** (D((day - origin).days) / D("365.25"))
        for day, (_, cpi) in retained.items()
    }
    retained_pv = sum(cash * discounts[day] for day, (cash, _) in retained.items())
    days = [date(2029, 1, 31), date(2030, 12, 31)]
    units = [
        D(quantity) * factor for quantity, factor in zip((50, 80), index, strict=True)
    ]
    weight = sum(vol * discounts[day] for vol, day in zip(units, days, strict=True))
    return retained_pv, weight, units, days, discounts, retained


@pytest.mark.parametrize(
    ("basis", "index"),
    [("flat", (D(1), D(1))), ("indexed", (D("1.2"), D("1.35")))],
)
@pytest.mark.parametrize("explicit", [False, True])
def test_quote_and_public_reinsertion(manifest, basis, index, explicit):
    if explicit:

        def edit(_, _member, terms):
            for field in ("contracted_mw", "eligibility_factor", "paid_year_fraction"):
                del terms[field]
            terms["billed_kw"] = dict(
                zip(CAPACITY_YEARS, (40, 50, 80, 60), strict=True)
            )

        _edit(manifest, edit)

    raw = manifest.read_bytes()
    entries = load_portfolio(manifest)
    before = calculate_measure(entries, **NPV)
    result = calculate_measure(entries, **QUOTE, quote_basis=basis)
    quote = result.quote
    assert isinstance(quote, DatedCapacityQuote)
    assert quote.index_reference_year == (2027 if basis == "indexed" else None)
    assert quote.reporting_price_date == "2026-12"
    assert quote.valuation_date == "2027-12-31"
    assert quote.quote_cash_flow_basis == "nominal"
    pv, weight, units, days, discounts, retained = _reference(index)
    assert quote.retained_npv == pytest.approx(float(pv), abs=1e-10, rel=0)
    assert quote.discounted_kw_years == pytest.approx(float(weight), abs=1e-12, rel=0)
    assert quote.rate_per_kw_year == pytest.approx(
        float(-pv / weight), abs=1e-12, rel=0
    )
    assert abs(quote.repriced_npv) <= quote.npv_tolerance
    assert quote.npv_tolerance == 1e-7

    rows = quote.settlements
    assert [row.service_year for row in rows] == [2027, 2028, 2029, 2030]
    assert [row.eligible for row in rows] == [False, True, True, False]
    assert [row.in_window for row in rows] == [False, True, True, False]
    assert [row.settlement_date for row in rows] == [
        days[0].isoformat(),
        days[0].isoformat(),
        days[1].isoformat(),
        days[1].isoformat(),
    ]
    assert [row.billed_kw_years for row in rows] == pytest.approx([40, 50, 80, 60])
    assert [row.forecast_cash for row in rows] == [40, 400, 640, 60]
    assert [row.retained_forecast_cash for row in rows] == [40, 0, 0, 60]
    assert [row.quote_multiplier for row in rows[1:3]] == list(map(float, index))

    # Reinsert the full returned quote into the original input, independently
    # reassemble by settlement date, then compare with the ordinary NPV route.
    payments = {}
    for row, volume, day in zip(rows[1:3], units, days, strict=True):
        payment = D.from_float(quote.rate_per_kw_year) * volume
        payments[row.service_year] = float(payment)
        assert row.replacement_cash == pytest.approx(float(payment), abs=1e-10, rel=0)
        assert row.replacement_pv == pytest.approx(float(payment * discounts[day]))
        assert row.reporting_discount_factor == pytest.approx(float(discounts[day]))
        assert row.nominal_discount_factor == pytest.approx(
            float(discounts[day] * D("1.1"))
        )
        cash, cpi = retained[day]
        retained[day] = (cash + payment, cpi)
    assert abs(sum(cash * discounts[day] for day, (cash, _) in retained.items())) < D(
        "1e-10"
    )
    entry = entries["synthetic"]
    source = entry.revenue_schedules[0]
    repriced = replace(
        entry, revenue_schedules=(replace(source, values=source.values | payments),)
    )
    actual = calculate_measure({"synthetic": repriced}, **NPV)
    assert abs(actual.npv) < 1e-10
    for column in ("capex", "operating_costs", "residual_value", "generation_mwh"):
        pd.testing.assert_series_equal(
            result.repriced.annual_cashflows[column],
            result.base.annual_cashflows[column],
        )

    assert manifest.read_bytes() == raw
    assert calculate_measure(entries, **NPV).to_dict() == before.to_dict()
    assert result.base.npv == before.npv
    assert result.receipts == before.receipts
    portfolio = calculate_portfolio(entries, include_dcf=True)["synthetic"]
    assert portfolio.dcf.npv == before.npv
    assert portfolio.receipts["other_capacity"]["cash"] == {"2028": 30}
    assert result.base.annual_cashflows.payment_date.is_monotonic_increasing
    assert result.base.annual_cashflows.groupby("payment_date").revenue.sum()[
        ["2029-01-31", "2030-12-31"]
    ].tolist() == [470, 700]


def test_zero_quantity_preserves_forecast_and_negative_price(manifest):
    def edit(_, member, terms):
        terms["paid_year_fraction"]["2028"] = 0
        member["plant"]["capital_cost_gbp"]["2027"] = 100

    _edit(manifest, edit)
    result = calculate_measure(manifest, **QUOTE)
    held = result.quote.settlements[1]
    assert held.in_window and not held.eligible
    assert held.billed_kw_years == 0
    assert held.retained_forecast_cash == 400
    assert held.replacement_cash == 0
    assert result.quote.rate_per_kw_year < 0
    assert abs(result.quote.repriced_npv) <= result.quote.npv_tolerance
    _edit(
        manifest, lambda _, _m, terms: terms["paid_year_fraction"].update({"2029": 0})
    )
    with pytest.raises(ValueError, match="Discounted billed capacity must be positive"):
        calculate_measure(manifest, **QUOTE)


@pytest.mark.parametrize(
    ("edit", "match"),
    [
        (
            lambda _, _m, t: [
                t.pop(k)
                for k in (
                    "contracted_mw",
                    "eligibility_factor",
                    "paid_year_fraction",
                    "indexation",
                )
            ],
            "requires billed kW-years",
        ),
        (
            lambda _, _m, t: t.update(contracted_mw="plant"),
            "explicit billed quantities",
        ),
        (lambda _, _m, t: t.pop("indexation"), "require indexation"),
        (lambda _, _m, t: t["indexation"]["multipliers"].pop("2028"), "missing: .2028"),
        (
            lambda _, _m, t: t["indexation"]["multipliers"].update({"2028": 0}),
            "must be positive",
        ),
        (
            lambda _, _m, t: t["settlement_dates"].update({"2028": "2029-02-30"}),
            "valid date",
        ),
        (
            lambda f, m, _t: (
                f.pop("dated"),
                f.update(discount_rate_basis="nominal", reporting_price_base_year=2027),
                m["shared_annual_costs"].clear(),
            ),
            "requires dated project DCF",
        ),
    ],
)
def test_invalid_dated_terms(manifest, edit, match):
    _edit(manifest, edit)
    with pytest.raises(ValueError, match=match):
        calculate_measure(manifest, **QUOTE, quote_basis="indexed")


def test_missing_cpi_for_delayed_settlement_fails(manifest):
    def edit(finance, _member, terms):
        finance["dated"]["inflation_forecast"] = {"2030": 0}
        terms["settlement_dates"]["2028"] = "2031-01-31"

    _edit(manifest, edit)
    with pytest.raises(ValueError, match="forecast does not cover 2031"):
        calculate_measure(manifest, **QUOTE)


def test_named_target_required_when_ambiguous(manifest):
    with pytest.raises(ValueError, match="Select one named capacity stream"):
        calculate_measure(manifest, **(QUOTE | {"target": None}))
    with pytest.raises(ValueError, match="Unknown capacity stream"):
        calculate_measure(manifest, **(QUOTE | {"target": "energy"}))


def test_real_source_forecast_uses_settlement_cpi_once(manifest):
    forecast = manifest.with_name("forecast.csv")
    forecast.write_text(
        forecast.read_text()
        .replace("price_base_year", "price_base_date")
        .replace("nominal,,", "real,2026-12,")
    )
    result = calculate_measure(manifest, **QUOTE, quote_basis="indexed")
    price = result.receipts["contract"]["price_source"]
    assert price["applied_multipliers"] == {
        "2027": 1.4,
        "2028": 1.4,
        "2029": 1.6,
        "2030": 1.6,
    }
    assert price["payment_months"]["2028"] == "2029-01"
    assert result.quote.settlements[1].forecast_cash == pytest.approx(560)
    assert result.quote.settlements[1].quote_multiplier == 1.2
    assert abs(result.quote.repriced_npv) <= result.quote.npv_tolerance


def test_default_dated_settlement_matches_equivalent_annual_control(manifest):
    raw = json.loads(manifest.read_text())
    member = raw["cases"]["synthetic"]
    terms = member["annual_receipts"]["streams"]["contract"]
    member["annual_receipts"]["streams"] = {"contract": terms}
    terms.pop("settlement_dates")
    terms.pop("indexation")
    terms["paid_year_fraction"] = {"2028": 0.5}
    member["plant"].pop("residual_value_gbp")
    raw["financial"].update(discount_rate_basis="nominal", discount_rate=0.1)
    manifest.with_name("forecast.csv").write_text(
        "year,price_basis,price_base_year,contract_gbp\n2028,nominal,,400\n"
    )
    manifest.write_text(json.dumps(raw))
    options = QUOTE | {"term_years": 1}
    dated = calculate_measure(manifest, **options)
    assert dated.quote.settlements[0].settlement_date == "2028-12-31"
    days = (date(2028, 12, 31) - date(2027, 12, 31)).days
    expected = (1000 * 1.1 ** (days / 365.25) + 10) / 50
    assert dated.quote.rate_per_kw_year == pytest.approx(expected, abs=1e-12, rel=0)
    # An annual period with the same accumulation factor as the 366 elapsed days.
    raw["financial"].pop("dated")
    raw["financial"].update(
        discount_rate=1.1 ** (days / 365.25) - 1, reporting_price_base_year=2027
    )
    member["shared_annual_costs"].clear()
    manifest.write_text(json.dumps(raw))
    annual = calculate_measure(manifest, **options)
    assert annual.npv == pytest.approx(dated.npv, abs=1e-10, rel=0)
    assert annual.quote.rate_per_kw_year == pytest.approx(dated.quote.rate_per_kw_year)


def test_cli_api_and_offline_replay(manifest):
    replay = manifest.parent.parent / "saved.json"
    options = QUOTE | {"quote_basis": "indexed"}
    args = [
        item
        for key, value in options.items()
        for item in ("--" + key.replace("_", "-"), str(value))
    ]
    runner = CliRunner()
    result = runner.invoke(
        main,
        ["portfolio", str(manifest), *args, "--replay-manifest", str(replay), "--json"],
    )
    assert result.exit_code == 0, result.output
    expected = calculate_measure(manifest, **options).to_dict()
    assert json.loads(result.output) == expected
    manifest.parent.rename(manifest.parent.with_name("moved"))
    assert load_replay(replay).measure.to_dict() == expected
    replayed = runner.invoke(main, ["replay", str(replay), "--json"])
    assert replayed.exit_code == 0, replayed.output
    assert replayed.output == result.output
