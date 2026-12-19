import csv
import math
from datetime import date, datetime
from pathlib import Path

import pytest

from lconrg import (
    CashflowDates,
    DiscountCurve,
    FxCurrencies,
    FxQuote,
    FxRates,
    InflationCurve,
    PaymentAmount,
    calculate_lcoe,
    discount_payment,
    load_case,
)

# Independent references and derivations are in docs/architecture/currency-curves.rst.
TOL = {"abs": 1e-12, "rel": 1e-12}
VALUATION = date(2031, 1, 15)
ACCRUAL = date(2031, 1, 31)
SETTLEMENT = date(2031, 2, 14)
DATES = CashflowDates(ACCRUAL, SETTLEMENT, VALUATION)
CURRENCIES = FxCurrencies("EUR", "GBP", "GBP")


@pytest.fixture
def fx():
    return FxRates(
        [
            FxQuote(ACCRUAL, "EUR", "GBP", 0.9),
            FxQuote(SETTLEMENT, "EUR", "GBP", 0.8),
        ]
    )


@pytest.fixture
def inflation():
    return {
        "EUR": InflationCurve(
            "EUR", "EUR sample", "2031-03", {"2031-01": 100, "2031-02": 110}
        ),
        "GBP": InflationCurve(
            "GBP", "GBP sample", "2031-03", {"2031-01": 100, "2031-02": 125}
        ),
    }


@pytest.mark.parametrize(
    "basis,rate,cash", [("real", 0.0, 70.4), ("nominal", 14.103299164274554, 88)]
)
@pytest.mark.parametrize("sign", [1, -1])
def test_same_pv_on_equivalent_real_and_nominal_hurdles(
    fx, inflation, basis, rate, cash, sign
):
    discount = DiscountCurve("GBP", basis, {VALUATION: rate})
    result = discount_payment(
        PaymentAmount(sign * 100, "real", "2031-01"),
        DATES,
        CURRENCIES,
        fx,
        discount,
        inflation=inflation,
    )
    already_nominal = discount_payment(
        PaymentAmount(sign * 110, "nominal"),
        DATES,
        CURRENCIES,
        fx,
        discount,
        inflation={"GBP": inflation["GBP"]},
    )

    assert result.nominal.on == SETTLEMENT
    assert result.nominal.transaction_amount == pytest.approx(sign * 110, **TOL)
    assert result.nominal.functional_amount == pytest.approx(sign * 88, **TOL)
    assert result.nominal.reporting_amount == pytest.approx(sign * 88, **TOL)
    assert result.discount_basis == basis
    assert result.discount_basis_amount == pytest.approx(sign * cash, **TOL)
    assert result.discount_factor == pytest.approx(70.4 / cash, **TOL)
    assert result.present_value == pytest.approx(sign * 70.4, **TOL)
    assert already_nominal.present_value == pytest.approx(result.present_value, **TOL)


def test_source_price_month_is_per_payment(fx, inflation):
    discount = DiscountCurve("GBP", "nominal", {VALUATION: 0})
    amounts = [
        discount_payment(
            PaymentAmount(100, "real", price_base),
            DATES,
            CURRENCIES,
            fx,
            discount,
            inflation=inflation,
        ).present_value
        for price_base in ("2031-01", "2031-02")
    ]
    assert amounts == pytest.approx([88, 80], **TOL)


def test_usd_report_and_nontrivial_functional_currency():
    currencies = FxCurrencies("EUR", "GBP", "USD")
    fx = FxRates(
        [
            FxQuote(SETTLEMENT, "EUR", "GBP", 0.8),
            FxQuote(SETTLEMENT, "GBP", "USD", 1.25),
            FxQuote(SETTLEMENT, "EUR", "USD", 1),
        ]
    )
    discount = DiscountCurve("USD", "nominal", {VALUATION: 0})
    result = discount_payment(
        PaymentAmount(100, "nominal"), DATES, currencies, fx, discount
    )
    assert result.nominal.functional_amount == pytest.approx(80, **TOL)
    assert result.present_value == pytest.approx(100, **TOL)


def test_leap_day_piecewise_hurdle_and_signed_prevaluation_cash():
    start, switch, end = date(2024, 2, 27), date(2024, 3, 1), date(2024, 3, 5)
    rates = {switch: -0.02, end: 10, start: 0.06}
    discount = DiscountCurve("GBP", "nominal", rates)
    rates.clear()
    for valuation, settlement, expected in [
        (start, end, -99.97425101559226),
        (end, start, -100.02575561621735),
        (switch, switch, -100),
        (start, switch, -100 * 1.06 ** (-3 / 365)),
    ]:
        result = discount_payment(
            PaymentAmount(-100, "nominal"),
            CashflowDates(start, settlement, valuation),
            FxCurrencies("GBP", "GBP", "GBP"),
            FxRates([]),
            discount,
        )
        assert result.present_value == pytest.approx(expected, **TOL)
    with pytest.raises(ValueError, match="do not cover"):
        discount.factor(date(2024, 2, 26), end)


def test_pinned_cpi_splice_uses_destination_year_and_snapshots_inputs():
    months = {"2030-10": 115.0, "2030-11": 120.0}
    forecast = {2030: 0.12, 2031: 0.06}
    curve = InflationCurve("USD", "USD sample", "2030-12", months, forecast)
    months["2030-11"] = 200
    forecast.clear()
    assert curve.months["2030-11"] == 120
    assert curve.factor("2030-10", "2030-11") == pytest.approx(120 / 115, **TOL)
    assert curve.factor("2030-11", "2031-02") == pytest.approx(
        1.01934018629103279, **TOL
    )
    assert curve.factor("2031-02", "2030-11") == pytest.approx(
        1 / 1.01934018629103279, **TOL
    )
    with pytest.raises(ValueError, match="actuals do not cover"):
        curve.factor("2030-09", "2030-11")
    with pytest.raises(ValueError, match="forecast does not cover 2032"):
        curve.factor("2030-11", "2032-01")


@pytest.mark.parametrize(
    "months",
    [{}, {"2031-02": 0}, {"2031-02": 10**400}, {"2031-01": 100, "2031-03": 110}],
)
def test_invalid_cpi_snapshots(months):
    with pytest.raises(ValueError):
        InflationCurve("GBP", "sample", "2031-01", months)


@pytest.mark.parametrize(
    "rates", [{}, {VALUATION: -1}, {VALUATION: math.inf}, {datetime(2031, 1, 15): 0}]
)
def test_invalid_discount_hurdles(rates):
    with pytest.raises(ValueError):
        DiscountCurve("GBP", "real", rates)


def test_missing_or_incompatible_payment_inputs(fx, inflation):
    with pytest.raises(ValueError, match="nominal payment cannot"):
        PaymentAmount(100, "nominal", "2031-01")
    with pytest.raises(ValueError, match="YYYY-MM"):
        PaymentAmount(100, "real")
    real = PaymentAmount(100, "real", "2031-01")
    nominal = PaymentAmount(100, "nominal")
    with pytest.raises(ValueError, match="match the reporting currency"):
        discount_payment(
            real, DATES, CURRENCIES, fx, DiscountCurve("EUR", "real", {VALUATION: 0})
        )
    discount = DiscountCurve("GBP", "real", {VALUATION: 0})
    with pytest.raises(ValueError, match="EUR CPI curve"):
        discount_payment(
            real, DATES, CURRENCIES, fx, discount, inflation={"EUR": inflation["GBP"]}
        )
    with pytest.raises(ValueError, match="GBP CPI curve"):
        discount_payment(
            nominal,
            DATES,
            CURRENCIES,
            fx,
            discount,
            inflation={"EUR": inflation["EUR"]},
        )
    with pytest.raises(ValueError, match="Missing EUR/GBP FX quote"):
        discount_payment(
            real, DATES, CURRENCIES, FxRates([]), discount, inflation=inflation
        )


def test_currency_curve_replays_the_legacy_stub_audit():
    fixtures = Path(__file__).parent / "fixtures"
    case = load_case(fixtures / "pricing" / "dated-stub.json")
    result = calculate_lcoe(
        case.plant, case.scenario, case.financial, include_inflation_audit=True
    )
    curve = InflationCurve(
        "GBP",
        "Relative fixture anchor",
        "v2026.12.19",
        {"2023-02": 100},
        {2023: 0.02, 2024: 0.03, 2025: 0.01, 2026: 0.02},
    )
    with (fixtures / "baseline-2026.12.19" / "audit.csv").open(newline="") as stream:
        for row, frozen in zip(
            result.inflation_audit, csv.DictReader(stream), strict=True
        ):
            assert row.price_base_month == (frozen["price_base_month"] or None)
            assert row.payment_month == frozen["payment_month"]
            multiplier = (
                curve.factor(row.price_base_month, row.payment_month)
                if row.price_base_month is not None
                else 1.0
            )
            assert multiplier == pytest.approx(
                float(frozen["applied_multiplier"]), **TOL
            )
            assert row.applied_multiplier == pytest.approx(multiplier, **TOL)
    assert result.annual_cashflows.loc[2024, "fixed_opex_gbp"] == pytest.approx(
        3.7945559258945184, **TOL
    )
