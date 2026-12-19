from datetime import date

import pandas as pd
import pytest

from lconrg import DCFProject, calculate_annual_revenue, calculate_dcf


def test_gbp_outlay_and_one_year_receipt_have_zero_npv():
    revenue = calculate_annual_revenue(
        {2031: 1}, currency="GBP", achieved_power_price_per_mwh=110
    )
    result = calculate_dcf(
        DCFProject(
            currency="GBP",
            base_year=2030,
            discount_rate=0.1,
            revenue=revenue["total_revenue"],
            capex={2030: 100},
        )
    )
    ledger = result.annual_cashflows

    assert result.currency == "GBP"
    assert ledger.index.tolist() == [2030, 2031]
    assert ledger["net_cash"].tolist() == [-100, 110]
    assert ledger["discount_factor"].tolist() == pytest.approx(
        [1, 10 / 11], rel=1e-12, abs=1e-12
    )
    assert ledger["cumulative_discounted_cash"].tolist() == pytest.approx(
        [-100, 0], rel=1e-12, abs=1e-12
    )
    assert result.npv == pytest.approx(0, abs=1e-12)


def test_eur_cash_waterfall_reconciles_lifecycle_and_residual():
    result = calculate_dcf(
        DCFProject(
            currency="EUR",
            base_year=2030,
            discount_rate=0.25,
            revenue={2032: 440, 2030: -20},
            operating_costs={2030: 30, 2032: 40},
            capex={date(2029, 6, 30): 1000},
            major_maintenance={2032: 50},
            decommissioning={2033: 150},
            residual_value={2033: 400},
        )
    )
    ledger = result.annual_cashflows

    assert result.currency == "EUR"
    assert ledger.index.tolist() == [2029, 2030, 2031, 2032, 2033]
    assert ledger["revenue"].tolist() == [0, -20, 0, 440, 0]
    assert ledger["ebitda"].tolist() == [0, -50, 0, 400, 0]
    assert ledger["capex"].tolist() == [1000, 0, 0, 0, 0]
    assert ledger["lifecycle_costs"].tolist() == [0, 0, 0, 50, 150]
    assert ledger["residual_value"].tolist() == [0, 0, 0, 0, 400]
    assert ledger["net_cash"].tolist() == [-1000, -50, 0, 350, 250]
    assert ledger["discount_factor"].tolist() == pytest.approx(
        [1.25, 1, 0.8, 0.64, 0.512], rel=1e-12, abs=1e-12
    )
    assert ledger["discounted_net_cash"].tolist() == pytest.approx(
        [-1250, -50, 0, 224, 128], rel=1e-12, abs=1e-12
    )
    assert ledger["cumulative_discounted_cash"].tolist() == pytest.approx(
        [-1250, -1300, -1300, -1076, -948], rel=1e-12, abs=1e-12
    )
    assert result.npv == pytest.approx(-948, rel=1e-12, abs=1e-12)


def test_cumulative_discounted_cash_retains_small_offsetting_flows():
    result = calculate_dcf(
        DCFProject(
            currency="USD",
            base_year=2030,
            discount_rate=0,
            revenue={2030: 1e22, 2031: 1, 2032: -1e22},
        )
    )
    assert result.npv == 1
    assert result.annual_cashflows.loc[2032, "cumulative_discounted_cash"] == 1


@pytest.mark.parametrize(
    ("inputs", "message"),
    [
        ({"currency": "CAD"}, "Currency must be one of"),
        ({"discount_rate": -1}, "greater than -100%"),
        ({"discount_rate": float("inf")}, "must be a finite number"),
        ({"revenue": {}}, "at least one cash-flow year"),
        ({"base_year": 0}, "must be from 1 to 9999"),
        ({"residual_value": {2031: -1}}, "Residual value must be nonnegative"),
        ({"decommissioning": {2031: -1}}, "Decommissioning must be nonnegative"),
        ({"major_maintenance": {2031: -1}}, "Major maintenance must be nonnegative"),
        ({"capex": {2031: -1}}, "Capex must be nonnegative"),
        ({"capex": {2031: float("nan")}}, "must be a finite number"),
        ({"revenue": {2030: 1, 3030: 1}}, "maximum cash-flow span"),
        (
            {"revenue": pd.Series([1, 2], index=[2030, 2030])},
            "more than one value for 2030",
        ),
        (
            {"revenue": {2029: 1e308}, "discount_rate": 1},
            "outside the supported numeric range",
        ),
        (
            {"revenue": {2030: 1e-300}, "base_year": 1930, "discount_rate": 1},
            "outside the supported numeric range",
        ),
    ],
)
def test_invalid_project_cash_flows_raise_value_error(inputs, message):
    defaults = {"currency": "GBP", "base_year": 2030, "discount_rate": 0.1}
    with pytest.raises(ValueError, match=message):
        calculate_dcf(DCFProject(**(defaults | {"revenue": {2030: 1}} | inputs)))
