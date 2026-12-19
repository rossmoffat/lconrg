from datetime import date

import pandas as pd
import pytest

from lconrg import (
    FinancialAssumptions,
    PlantSpec,
    Scenario,
    calculate_annual_cashflows,
    calculate_annual_revenue,
)


def test_capacity_payment_with_no_dispatched_generation():
    plant = PlantSpec(capacity_mw=250, efficiency=1, start_year=2030, lifetime_years=1)
    ledger = calculate_annual_cashflows(
        plant,
        Scenario(load_factor=0),
        FinancialAssumptions(base_year=2030, discount_rate=0),
    )
    revenue = calculate_annual_revenue(
        ledger["generation_mwh"],
        currency="GBP",
        achieved_power_price_per_mwh=-10,
        contracted_capacity_mw=plant.capacity_mw,
        capacity_price_per_kw_year=35,
    )

    assert revenue.loc[2030, "currency"] == "GBP"
    assert revenue.loc[2030, "derated_capacity_mw"] == 250
    assert revenue.loc[2030, "power_revenue"] == 0
    assert revenue.loc[2030, "capacity_revenue"] == 8_750_000
    assert revenue.loc[2030, "total_revenue"] == 8_750_000


def test_eur_annual_revenue_reconciles_each_component():
    revenue = calculate_annual_revenue(
        {2031: 80, 2030: 120},
        currency="EUR",
        achieved_power_price_per_mwh={
            date(2030, 1, 1): -12.50,
            date(2031, 1, 1): 42.25,
        },
        contracted_capacity_mw=2,
        capacity_derating_fraction=0.75,
        capacity_price_per_kw_year=20,
        ancillary_income=125,
        other_income=-25,
        availability_payments=pd.Series({2030: 1000, 2031: 900}),
        volume_tariff_per_mwh=3,
        tariff_volume_mwh={2030: 100, 2031: 60},
    )

    assert revenue.index.tolist() == [2030, 2031]
    assert revenue["currency"].tolist() == ["EUR", "EUR"]
    assert revenue["derated_capacity_mw"].tolist() == [1.5, 1.5]
    assert revenue["power_revenue"].tolist() == [-1_500, 3_380]
    assert revenue["capacity_revenue"].tolist() == [30_000, 30_000]
    assert revenue["ancillary_income"].tolist() == [125, 125]
    assert revenue["other_income"].tolist() == [-25, -25]
    assert revenue["availability_payments"].tolist() == [1_000, 900]
    assert revenue["volume_revenue"].tolist() == [300, 180]
    assert revenue["total_revenue"].tolist() == [29_900, 34_560]


def test_volume_tariff_defaults_to_net_generation_and_derating_can_be_zero():
    revenue = calculate_annual_revenue(
        {2030: 15},
        currency="USD",
        contracted_capacity_mw=2,
        capacity_derating_fraction=0,
        capacity_price_per_kw_year=25,
        volume_tariff_per_mwh=0.1,
    )

    assert revenue.loc[2030, "currency"] == "USD"
    assert revenue.loc[2030, "capacity_revenue"] == 0
    assert revenue.loc[2030, "total_revenue"] == pytest.approx(1.5, rel=0, abs=1e-12)


def test_annual_total_preserves_small_amount_with_offsetting_payments():
    revenue = calculate_annual_revenue(
        {2401: 0},
        currency="GBP",
        ancillary_income=10**22,
        other_income=1,
        availability_payments=-(10**22),
    )

    assert revenue.loc[2401, "total_revenue"] == 1


@pytest.mark.parametrize(
    ("generation", "kwargs", "message"),
    [
        ({}, {}, "at least one operating year"),
        ({pd.NaT: 10}, {}, "Expected an integer year or date"),
        ({2030: -1}, {}, "Net generation must be nonnegative"),
        ({2030: 10}, {"currency": "CAD"}, "Currency must be one of"),
        ({2030: 10}, {"contracted_capacity_mw": -1}, "capacity must be nonnegative"),
        ({2030: 10}, {"capacity_derating_fraction": 1.01}, "between 0 and 1"),
        ({2030: 10}, {"tariff_volume_mwh": -2}, "Billable volume must be nonnegative"),
        ({2030: 10}, {"capacity_price_per_kw_year": True}, "must be a finite number"),
        (
            {2030: 10},
            {"availability_payments": float("nan")},
            "must be a finite number",
        ),
        (
            {2030: 10},
            {"achieved_power_price_per_mwh": {2031: 4}},
            "missing years: 2030",
        ),
        (
            {2030: 10},
            {"other_income": {2030: 0, 2031: 0}},
            "outside operating years: 2031",
        ),
        (
            {2030: 10},
            {"tariff_volume_mwh": pd.Series([1, 2], index=[2030, 2030])},
            "more than one value for 2030",
        ),
        (
            {2030: 1e308},
            {"achieved_power_price_per_mwh": 10},
            "outside the supported numeric range",
        ),
        (
            {2030: 0},
            {"ancillary_income": 1e308, "other_income": 1e308},
            "outside the supported numeric range",
        ),
    ],
)
def test_invalid_revenue_inputs(generation, kwargs, message):
    with pytest.raises(ValueError, match=message):
        calculate_annual_revenue(generation, **({"currency": "GBP"} | kwargs))
