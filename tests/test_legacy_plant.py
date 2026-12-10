"""Deprecation, input checks and profile paths of the legacy Plant API."""

import datetime

import numpy as np
import pandas as pd
import pytest

from lconrg.lconrg import Plant, present_value_factor

pytestmark = pytest.mark.filterwarnings(
    "ignore:(Plant|present_value_factor) is deprecated:DeprecationWarning"
)

COD = datetime.date(2022, 1, 1)
YEARS = [datetime.date(2022 + offset, 1, 1) for offset in range(5)]


def plant(**overrides):
    data = {
        "fuel": "gas",
        "hhv_eff": 0.55,
        "availability": 0.91,
        "cod_date": COD,
        "lifetime": 5,
        "net_capacity_mw": 700,
        "capital_cost": {datetime.date(2020, 1, 1): 100000},
        "fixed_opex_kgbp": 5000.0,
        "variable_opex_gbp_hr": 20.0,
        "cost_base_date": COD,
        "discount_rate": 0.1,
        "fuel_carbon_intensity": 0.185,
        "carbon_capture_rate": 0.95,
    }
    return Plant(**{**data, **overrides})


@pytest.mark.filterwarnings("default::DeprecationWarning")
def test_plant_warns_that_it_is_deprecated():
    with pytest.warns(DeprecationWarning, match="Plant is deprecated"):
        plant()


@pytest.mark.filterwarnings("default::DeprecationWarning")
def test_present_value_factor_warns_that_it_is_deprecated():
    with pytest.warns(DeprecationWarning, match="present_value_factor is deprecated"):
        present_value_factor(COD, 0.1, 3)


def test_deprecation_points_at_the_caller():
    with pytest.warns(DeprecationWarning) as record:
        plant()
    assert record[0].filename == __file__


@pytest.mark.parametrize("availability", [5, -1, 1.5])
def test_out_of_range_scalar_availability_is_rejected(availability):
    with pytest.raises(ValueError, match="Availability factor is out of range"):
        plant(availability=availability)


@pytest.mark.parametrize("factor", [0.0, 1.0])
def test_profile_availability_accepts_bounds(factor):
    profile = dict.fromkeys(YEARS, factor)
    assert plant(availability=profile).availability[1].tolist() == [factor] * 5


def test_out_of_range_profile_availability_is_rejected():
    profile = dict.fromkeys(YEARS, 0.9) | {YEARS[2]: 1.2}
    with pytest.raises(ValueError, match="Availability factor is out of range"):
        plant(availability=profile)


def test_integer_availability_within_range_is_accepted():
    assert plant(availability=1).availability[1].tolist() == [1.0] * 5


def test_build_profile_rejects_unsupported_types_and_dates():
    with pytest.raises(TypeError, match="Unexpected type"):
        plant(availability="high")
    with pytest.raises(AttributeError, match="doesn't match plant lifetime"):
        plant(fixed_opex_kgbp=dict.fromkeys(YEARS[:4], 10.0))


def annual(value):
    return pd.Series(value, index=pd.to_datetime([str(d) for d in YEARS]))


def as_tuple(value, subject):
    return (subject.date_range, np.full(5, value))


@pytest.mark.parametrize("shape", ["tuple", "series"])
def test_profile_inputs_match_scalar_inputs(shape):
    subject = plant()

    def wrap(value):
        return as_tuple(value, subject) if shape == "tuple" else annual(value)

    expected_energy = subject.energy_production_profile(0.6)[1]
    expected_fuel = subject.fuel_costs_profile(25.0, 0.6)[1]
    expected_carbon = subject.carbon_cost_profile(70.0, 0.6, 15.0)
    expected_variable = subject.variable_cost_profile(0.6)[1]

    assert subject.energy_production_profile(wrap(0.6))[1] == pytest.approx(
        expected_energy
    )
    assert subject.fuel_costs_profile(wrap(25.0), wrap(0.6))[1] == pytest.approx(
        expected_fuel
    )
    carbon = subject.carbon_cost_profile(wrap(70.0), wrap(0.6), 15.0)
    assert carbon[1] == pytest.approx(expected_carbon[1])
    assert carbon[2] == pytest.approx(expected_carbon[2])
    assert subject.variable_cost_profile(wrap(0.6))[1] == pytest.approx(
        expected_variable
    )


def test_integer_prices_match_float_prices():
    subject = plant()
    assert subject.fuel_costs_profile(25, 0.6)[1] == pytest.approx(
        subject.fuel_costs_profile(25.0, 0.6)[1]
    )
    assert subject.carbon_cost_profile(70, 0.6, 15.0)[1] == pytest.approx(
        subject.carbon_cost_profile(70.0, 0.6, 15.0)[1]
    )


@pytest.mark.parametrize(
    "call",
    [
        lambda subject: subject.energy_production_profile("0.6"),
        lambda subject: subject.fuel_costs_profile("25", 0.6),
        lambda subject: subject.fuel_costs_profile(25.0, "0.6"),
        lambda subject: subject.carbon_cost_profile("70", 0.6, 15.0),
        lambda subject: subject.carbon_cost_profile(70.0, "0.6", 15.0),
        lambda subject: subject.variable_cost_profile("0.6"),
    ],
)
def test_profile_methods_reject_unsupported_types(call):
    with pytest.raises(TypeError):
        call(plant())


def test_check_dates_series_accepts_matching_dates_and_rejects_others():
    subject = plant()
    assert subject.check_dates_series(annual(1.0)) is None
    shifted = pd.Series(
        1.0, index=pd.to_datetime([str(d.replace(year=d.year + 10)) for d in YEARS])
    )
    with pytest.raises(AttributeError, match="doesn't match plant lifetime"):
        subject.check_dates_series(shifted)


def test_pd_series_to_daterange_tuple_keeps_operating_years():
    subject = plant()
    series = pd.Series(
        range(7), index=pd.to_datetime([f"{year}-01-01" for year in range(2021, 2028)])
    )
    dates, values = subject.pd_series_to_daterange_tuple(series)
    assert dates.tolist() == subject.date_range.tolist()
    assert values.tolist() == [1, 2, 3, 4, 5]


def test_present_value_cashflows_discount_the_annual_cashflows():
    subject = plant()
    args = (0.6, 25.0, 70.0, 15.0)
    cashflows = subject.build_cashflows(*args).fillna(0)
    discounted = subject.build_pv_cashflows(*args)
    factors = 1.1 ** -(discounted.index.year - 2022).to_numpy()
    assert discounted.fuel_kgbp.to_numpy() == pytest.approx(
        cashflows.fuel_kgbp.to_numpy() * factors
    )
