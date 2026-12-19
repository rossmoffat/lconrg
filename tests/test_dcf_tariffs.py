from dataclasses import replace
from fractions import Fraction

import pandas as pd
import pytest

from lconrg import (
    DCFProject,
    FinancialAssumptions,
    PlantSpec,
    Scenario,
    calculate_annual_revenue,
    calculate_dcf,
    calculate_dcf_break_even_tariffs,
    calculate_lcoe,
)


@pytest.mark.parametrize(
    ("upfront_income", "residual", "flat_price", "indexed_price"),
    [
        (0, Fraction(390, 11), Fraction(429, 310), Fraction(13, 11)),
        (50, Fraction(-160, 11), Fraction(-88, 155), Fraction(-16, 33)),
    ],
)
def test_non_energy_receipts_and_residual_reduce_required_tariffs(
    upfront_income, residual, flat_price, indexed_price
):
    generation = {2031: 10, 2032: 20}
    multipliers = {2031: 1.1, 2032: 1.21}
    non_energy = {2030: upfront_income, 2031: 33, 2032: 55}
    project = DCFProject(
        currency="GBP",
        base_year=2030,
        discount_rate=0.1,
        revenue=non_energy,
        capex={2030: 100},
        operating_costs={2031: 22},
        residual_value={2032: 11},
    )
    tariffs = calculate_dcf_break_even_tariffs(
        project, pd.Series(generation), index_multiplier=multipliers
    )

    assert tariffs.currency == "GBP"
    assert tariffs.residual_cost_pv == pytest.approx(float(residual), rel=0, abs=1e-12)
    assert tariffs.flat_revenue_weight_mwh == pytest.approx(
        3100 / 121, rel=0, abs=1e-12
    )
    assert tariffs.indexed_revenue_weight_mwh == pytest.approx(30, rel=0, abs=1e-12)
    assert tariffs.flat_price_per_mwh == pytest.approx(
        float(flat_price), rel=0, abs=1e-12
    )
    assert tariffs.indexed_price_per_mwh == pytest.approx(
        float(indexed_price), rel=0, abs=1e-12
    )
    for price in (
        tariffs.flat_price_per_mwh,
        {
            year: tariffs.indexed_price_per_mwh * factor
            for year, factor in multipliers.items()
        },
    ):
        revenue = calculate_annual_revenue(
            generation, currency="GBP", achieved_power_price_per_mwh=price
        )["total_revenue"]
        total = {
            year: income + revenue.get(year, 0) for year, income in non_energy.items()
        }
        assert calculate_dcf(replace(project, revenue=total)).npv == pytest.approx(
            0, rel=0, abs=1e-12
        )


def test_reproduces_legacy_tariffs_on_compatible_annual_nominal_basis():
    finance = FinancialAssumptions(
        base_year=2024,
        price_base_year=2024,
        reporting_price_base_year=2024,
        discount_rate=0.08,
        discount_rate_basis="real",
        inflation_rate=0.02,
    )
    legacy = calculate_lcoe(
        PlantSpec(1, 1, 2025, 2, fixed_opex_gbp=100),
        Scenario(1, hours_in_year=1),
        finance,
    )
    assert legacy.tariffs is not None
    growth = 1.02
    nominal_rate = 1.08 * growth - 1
    generation = {2025: 1, 2026: 1}
    multipliers = {2025: growth, 2026: growth**2}
    dcf = DCFProject(
        currency="GBP",
        base_year=2024,
        discount_rate=nominal_rate,
        operating_costs={year: 100 * factor for year, factor in multipliers.items()},
    )
    tariffs = calculate_dcf_break_even_tariffs(
        dcf, generation, index_multiplier=multipliers
    )

    assert tariffs.flat_price_per_mwh == pytest.approx(
        legacy.tariffs.flat_nominal_gbp_per_mwh, rel=0, abs=1e-12
    )
    assert tariffs.indexed_price_per_mwh == pytest.approx(
        legacy.tariffs.inflation_linked_gbp_per_mwh, rel=0, abs=1e-12
    )
    for revenue in (
        dict.fromkeys(generation, tariffs.flat_price_per_mwh),
        {
            year: tariffs.indexed_price_per_mwh * factor
            for year, factor in multipliers.items()
        },
    ):
        assert calculate_dcf(replace(dcf, revenue=revenue)).npv == pytest.approx(
            0, rel=0, abs=1e-12
        )


def test_generation_only_years_and_scalar_multiplier():
    project = DCFProject(currency="EUR", base_year=2030, discount_rate=0.25)
    tariffs = calculate_dcf_break_even_tariffs(
        replace(project, capex={2030: 40}), {2030: 0, 2032: 5}, index_multiplier=2
    )
    assert tariffs.currency == "EUR"
    assert tariffs.flat_price_per_mwh == pytest.approx(12.5)
    assert tariffs.indexed_price_per_mwh == pytest.approx(6.25)
    zero_cost = calculate_dcf_break_even_tariffs(project, {2032: 5})
    assert zero_cost.flat_price_per_mwh == zero_cost.indexed_price_per_mwh == 0


@pytest.mark.parametrize(
    ("generation", "multiplier", "message"),
    [
        ({}, 1, "generation must be positive"),
        ({2031: 0}, 1, "generation must be positive"),
        ({2031: -1}, 1, "generation must be nonnegative"),
        ({2031: 1}, {}, "missing years"),
        ({2031: 1}, {2031: 1, 2032: 1}, "outside operating years"),
        ({2031: 1}, 0, "multipliers must be positive"),
        ({2031: 1}, float("inf"), "must be a finite number"),
        ({2031: 10}, 1e308, "indexed generation.*supported numeric range"),
        ({2031: 1e-310}, 1e-20, "indexed generation.*supported numeric range"),
        ({2031: 1e-310}, 1, "tariff is outside"),
        ({4000: 10}, 1, "maximum cash-flow span"),
    ],
)
def test_invalid_tariff_inputs_raise_value_error(generation, multiplier, message):
    project = DCFProject(
        currency="EUR", base_year=2030, discount_rate=0.1, capex={2030: 100}
    )
    with pytest.raises(ValueError, match=message):
        calculate_dcf_break_even_tariffs(
            project, generation, index_multiplier=multiplier
        )


def test_rejects_tariff_with_unrepresentable_annual_receipts():
    project = DCFProject(
        currency="EUR", base_year=2030, discount_rate=1, capex={2030: 1e308}
    )
    with pytest.raises(ValueError, match="unrepresentable receipts"):
        calculate_dcf_break_even_tariffs(project, {2031: 2})

    project = replace(project, discount_rate=0, capex={2030: 10})
    with pytest.raises(ValueError, match="unrepresentable receipts"):
        calculate_dcf_break_even_tariffs(
            project, {2031: 1, 2032: 1e-310}, index_multiplier={2031: 1, 2032: 1e308}
        )
