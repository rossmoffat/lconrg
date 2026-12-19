from dataclasses import replace
from datetime import date

import pandas as pd
import pytest

from lconrg import (
    DCFBreakEvenCapacityRates,
    DCFProject,
    calculate_annual_revenue,
    calculate_dcf,
    calculate_dcf_break_even_capacity_rates,
)


def _assert_repriced_npv(project, billed_kw, multipliers, rates, *, tolerance):
    for rate, index in (
        (rates.flat_rate_per_kw_year, dict.fromkeys(billed_kw, 1)),
        (rates.indexed_rate_per_kw_year, multipliers),
    ):
        revenue = dict(project.revenue)
        for year, kw in billed_kw.items():
            revenue[year] = revenue.get(year, 0) + rate * index[year] * kw
        assert calculate_dcf(replace(project, revenue=revenue)).npv == pytest.approx(
            0, rel=0, abs=tolerance
        )


def test_gbp_30m_shortfall_and_500000_discounted_kw_years_with_zero_dispatch():
    billed_kw = {2031: 250_000, 2032: 468_750}
    multipliers = {2031: 1.25, 2032: 1.5625}
    revenue = calculate_annual_revenue(
        {2031: 0, 2032: 0, 2033: 0}, currency="GBP", achieved_power_price_per_mwh=100
    )
    project = DCFProject(
        currency="GBP",
        base_year=2030,
        discount_rate=0.25,
        revenue=revenue["total_revenue"],
        capex={2030: 30_000_000},
    )

    rates = calculate_dcf_break_even_capacity_rates(
        project, pd.Series(billed_kw), index_multiplier=pd.Series(multipliers)
    )

    assert isinstance(rates, DCFBreakEvenCapacityRates)
    assert rates.currency == "GBP"
    assert rates.residual_cost_pv == 30_000_000
    # 250,000 * 4/5 + 468,750 * 16/25 = 500,000.
    assert rates.flat_revenue_weight_kw_years == pytest.approx(500_000, rel=1e-14)
    # The index multipliers cancel discounting, giving 250,000 + 468,750.
    assert rates.indexed_revenue_weight_kw_years == pytest.approx(718_750, rel=1e-14)
    assert rates.flat_rate_per_kw_year == pytest.approx(60, rel=1e-14)
    assert rates.indexed_rate_per_kw_year == pytest.approx(960 / 23, rel=1e-14)
    _assert_repriced_npv(project, billed_kw, multipliers, rates, tolerance=1e-8)


@pytest.mark.parametrize("upfront_receipt", [0, 600])
def test_partial_contract_preserves_full_project_cash_flows(upfront_receipt):
    revenue = calculate_annual_revenue(
        {2031: 10, 2032: 20},
        currency="EUR",
        achieved_power_price_per_mwh={2031: 30, 2032: 20},
        contracted_capacity_mw={2031: 0.02, 2032: 0.04},
        capacity_derating_fraction=0.5,
        capacity_price_per_kw_year={2031: 5, 2032: 2.5},
        ancillary_income={2031: 20, 2032: 30},
        other_income={2031: 5, 2032: 10},
        availability_payments={2031: 15, 2032: 0},
    )
    project = DCFProject(
        currency="EUR",
        base_year=2030,
        discount_rate=0.25,
        revenue={2030: upfront_receipt, **revenue["total_revenue"].to_dict()},
        capex={2030: 1000},
        operating_costs={2031: 125, 2032: 100},
        major_maintenance={2032: 50},
        decommissioning={2033: 125},
        residual_value={2033: 250},
    )
    billed_kw = {2031: 100, 2032: 50}
    multipliers = {2031: 1.25, 2032: 1.5625}

    rates = calculate_dcf_break_even_capacity_rates(
        project, billed_kw, index_multiplier=multipliers
    )

    # Annual receipts are 300 + 50 + 20 + 5 + 15 and 400 + 50 + 30 + 10.
    # Net project PV before capacity is upfront - 1000 + 212 + 217.6 + 64.
    residual_cost = 506.4 - upfront_receipt
    assert rates.currency == "EUR"
    assert rates.residual_cost_pv == pytest.approx(residual_cost, rel=0, abs=1e-12)
    assert rates.flat_revenue_weight_kw_years == pytest.approx(
        80 + 32, rel=0, abs=1e-12
    )
    assert rates.indexed_revenue_weight_kw_years == pytest.approx(150, rel=0, abs=1e-12)
    assert rates.flat_rate_per_kw_year == pytest.approx(residual_cost / 112, abs=1e-12)
    assert rates.indexed_rate_per_kw_year == pytest.approx(
        residual_cost / 150, abs=1e-12
    )
    _assert_repriced_npv(project, billed_kw, multipliers, rates, tolerance=1e-12)


def test_capacity_only_years_zero_billed_kw_and_scalar_index():
    project = DCFProject(currency="USD", base_year=2030, discount_rate=0.25)
    billed_kw = {2031: 0, 2033: 25}
    rates = calculate_dcf_break_even_capacity_rates(
        project, billed_kw, index_multiplier=2
    )
    assert rates.flat_rate_per_kw_year == rates.indexed_rate_per_kw_year == 0

    project = replace(project, capex={2030: 128})
    rates = calculate_dcf_break_even_capacity_rates(
        project, pd.Series(billed_kw), index_multiplier=2
    )
    assert rates.flat_rate_per_kw_year == pytest.approx(10)
    assert rates.indexed_rate_per_kw_year == pytest.approx(5)
    _assert_repriced_npv(
        project, billed_kw, dict.fromkeys(billed_kw, 2), rates, tolerance=1e-12
    )


@pytest.mark.parametrize(
    ("billed_kw", "multipliers", "message"),
    [
        (None, 1, "Billed capacity in kW must be a year-to-amount object"),
        ({}, 1, "billed capacity must be positive"),
        ({2031: 0}, 1, "billed capacity must be positive"),
        ({2031: -1}, 1, "Billed capacity must be nonnegative"),
        ({2031: float("inf")}, 1, "Billed capacity.*must be a finite number"),
        ({2031: True}, 1, "Billed capacity.*must be a finite number"),
        ({2031: 1, date(2031, 5, 1): 1}, 1, "more than one value for 2031"),
        ({2031: 1}, {}, "missing years"),
        ({2031: 1}, {2031: 1, 2032: 1}, "outside contract years"),
        ({2031: 1}, 0, "Index multipliers must be positive"),
        ({2031: 1}, float("nan"), "Index multiplier must be a finite number"),
        ({10000: 1}, 1, "from 1 to 9999"),
        ({4000: 1}, 1, "maximum cash-flow span"),
        ({2030: 1e308, 2031: 1e308}, 1, "Discounted billed capacity.*numeric range"),
        ({2031: 10}, 1e308, "Discounted indexed billed capacity.*numeric range"),
        ({2031: 1e-310}, 1e-20, "Discounted indexed billed capacity.*numeric range"),
        ({2031: 1e-310}, 1, "break-even capacity rate is outside"),
    ],
)
def test_invalid_or_unrepresentable_capacity_schedule(billed_kw, multipliers, message):
    project = DCFProject(
        currency="GBP", base_year=2030, discount_rate=0.1, capex={2030: 100}
    )
    with pytest.raises(ValueError, match=message):
        calculate_dcf_break_even_capacity_rates(
            project, billed_kw, index_multiplier=multipliers
        )


@pytest.mark.parametrize(
    ("capex", "billed_kw", "message"),
    [
        (100, {2031: 5e-324}, "Discounted billed capacity.*numeric range"),
        (5e-324, {2030: 2}, "break-even capacity rate is outside"),
        (1e308, {2031: 2}, "unrepresentable receipts"),
    ],
)
def test_capacity_weight_strike_and_receipt_underflow_or_overflow(
    capex, billed_kw, message
):
    project = DCFProject(
        currency="GBP", base_year=2030, discount_rate=1, capex={2030: capex}
    )
    with pytest.raises(ValueError, match=message):
        calculate_dcf_break_even_capacity_rates(project, billed_kw)


def test_rejects_unrepresentable_indexed_annual_rate():
    project = DCFProject(
        currency="GBP", base_year=2030, discount_rate=0, capex={2030: 10}
    )
    with pytest.raises(ValueError, match="unrepresentable receipts"):
        calculate_dcf_break_even_capacity_rates(
            project, {2031: 1, 2032: 1e-310}, index_multiplier={2031: 1, 2032: 1e308}
        )


def test_small_shortfall_with_large_project_receipts_can_be_repriced():
    project = DCFProject(
        currency="GBP",
        base_year=2030,
        discount_rate=0.25,
        revenue={2031: 25_000_000, 2032: 15_625_000},
        capex={2030: 30_000_001},
    )
    billed_kw = {2031: 120_000, 2032: 100_000}
    multipliers = {2031: 1.25, 2032: 1.5625}

    rates = calculate_dcf_break_even_capacity_rates(
        project, billed_kw, index_multiplier=multipliers
    )

    assert rates.residual_cost_pv == pytest.approx(1, rel=0, abs=1e-8)
    assert rates.flat_rate_per_kw_year == pytest.approx(1 / 160_000, rel=1e-8)
    assert rates.indexed_rate_per_kw_year == pytest.approx(1 / 220_000, rel=1e-8)
    _assert_repriced_npv(project, billed_kw, multipliers, rates, tolerance=1e-8)


@pytest.mark.parametrize(("revenue", "opex"), [(1e308, 1e308), (1e17, 1)])
def test_rejects_overflow_or_loss_when_adding_capacity_to_existing_revenue(
    revenue, opex
):
    project = DCFProject(
        currency="GBP",
        base_year=2030,
        discount_rate=0,
        revenue={2030: revenue},
        capex={2030: revenue},
        operating_costs={2030: opex},
    )
    assert calculate_dcf(project).npv == -opex
    with pytest.raises(ValueError, match="unrepresentable project cash flows"):
        calculate_dcf_break_even_capacity_rates(project, {2030: 1})
