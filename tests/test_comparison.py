"""Public comparison rules for live cases and recorded cashflows."""

from dataclasses import replace

import pytest

from lconrg import (
    Case,
    ComparisonMeasure,
    FinancialAssumptions,
    PlantSpec,
    Scenario,
    annualised_fixed_cost_breakdown,
    calculate_lcoe,
    compare_results,
    describe_finance,
)


def evaluated(
    *, rate=0.08, plant_rate=None, common=False, source="2023-12", load=1, **dates
):
    plant = PlantSpec(
        1,
        1,
        2024,
        2,
        capital_cost_gbp={2023: 100},
        fixed_opex_gbp=10,
        price_base_date=source,
        discount_rate=plant_rate,
        discount_rate_basis="real" if plant_rate is not None else None,
    )
    finance = FinancialAssumptions(
        2023,
        rate,
        discount_rate_basis="real",
        use_common_discount_rate=common,
        dated={
            "valuation_date": "2023-12-19",
            "reporting_price_date": "2023-12",
            "inflation_forecast": 0.02,
            **dates,
        },
    )
    case = Case(plant, Scenario(load), finance)
    return case, calculate_lcoe(
        plant, case.scenario, finance, include_inflation_audit=True
    )


def test_normalisation_and_rate_disclosure():
    left = evaluated()
    right = evaluated(plant_rate=0.06, source="2022-06")
    decision = compare_results(*left, *right)
    assert decision.comparable
    assert decision.warnings == (
        "discount_rate_difference",
        "discount_source_difference",
    )
    terms = describe_finance(*right)
    assert terms.rate == 0.06 and terms.rate_source == "plant"
    assert terms.nominal_equivalent is None
    assert terms.inflation_applied
    common = evaluated(plant_rate=0.06, common=True)
    assert describe_finance(*common).rate == 0.08
    assert compare_results(*left, *common).warnings == ()
    assert not compare_results(*left, *common).common_hurdle
    assert compare_results(*common, *evaluated(common=True)).common_hurdle
    assert not compare_results(
        *common, *evaluated(common=True, rate=0.05)
    ).common_hurdle


def test_dual_tariffs_distinguish_reporting_month_from_valuation():
    left, right = evaluated(), evaluated(reporting_price_date="2023-11")
    for measure in (
        ComparisonMeasure.FLAT_TARIFF,
        ComparisonMeasure.LCOE,
        ComparisonMeasure.FIXED_COST,
    ):
        assert compare_results(*left, *right, measure=measure).comparable
    assert compare_results(
        *left, *right, measure=ComparisonMeasure.INDEXED_TARIFF
    ).reasons == ("reporting_period_mismatch",)
    real = evaluated(inflation_forecast=None)
    assert compare_results(*left, *real).reasons == ("tariff_basis_mismatch",)
    assert compare_results(
        *left, *real, measure=ComparisonMeasure.FLAT_TARIFF
    ).reasons == ("metric_unavailable",)
    other = evaluated(
        source="2023-11", reporting_price_date="2023-11", inflation_forecast=None
    )
    assert compare_results(*real, *other).reasons == ("reporting_period_mismatch",)


def test_dispatch_uses_physical_intervals_and_only_weights_multiple_periods():
    calendar = evaluated()
    march = evaluated(year_end="03-31")
    stub = evaluated(year_end="03-31", first_operating_date="2024-01-01")

    def dispatch(a, b, year=None):
        return compare_results(
            *a, *b, measure=ComparisonMeasure.SRMC, delivery_year=year
        )

    assert dispatch(calendar, march, 2024).reasons == ("delivery_period_mismatch",)
    assert dispatch(march, stub).reasons == ("delivery_period_mismatch",)
    assert dispatch(march, stub, 2025).comparable
    assert dispatch(march, stub, 2026).reasons == ("metric_unavailable",)
    assert dispatch(calendar, evaluated(load={2024: 0, 2025: 1}), 2024).reasons == (
        "metric_unavailable",
    )
    other = evaluated(valuation_date="2023-12-20")
    assert dispatch(calendar, other).reasons == ("valuation_date_mismatch",)
    decision = dispatch(calendar, other, 2024)
    assert decision.comparable and decision.warnings == ("valuation_date_mismatch",)
    assert compare_results(*calendar, *other).reasons == ("valuation_date_mismatch",)


def test_frozen_ledger_and_stub_reconciliation():
    case, result = evaluated(year_end="03-31", first_operating_date="2024-01-01")
    assert describe_finance(
        case, replace(result, pricing_metadata=None)
    ) == describe_finance(case, result)
    parts = annualised_fixed_cost_breakdown(result)
    assert (
        parts.capital_gbp_per_kw_year + parts.fixed_opex_gbp_per_kw_year
        == pytest.approx(result.annualised_fixed_cost_gbp_per_kw_year)
    )
    assert result.annual_cashflows.loc[2024, "period_fraction"] == pytest.approx(
        91 / 366
    )


def test_legacy_unknown_basis_is_not_comparable_even_to_itself():
    case = Case(PlantSpec(1, 1, 2024, 1), Scenario(1), FinancialAssumptions(2024, 0.05))
    result = calculate_lcoe(case.plant, case.scenario, case.financial)
    assert compare_results(case, result, case, result).reasons == ("unknown_basis",)
