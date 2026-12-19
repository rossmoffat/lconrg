from dataclasses import replace
from datetime import date

import pandas as pd
import pytest

from lconrg import (
    ComparisonMeasure,
    DCFComparisonBasis,
    DCFProject,
    DCFSensitivityAxis,
    calculate_dcf,
    calculate_dcf_sensitivity,
    calculate_dcf_switching_value,
    compare_results,
)


@pytest.fixture
def project():
    return DCFProject(
        currency="GBP",
        base_year=2025,
        discount_rate=0.1,
        capex={2025: 100},
        revenue=pd.Series({2026: 132.0}),
        operating_costs={2026: 11},
        residual_value={2027: 12.1},
    )


def test_one_and_two_way_sweeps_leave_project_unchanged(project):
    revenue = DCFSensitivityAxis("revenue", (0, 1, 2))
    opex = DCFSensitivityAxis("operating_costs", (1, 2))
    before = calculate_dcf(project)
    one = calculate_dcf_sensitivity(project, revenue)
    assert [point.factors for point in one] == [(0,), (1,), (2,)]
    assert [point.npv for point in one] == pytest.approx([-100, 20, 140], abs=1e-12)

    two = calculate_dcf_sensitivity(project, revenue, opex)
    assert [point.factors for point in two] == [
        (0, 1),
        (0, 2),
        (1, 1),
        (1, 2),
        (2, 1),
        (2, 2),
    ]
    assert [point.npv for point in two] == pytest.approx(
        [-100, -110, 20, 10, 140, 130], abs=1e-12
    )
    pd.testing.assert_frame_equal(
        calculate_dcf(project).annual_cashflows, before.annual_cashflows
    )


@pytest.mark.parametrize(
    ("schedule", "lower", "upper", "expected"),
    [
        ("revenue", 0, 2, 5 / 6),
        ("operating_costs", 1, 4, 3),
        ("operating_costs", 3, 4, 3),
    ],
)
def test_switching_factor_reprices_original_dcf(
    project, schedule, lower, upper, expected
):
    point = calculate_dcf_switching_value(
        project, schedule, lower_factor=lower, upper_factor=upper, npv_tolerance=1e-10
    )
    (factor,) = point.factors
    assert factor == pytest.approx(expected, rel=0, abs=1e-11)
    scaled = {
        year: amount * factor for year, amount in getattr(project, schedule).items()
    }
    assert calculate_dcf(replace(project, **{schedule: scaled})).npv == point.npv
    assert abs(point.npv) <= 1e-10


@pytest.mark.parametrize(
    ("schedule", "lower", "upper", "match"),
    [
        ("revenue", 1, 2, "do not bracket"),
        ("major_maintenance", 0, 1, "unique"),
        ("revenue", 1, 1, "increasing"),
        ("revenue", -1, 1, "nonnegative"),
        ("revenue", 0, float("inf"), "finite"),
    ],
)
def test_invalid_switching_brackets(project, schedule, lower, upper, match):
    with pytest.raises(ValueError, match=match):
        calculate_dcf_switching_value(
            project, schedule, lower_factor=lower, upper_factor=upper
        )


def test_switching_value_reports_unattainable_precision(project):
    with pytest.raises(ValueError, match="No representable factor"):
        calculate_dcf_switching_value(
            project, "revenue", lower_factor=0, upper_factor=2, npv_tolerance=1e-30
        )


def test_switching_value_prefers_the_endpoint_with_smaller_residual():
    project = DCFProject(
        currency="GBP",
        base_year=2025,
        discount_rate=0,
        capex={2025: 1},
        revenue={2026: 1},
    )
    point = calculate_dcf_switching_value(
        project, "revenue", lower_factor=0, upper_factor=1, npv_tolerance=1
    )
    assert point.factors == (1,)
    assert point.npv == 0


def test_invalid_sweeps(project):
    revenue = DCFSensitivityAxis("revenue", (0, 1))
    with pytest.raises(ValueError, match="distinct"):
        calculate_dcf_sensitivity(project, revenue, revenue)
    with pytest.raises(ValueError, match="at least one"):
        calculate_dcf_sensitivity(project, DCFSensitivityAxis("revenue", ()))
    with pytest.raises(ValueError, match="numeric range"):
        calculate_dcf_sensitivity(project, DCFSensitivityAxis("revenue", (1e308,)))


def test_comparison_only_returns_a_delta_for_compatible_results(project):
    left_basis = DCFComparisonBasis(2025, "nominal")
    left = calculate_dcf(project)
    right = calculate_dcf(replace(project, revenue={2026: 143}))
    decision = compare_results(
        left_basis, left, left_basis, right, measure=ComparisonMeasure.NPV
    )
    assert decision.comparable and decision.npv_delta == pytest.approx(10, abs=1e-12)

    for basis, result, reason in [
        (left_basis, replace(right, currency="EUR"), "reporting_currency_mismatch"),
        (DCFComparisonBasis(2025, "real", 2024), right, "price_basis_mismatch"),
        (DCFComparisonBasis(2026, "nominal"), right, "valuation_date_mismatch"),
        (
            left_basis,
            calculate_dcf(replace(project, residual_value={})),
            "horizon_mismatch",
        ),
    ]:
        decision = compare_results(left_basis, left, basis, result)
        assert not decision.comparable and decision.npv_delta is None
        assert decision.reasons == (reason,)

    decision = compare_results(
        DCFComparisonBasis(2025, "real", 2024),
        left,
        DCFComparisonBasis(2025, "real", 2025),
        right,
    )
    assert decision.reasons == ("reporting_period_mismatch",)
    assert decision.npv_delta is None

    decision = compare_results(
        left_basis, replace(left, npv=-1e308), left_basis, replace(right, npv=1e308)
    )
    assert decision.reasons == ("metric_unavailable",)
    assert decision.npv_delta is None


def test_comparison_basis_requires_valid_years():
    assert DCFComparisonBasis(date(2025, 6, 1), "nominal") == DCFComparisonBasis(
        2025, "nominal"
    )
    with pytest.raises(ValueError, match="integer year"):
        DCFComparisonBasis(None, "nominal")
    with pytest.raises(ValueError, match="price base year"):
        DCFComparisonBasis(2025, "real")
    with pytest.raises(ValueError, match="from 1 to 9999"):
        DCFComparisonBasis(2025, "real", 0)
