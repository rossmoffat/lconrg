"""Frozen financial outputs and legacy case migration checks."""

import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from lconrg import calculate_lcoe, load_case

FIXTURES = Path(__file__).parent / "fixtures" / "pricing"


def test_legacy_case_fixture_preserves_annual_financial_outputs():
    case = load_case(FIXTURES / "legacy-minimal.json")
    result = calculate_lcoe(case.plant, case.scenario, case.financial)
    ledger = result.annual_cashflows
    assert ledger.index.tolist() == [2024, 2025]
    assert ledger.capital_gbp.tolist() == [100, 0]
    assert ledger.fixed_opex_gbp.tolist() == pytest.approx([10, 10.2])
    assert ledger.discount_factor.tolist() == pytest.approx([1, 1 / 1.08 / 1.02])
    assert result.lcoe_gbp_per_mwh == pytest.approx(
        (110 + 10 / 1.08) / (1 + 1 / 1.08 / 1.02)
    )
    assert result.pricing_metadata is None


def test_legacy_hourly_opex_inflates_with_fixed_costs():
    case = load_case(FIXTURES / "legacy-minimal.json")
    scenario = case.scenario
    plant = replace(case.plant, variable_opex_gbp_per_hour=5)
    result = calculate_lcoe(plant, scenario, case.financial)
    assert result.annual_cashflows.variable_opex_gbp.tolist() == pytest.approx([5, 5.1])


def _check_reference(actual, expected):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for name, value in expected.items():
            _check_reference(actual[name], value)
    elif isinstance(expected, list):
        for item, value in zip(actual, expected, strict=True):
            _check_reference(item, value)
    elif isinstance(expected, float):
        assert actual == pytest.approx(expected, rel=1e-12, abs=1e-12)
    else:
        assert actual == expected


def test_frozen_dated_financials_with_stubs_and_lifecycle(monkeypatch):
    # Captured using the unmodified d8dcec1 implementation.
    from lconrg import _pricing

    calls = []
    build = _pricing.build_timeline

    def counted(*args):
        calls.append(args)
        return build(*args)

    monkeypatch.setattr(_pricing, "build_timeline", counted)
    case = load_case(FIXTURES / "dated-stub.json")
    result = calculate_lcoe(
        case.plant, case.scenario, case.financial, include_inflation_audit=True
    )
    assert len(calls) == 1
    ledger = result.annual_cashflows.assign(annual_lcoe=result.annual_lcoe_gbp_per_mwh)
    expected = json.loads((FIXTURES / "dated-stub.expected.json").read_text())
    _check_reference(
        {
            "ledger": json.loads(ledger.to_json(orient="split", double_precision=15)),
            "metadata": asdict(result.pricing_metadata),
            "audit": [asdict(row) for row in result.inflation_audit],
            "tariffs": asdict(result.tariffs),
            "lcoe": result.lcoe_gbp_per_mwh,
            "fixed": result.annualised_fixed_cost_gbp_per_kw_year,
            "parts": result.cost_breakdown_gbp_per_mwh.to_dict(),
        },
        expected,
    )
    pair = result.tariffs
    for price, weight in (
        (pair.flat_nominal_gbp_per_mwh, pair.flat_revenue_weight_mwh),
        (pair.inflation_linked_gbp_per_mwh, pair.indexed_revenue_weight_mwh),
    ):
        assert price * weight == pytest.approx(pair.discounted_cost_gbp, rel=1e-10)


@pytest.mark.parametrize("availability", [-1, 1.5, {2024: 0.9, 2025: 1.2}])
def test_legacy_availability_validation(availability):
    case = load_case(FIXTURES / "legacy-minimal.json")
    with pytest.raises(ValueError, match="Availability must be between 0 and 1"):
        calculate_lcoe(
            replace(case.plant, availability=availability),
            case.scenario,
            case.financial,
        )


def test_scalar_and_datetime_series_have_identical_cashflows():
    import pandas as pd

    case = load_case(FIXTURES / "legacy-minimal.json")
    dates = pd.to_datetime(["2025-06-01", "2024-06-01"])
    plant = replace(
        case.plant,
        availability=1,
        fuel_carbon_intensity_t_per_mwh=0.2,
        carbon_capture_rate=0.5,
        variable_opex_gbp_per_hour=3,
    )
    scenario = replace(
        case.scenario,
        load_factor=0.6,
        fuel_price_gbp_per_mwh=25,
        carbon_price_gbp_per_tonne=70,
        co2_transport_storage_gbp_per_tonne=15,
    )
    flat = calculate_lcoe(plant, scenario, case.financial)
    profiles = replace(
        scenario,
        **{
            field: pd.Series(float(getattr(scenario, field)), index=dates)
            for field in (
                "load_factor",
                "fuel_price_gbp_per_mwh",
                "carbon_price_gbp_per_tonne",
                "co2_transport_storage_gbp_per_tonne",
            )
        },
    )
    shaped = calculate_lcoe(
        replace(plant, availability=pd.Series(1.0, index=dates)),
        profiles,
        case.financial,
    )
    pd.testing.assert_frame_equal(flat.annual_cashflows, shaped.annual_cashflows)
    with pytest.raises(ValueError, match="missing years: 2024"):
        calculate_lcoe(
            plant,
            replace(profiles, load_factor=pd.Series(0.6, index=dates[:1])),
            case.financial,
        )


def test_field_capex_year_beats_default_month_in_ledger_and_audit():
    case = load_case(FIXTURES / "legacy-minimal.json")
    plant = replace(
        case.plant,
        start_year=2025,
        lifetime_years=1,
        capital_cost_gbp={2025: 100},
        price_base_date="2024-06",
        price_base_year_overrides={"capital_cost_gbp": 2025},
    )
    finance = replace(
        case.financial,
        inflation_rate=None,
        dated={
            "valuation_date": "2024-01-01",
            "reporting_price_date": "2025-12",
            "inflation_forecast": 0.12,
        },
    )
    result = calculate_lcoe(plant, case.scenario, finance, include_inflation_audit=True)
    row = result.annual_cashflows.loc[2025]
    assert row.capital_gbp == 100
    assert row.fixed_opex_gbp == pytest.approx(10 * 1.12**1.5)
    dates = result.pricing_metadata.input_price_base_dates
    assert dates["capital_cost_gbp"] == "2025-12"
    assert dates["fixed_opex_gbp"] == "2024-06"
    audit = {
        column: entry for entry in result.inflation_audit for column in entry.cost_lines
    }
    assert audit["capital_gbp"].price_base_month == dates["capital_cost_gbp"]
    assert audit["capital_gbp"].applied_multiplier == 1
    assert audit["fixed_opex_gbp"].price_base_month == dates["fixed_opex_gbp"]
