from datetime import date, datetime

import pytest

from lconrg import DCFProject, calculate_dcf, calculate_returns


def test_periodic_returns_reconcile_dcf_and_independent_reference():
    project = DCFProject(
        currency="GBP",
        base_year=2030,
        discount_rate=0.1,
        capex={2030: 100},
        revenue={2031: 60, 2032: 60},
    )
    dcf = calculate_dcf(project)
    result = calculate_returns(
        dcf.annual_cashflows["net_cash"].to_dict(),
        valuation=project.base_year,
        discount_rate=project.discount_rate,
        net_generation={2031: 10, 2032: 10},
    )

    assert result.npv == pytest.approx(500 / 121, abs=1e-12)
    assert result.npv == pytest.approx(dcf.npv, abs=1e-12)
    assert result.irr.status == "unique"
    assert result.irr.rate == pytest.approx((3 + 69**0.5) / 10 - 1, abs=1e-12)
    assert result.simple_payback == result.discounted_payback == 2032
    assert result.levelised_margin == pytest.approx(5 / 21, abs=1e-12)


def test_dated_returns_use_actual_days_and_can_change_valuation():
    start = date(2024, 1, 1)
    end = date(2025, 7, 1)
    valuation = date(2023, 12, 1)
    result = calculate_returns({end: 121, start: -100}, discount_rate=0.1)
    earlier = calculate_returns(
        {start: -100, end: 121}, valuation=valuation, discount_rate=0.1
    )

    assert result.npv == pytest.approx(121 / 1.1 ** (547 / 365) - 100, abs=1e-12)
    assert earlier.npv == pytest.approx(result.npv / 1.1 ** (31 / 365), abs=1e-12)
    assert result.irr.rate == pytest.approx(1.21 ** (365 / 547) - 1, abs=1e-12)
    assert earlier.irr == result.irr
    assert earlier.simple_payback == earlier.discounted_payback == end


def test_multiple_roots_do_not_select_one_and_recovery_can_reverse():
    result = calculate_returns({2030: -100, 2031: 230, 2032: -132}, discount_rate=0.1)

    assert result.npv == pytest.approx(0, abs=1e-12)
    assert result.irr.status == "multiple"
    assert result.irr.roots == pytest.approx((0.1, 0.2), abs=1e-12)
    assert result.irr.rate is None
    assert result.simple_payback == result.discounted_payback == 2031


def test_irregular_dated_flows_can_have_multiple_roots():
    # The two dated terms use 1 and 3 ACT/365F years. Multiplying NPV
    # by g**3 gives -3 * (g - 1) * (g - 2) * (g + 2/3) with cash at 0, 1 and 3 years.
    result = calculate_returns(
        {date(2021, 1, 1): -3, date(2022, 1, 1): 7, date(2024, 1, 1): -4},
        discount_rate=0,
    )
    assert result.irr.status == "multiple"
    assert result.irr.roots == pytest.approx((0, 1), abs=1e-12)


@pytest.mark.parametrize(
    ("flows", "status"),
    [
        ([-100, -1, -2], "no_root"),
        ([-100, 100, -100], "no_root"),
        ([-100, 220, -121], "indeterminate"),
        ([0, 0, 0], "all_rates"),
    ],
)
def test_undefined_irr_diagnostics(flows, status):
    result = calculate_returns(dict(enumerate(flows, 2030)), discount_rate=0.1)
    assert result.irr.status == status
    assert result.irr.rate is None
    assert result.levelised_margin is None


def test_early_zero_does_not_change_dated_tangent_diagnostic():
    cash = {date(2030, 1, day): value for day, value in enumerate([-100, 220, -121], 1)}
    original = calculate_returns(cash, discount_rate=0)
    earlier = calculate_returns({date(1966, 1, 1): 0, **cash}, discount_rate=0)
    assert original.irr.status == "indeterminate"
    assert earlier.irr == original.irr


def test_recovery_depends_on_discounting_and_requires_prior_deficit():
    result = calculate_returns(
        {2030: -100, 2031: 105},
        discount_rate=0.1,
        net_generation={2031: 0},
    )
    assert result.simple_payback == 2031
    assert result.discounted_payback is None
    assert result.levelised_margin is None
    gain = calculate_returns({2030: 1, 2031: 1}, discount_rate=0)
    loss = calculate_returns({2030: -1, 2031: -1}, discount_rate=0)
    assert gain.simple_payback is gain.discounted_payback is None
    assert loss.simple_payback is loss.discounted_payback is None


def test_discounted_payback_recognises_zero_after_roundoff():
    assert (
        calculate_returns(
            {2030: -100, 2031: 127}, discount_rate=0.27
        ).discounted_payback
        == 2031
    )
    assert (
        calculate_returns(
            {2030: -100, 2031: 126.99999}, discount_rate=0.27
        ).discounted_payback
        is None
    )


def test_gaps_and_leading_zeroes_keep_the_full_period():
    result = calculate_returns({2030: 0, 2031: -100, 2033: 81}, discount_rate=0)
    assert result.irr.rate == pytest.approx(-0.1, abs=1e-12)
    assert result.simple_payback is None


@pytest.mark.parametrize(
    ("cash", "options", "message"),
    [
        ({}, {}, "cash observations"),
        ({True: 1}, {}, "timing"),
        ({datetime(2024, 1, 1): 1}, {}, "timing"),
        ({2030: 1, date(2031, 1, 1): 2}, {}, "same year or date"),
        ({2030: float("nan")}, {}, "finite"),
        ({2030: 1}, {"valuation": date(2030, 1, 1)}, "same year or date"),
        ({2030: 1}, {"net_generation": {2030: -1}}, "nonnegative"),
        ({2030: 1}, {"net_generation": {2031: 1}}, "match cash"),
    ],
)
def test_invalid_cash_generation_and_timing(cash, options, message):
    with pytest.raises(ValueError, match=message):
        calculate_returns(cash, discount_rate=0, **options)


def test_discount_rate_boundary_and_excessive_discount():
    with pytest.raises(ValueError, match="-100%"):
        calculate_returns({2030: 5}, discount_rate=-1)
    with pytest.raises(ValueError, match="numeric range"):
        calculate_returns({2030: 5, 9999: 6}, discount_rate=0.9)


@pytest.mark.parametrize("receipt", [1e-16, 1e-20])
def test_rate_beyond_float_precision_is_indeterminate(receipt):
    result = calculate_returns({2030: -1, 2031: receipt}, discount_rate=0)
    assert result.irr.status == "indeterminate"
    assert result.irr.rate is None


def test_supports_an_explicit_diagnostic_for_many_sign_changes():
    cash = {year: (-1) ** year for year in range(2030, 2064)}
    assert calculate_returns(cash, discount_rate=0).irr.status == "indeterminate"
