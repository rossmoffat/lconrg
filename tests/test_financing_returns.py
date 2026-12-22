from dataclasses import replace
from datetime import date

import pytest

from lconrg import CoveragePeriod, calculate_financing_returns

PERIODS = (
    CoveragePeriod(2028, {"operations": 45, "excluded": 3}, 50, 10, 45, 20),
    CoveragePeriod(2029, {"operations": 66}, 50, 5),
    CoveragePeriod(2030, {"operations": 36.3}, 0, 0),
)
INPUTS = {
    "eligible_accounts": ("operations",),
    "valuation": 2027,
    "maturity": 2029,
    "project_end": 2030,
    "eligible_debt": 100,
    "equity_capital": 100,
    "coverage_discount_rate": 0.1,
    "equity_cash_flows": {2027: -100, 2028: 230, 2029: -132},
    "equity_discount_rate": 0.1,
}
TOLERANCE = {"rel": 0, "abs": 1e-12}


def test_contractual_coverage_and_equity_returns():
    result = calculate_financing_returns(reversed(PERIODS), **INPUTS)
    first, second, tail = result.periods
    assert (first.end, second.end, tail.end) == (2028, 2029, 2030)
    assert result.eligible_accounts == ("operations",)
    assert dict(first.cash_by_account) == {"operations": 45, "excluded": 3}
    assert (first.principal_due, first.interest_due) == (50, 10)
    assert (first.service_paid, first.restricted_cash_balance) == (45, 20)
    assert second.service_paid is tail.service_paid is None
    assert [row.dscr.numerator for row in result.periods] == [45, 66, 36.3]
    assert [row.dscr.denominator for row in result.periods] == [60, 55, 0]
    assert [first.dscr.value, second.dscr.value] == [0.75, 1.2]
    assert first.dscr.reason is second.dscr.reason is None
    assert tail.dscr.value is None and tail.dscr.reason == "after_maturity"
    assert [row.in_loan_life for row in result.periods] == [True, True, False]
    assert [row.discounted_cfads for row in result.periods] == pytest.approx(
        [450 / 11, 600 / 11, 300 / 11], **TOLERANCE
    )
    assert result.llcr.numerator == pytest.approx(1050 / 11, **TOLERANCE)
    assert result.plcr.numerator == pytest.approx(1350 / 11, **TOLERANCE)
    assert result.llcr.denominator == result.plcr.denominator == 100
    assert result.llcr.value == pytest.approx(21 / 22, **TOLERANCE)
    assert result.plcr.value == pytest.approx(27 / 22, **TOLERANCE)
    assert result.gearing.value == 0.5
    assert result.gearing.denominator == 200
    assert result.equity_npv == pytest.approx(0, **TOLERANCE)
    assert result.equity_irr.status == "multiple"
    assert result.equity_irr.rate is None
    assert result.equity_irr.roots == pytest.approx((0.1, 0.2), **TOLERANCE)


def test_dated_maturity_and_project_endpoint():
    dates = {year: date(year, 12, 31) for year in range(2027, 2031)}
    result = calculate_financing_returns(
        (replace(row, end=dates[row.end]) for row in PERIODS),
        **{
            **INPUTS,
            "valuation": dates[2027],
            "maturity": dates[2029],
            "project_end": dates[2030],
            "equity_cash_flows": {
                dates[2027]: -100,
                dates[2028]: 230,
                dates[2029]: -132,
            },
        },
    )
    factors = [1.1 ** (-days / 365) for days in (366, 731, 1096)]
    assert [row.discount_factor for row in result.periods] == pytest.approx(
        factors, **TOLERANCE
    )
    assert result.llcr.numerator == pytest.approx(
        45 * factors[0] + 66 * factors[1], **TOLERANCE
    )
    assert result.plcr.numerator == pytest.approx(
        result.llcr.numerator + 36.3 * factors[2], **TOLERANCE
    )
    assert result.equity_npv == pytest.approx(
        -100 + 230 * factors[0] - 132 * factors[1], **TOLERANCE
    )
    assert result.equity_irr.status == "multiple"
    assert result.equity_irr.roots == pytest.approx(
        (0.103397927700657261, 0.192585786263724244), **TOLERANCE
    )


def test_streamed_cash_mapping_is_captured_at_each_yield():
    shared = {}

    def rows():
        for row in PERIODS:
            shared.update(row.cash_by_account)
            yield replace(row, cash_by_account=shared)
            shared.clear()

    result = calculate_financing_returns(rows(), **INPUTS)
    assert [row.dscr.numerator for row in result.periods] == [45, 66, 36.3]
    assert dict(result.periods[0].cash_by_account) == {"operations": 45, "excluded": 3}


def test_signed_cash_zero_service_and_separate_rates():
    result = calculate_financing_returns(
        (
            CoveragePeriod(2028, {"operations": 4, "tax": -9}, 0, 0),
            CoveragePeriod(2029, {"operations": 6, "tax": -12}, 1, 0),
            CoveragePeriod(2030, {"operations": 0, "tax": 0}, 0, 0),
        ),
        **{
            **INPUTS,
            "eligible_accounts": iter(("tax", "operations")),
            "coverage_discount_rate": 0,
            "equity_discount_rate": 0.5,
            "equity_cash_flows": {2027: -10, 2028: 20},
        },
    )
    first, second, _ = result.periods
    assert first.dscr.numerator == -5
    assert first.dscr.value is None and first.dscr.reason == "no_contractual_service"
    assert second.dscr.value == -6
    assert result.llcr.value == result.plcr.value == -0.11
    assert result.equity_npv == pytest.approx(-10 + 20 / 1.5, **TOLERANCE)
    assert result.equity_irr.rate == pytest.approx(1, **TOLERANCE)


@pytest.mark.parametrize(
    "capital,gearing,reason", [(100, 0, None), (0, None, "no_funded_capital")]
)
def test_debt_free_case(capital, gearing, reason):
    result = calculate_financing_returns(
        (CoveragePeriod(2030, {"operations": 5}, 0, 0),),
        **{**INPUTS, "maturity": None, "eligible_debt": 0, "equity_capital": capital},
    )
    assert result.gearing.value == gearing
    assert result.gearing.reason == reason
    assert result.llcr.value is result.plcr.value is None
    assert result.llcr.reason == result.plcr.reason == "no_eligible_debt"
    assert result.periods[0].dscr.reason == "no_contractual_service"


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"project_end": 2027}, "Project end"),
        ({"maturity": 2031}, "Maturity"),
        ({"maturity": None}, "requires a contractual maturity"),
        ({"eligible_accounts": ("absent",)}, "Missing eligible"),
        ({"eligible_accounts": ()}, "at least one"),
        ({"equity_cash_flows": [-100, 230, -132]}, "mapping"),
        ({"eligible_accounts": ("operations", "operations")}, "unique"),
        ({"eligible_accounts": "operations"}, "collection"),
        ({"eligible_debt": -1}, "Eligible debt"),
        ({"equity_capital": True}, "Equity capital"),
        ({"coverage_discount_rate": -1}, "Coverage discount rate"),
        ({"equity_discount_rate": float("nan")}, "Discount rate"),
        ({"equity_cash_flows": {2031: -1}}, "after project end"),
    ],
)
def test_invalid_case(overrides, match):
    with pytest.raises(ValueError, match=match):
        calculate_financing_returns(PERIODS, **{**INPUTS, **overrides})


@pytest.mark.parametrize(
    "periods,match",
    [
        (PERIODS[:-1], "at project end"),
        (PERIODS[::2], "at maturity"),
        (PERIODS + PERIODS[-1:], "unique"),
        (PERIODS + (CoveragePeriod(2027, {}, 0, 0),), "Period ends"),
        (PERIODS + (CoveragePeriod(date(2029, 1, 1), {}, 0, 0),), "Period ends"),
        (PERIODS[:2] + (replace(PERIODS[2], principal_due=1),), "outside loan life"),
        ((replace(PERIODS[0], interest_due=-1), *PERIODS[1:]), "Interest due"),
        ((replace(PERIODS[0], service_paid=-1), *PERIODS[1:]), "Service paid"),
        ((replace(PERIODS[0], restricted_cash_balance=-1), *PERIODS[1:]), "Restricted"),
        (
            (
                replace(PERIODS[0], cash_by_account={"operations": float("inf")}),
                *PERIODS[1:],
            ),
            "finite",
        ),
    ],
)
def test_invalid_schedule(periods, match):
    with pytest.raises(ValueError, match=match):
        calculate_financing_returns(periods, **INPUTS)
