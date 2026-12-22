import pytest

from lconrg import DebtSizingAdjustment, size_debt

COMMON = {
    "annual_rate": 0.10,
    "target_dscr": 1.20,
    "minimum_dscr": 1.20,
    "eligible_cost": 150,
    "gearing_cap": 0.60,
    "tenor": 2,
}
MONEY = {"abs": 1e-8, "rel": 0}
RATIO = {"abs": 1e-12, "rel": 0}


def size(cfads=(66, 66), **updates):
    return size_debt(cfads, **(COMMON | updates))


def test_annuity_and_gearing_audit():
    dscr_bound = size(gearing_cap=1)
    assert dscr_bound.debt == pytest.approx(1050 / 11, **MONEY)
    assert dscr_bound.limiting_constraints == ("target_dscr", "minimum_dscr")
    assert [r.service for r in dscr_bound.periods] == [55, 55]

    result = size(iter((66, 66, 1e9)))
    assert result.status == "converged"
    assert result.converged and result.iterations == 1
    assert result.debt == result.gearing_limit == 90
    assert result.unconstrained_pv == pytest.approx(1050 / 11, **MONEY)
    assert result.cash_interest_capacity == result.unconstrained_pv
    assert result.limiting_constraints == ("gearing",)
    first, second = result.periods
    assert (first.year, second.year) == (1, 2)
    assert [r.base_cfads for r in result.periods] == [66, 66]
    assert [r.cfads for r in result.periods] == [66, 66]
    assert [r.service_limit for r in result.periods] == [55, 55]
    assert [r.discount_factor for r in result.periods] == pytest.approx(
        [10 / 11, 100 / 121], **RATIO
    )
    assert first.opening_debt == 90
    assert first.interest == 9
    assert first.principal == pytest.approx(300 / 7, **MONEY)
    assert second.opening_debt == first.closing_debt == pytest.approx(330 / 7, **MONEY)
    assert second.interest == pytest.approx(33 / 7, **MONEY)
    assert second.principal == second.opening_debt
    assert second.closing_debt == 0
    for row in result.periods:
        assert row.service == pytest.approx(363 / 7, **MONEY)
        assert row.dscr == pytest.approx(14 / 11, **RATIO)
    assert sum(row.service * row.discount_factor for row in result.periods) == (
        pytest.approx(90, **MONEY)
    )


def test_independent_coverage_floors():
    hard_floor = size(minimum_dscr=1.5)
    target = size(target_dscr=1.5)
    assert hard_floor.debt == target.debt == pytest.approx(840 / 11, **MONEY)
    assert hard_floor.limiting_constraints == ("minimum_dscr",)
    assert target.limiting_constraints == ("target_dscr",)
    assert [r.service for r in hard_floor.periods] == [44, 44]


@pytest.mark.parametrize(
    ("cfads", "options", "amount", "service", "limits"),
    [
        ((6, 132), {}, 50, (5, 55), ("cash_interest",)),
        (
            (6, 66),
            {},
            50,
            (5, 55),
            ("target_dscr", "minimum_dscr", "cash_interest"),
        ),
        ((6, 132), {"gearing_cap": 0.30}, 45, (4.5, 49.5), ("gearing",)),
        ((66, -10), {}, 50, (55, 0), ("target_dscr", "minimum_dscr")),
        ((0, 66), {"annual_rate": 0}, 55, (0, 55), ("target_dscr", "minimum_dscr")),
    ],
)
def test_uneven_cash_and_cash_interest(cfads, options, amount, service, limits):
    result = size(cfads, **options)
    assert result.debt == amount
    assert result.limiting_constraints == limits
    assert tuple(row.service for row in result.periods) == service
    assert result.periods[-1].closing_debt == 0
    for row in result.periods:
        assert row.principal >= 0
        assert row.service <= row.service_limit
        if row.service == 0:
            assert row.dscr is None


def test_infeasible_positive_debt():
    result = size((-10, 66))
    assert result.status == "infeasible" and result.converged
    assert result.debt is None and result.candidate_debt == 0
    assert result.unconstrained_pv == pytest.approx(500 / 11, **MONEY)
    assert result.cash_interest_capacity == 0
    assert result.limiting_constraints == ("cash_interest",)
    assert all(row.dscr is None and row.service == 0 for row in result.periods)
    zero_cost = size(eligible_cost=0)
    assert zero_cost.status == "infeasible"
    assert zero_cost.limiting_constraints == ("gearing",)


def test_interest_driven_tax_and_reserve_feedback():
    def feedback(rows):
        return [
            DebtSizingAdjustment(
                tax_cash=0.2 * row.interest, reserve_cash=-0.08 * row.service
            )
            for row in rows
        ]

    result = size(feedback=feedback, tenor=1)
    assert result.converged and result.iterations > 1
    assert result.debt == pytest.approx(16500 / 347, **MONEY)
    assert result.periods[0].adjustment.tax_cash == pytest.approx(330 / 347, **MONEY)
    assert result.periods[0].adjustment.reserve_cash == pytest.approx(
        -1452 / 347, **MONEY
    )
    assert result.max_feedback_residual <= 1e-8


def test_feedback_exhaustion_detects_offsetting_movements():
    seen = []

    def feedback(rows):
        seen.append(rows[0].adjustment)
        tax = 5 if rows[0].adjustment.tax_cash == 0 else 0
        return [DebtSizingAdjustment(tax_cash=tax, reserve_cash=-tax)]

    result = size(feedback=feedback, tenor=1, max_iterations=2)
    assert seen == [DebtSizingAdjustment(), DebtSizingAdjustment(5, -5)]
    assert result.status == "non_converged"
    assert not result.converged and result.debt is None
    assert result.iterations == 2 and result.candidate_debt == 50
    assert result.periods[0].adjustment == seen[-1]
    assert result.periods[0].closing_debt == 0
    assert result.feedback_residuals == (DebtSizingAdjustment(-5, 5),)
    assert result.max_feedback_residual == 5


@pytest.mark.parametrize(
    "options",
    [
        {"annual_rate": -0.01},
        {"target_dscr": 0.99},
        {"minimum_dscr": float("nan")},
        {"eligible_cost": -1},
        {"gearing_cap": 1.01},
        {"tenor": True},
        {"tenor": 3},
        {"max_iterations": 0},
        {"tolerance": -1},
    ],
)
def test_invalid_terms(options):
    with pytest.raises(ValueError):
        size(**options)


def test_invalid_cash_paths():
    for path in ({1: 66, 2: 66}, {66, 67}, [66, float("inf")]):
        with pytest.raises(ValueError):
            size(path)
    for adjustments in (
        [DebtSizingAdjustment()],
        [DebtSizingAdjustment()] * 3,
        [DebtSizingAdjustment(float("nan"))] * 2,
        [0, 0],
    ):
        with pytest.raises(ValueError):
            size(feedback=lambda _, rows=adjustments: rows)
