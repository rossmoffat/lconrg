from dataclasses import replace
from datetime import date
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from runpy import run_path

import pytest

from lconrg import (
    FinancingCashPeriod,
    FxQuote,
    PortfolioScenario,
    SimulationCash,
    stress_financed_portfolio,
)

EXAMPLE = run_path(
    str(
        Path(__file__).resolve().parents[1]
        / "docs/examples/group/stress_financed_portfolio.py"
    )
)
PAYMENT = date(2029, 1, 1)


def test_reference_reconciles_joint_probabilities_frozen_terms_and_cash():
    EXAMPLE["main"]()
    source = EXAMPLE["market"]()
    projects = EXAMPLE["base_projects"](source)
    for law, below_one, boundary in (
        ("COMMON", Fraction(1, 10), Fraction(11, 10)),
        ("INDEPENDENT", Fraction(19, 100), Fraction(9, 10)),
    ):
        result = EXAMPLE["compare"](source, projects, EXAMPLE[law])
        weighted = [row for row in result.draws if row.weight is not None]
        assert sum(row.weight for row in weighted if row.minimum_dscr < 1) == below_one
        assert (
            sum(row.weight * row.periods[0].closing_arrears_minor for row in weighted)
            == 600
        )
        assert result.quantile("minimum_dscr", Fraction(19, 100)) == boundary
        assert result.quantile("net_equity_cash_minor", Fraction(1, 10)) == 0
        assert result.quantile("net_equity_cash_minor", Fraction(11, 100)) == 500
        # An Irish default leaves GB's distribution intact and does not meet
        # the supplied group default trigger.
        irish_only = next(row for row in weighted if row.draw_id == "ie-only")
        assert irish_only.group_default_on is None
        assert irish_only.projects[1].financing.default_on == PAYMENT
        assert (
            irish_only.projects[0].financing.periods[0].workout.distribution_paid_minor
            == 500
        )
        assert (
            irish_only.projects[1].financing.periods[0].workout.distribution_paid_minor
            == 0
        )


def test_market_and_conditional_weights_multiply_and_input_order_cannot_change_replay():
    market = EXAMPLE["market"]()
    projects = EXAMPLE["base_projects"](market)
    stress = market.weighted_paths[0]
    market = replace(
        market,
        weighted_paths=(
            replace(stress, weight=Decimal("0.25")),
            replace(stress, path_id="alternate", weight=Decimal("0.75")),
        ),
    )
    scenarios = (
        PortfolioScenario(
            "stress", "healthy", Fraction(3, 5), EXAMPLE["cash"]("neither")
        ),
        PortfolioScenario("stress", "joint", Fraction(2, 5), EXAMPLE["cash"]("both")),
        PortfolioScenario(
            "alternate", "healthy", Fraction(1), EXAMPLE["cash"]("neither")
        ),
        PortfolioScenario("base", "healthy", None, EXAMPLE["cash"]("neither")),
    )
    options = dict(
        market=market, reporting_currency="GBP", group_default_entities=("gb",)
    )
    result = stress_financed_portfolio(projects, scenarios=scenarios, **options)
    assert result == stress_financed_portfolio(
        projects[::-1], scenarios=scenarios[::-1], **options
    )
    assert [row.weight for row in result.draws] == [
        Fraction(3, 4),
        None,
        Fraction(3, 20),
        Fraction(1, 10),
    ]
    assert result.group_default_weight == Fraction(1, 10)


@pytest.mark.parametrize(
    "invalid", ["missing", "duplicate", "local-fx", "weight", "date"]
)
def test_bad_draw_cannot_be_dropped_or_use_member_specific_fx(invalid):
    scenarios = [
        PortfolioScenario("stress", "both", Fraction(1), EXAMPLE["cash"]("both")),
        PortfolioScenario("base", "healthy", None, EXAMPLE["cash"]("neither")),
    ]
    if invalid == "missing":
        scenarios.pop()
    elif invalid == "duplicate":
        scenarios.append(scenarios[0])
    elif invalid == "weight":
        scenarios[0] = replace(scenarios[0], weight=Fraction(9, 10))
    else:
        cash = dict(scenarios[0].cash)
        if invalid == "local-fx":
            cash["gb"] = SimulationCash(
                (
                    FinancingCashPeriod(
                        PAYMENT, 6_000, FxQuote(PAYMENT, "GBP", "USD", 3)
                    ),
                )
            )
        else:
            cash["gb"] = SimulationCash(
                (FinancingCashPeriod(date(2028, 12, 31), 6_000),)
            )
        scenarios[0] = replace(scenarios[0], cash=cash)
    with pytest.raises(ValueError):
        stress_financed_portfolio(
            EXAMPLE["base_projects"](EXAMPLE["market"]()),
            market=EXAMPLE["market"](),
            scenarios=scenarios,
            reporting_currency="GBP",
            group_default_entities=("gb",),
        )


def test_scenario_cash_and_fixings_require_mappings():
    with pytest.raises(ValueError, match="entity mapping"):
        PortfolioScenario("stress", "both", Fraction(1), [])
    cash = SimulationCash(
        (FinancingCashPeriod(PAYMENT, 6_000),), [(PAYMENT, 1000), (PAYMENT, 0)]
    )
    with pytest.raises(ValueError, match="Rate fixings require a mapping"):
        PortfolioScenario("stress", "both", Fraction(1), {"gb": cash})


def test_group_default_designations_require_entity_ids_not_characters():
    source = EXAMPLE["market"]()
    with pytest.raises(ValueError, match="sequence of entity IDs"):
        stress_financed_portfolio(
            EXAMPLE["base_projects"](source),
            market=source,
            scenarios=(),
            reporting_currency="GBP",
            group_default_entities="gb",
        )
