"""Size and freeze a GB and Irish portfolio, then replay two joint shock laws."""

from datetime import date
from decimal import Decimal
from fractions import Fraction

from lconrg import (
    CashAccount,
    FinancePeriod,
    FinancingCashPeriod,
    FxQuote,
    MarketObservation,
    MarketPath,
    MarketPathCalendar,
    MarketPathSeries,
    MarketPathSet,
    PortfolioFxForward,
    PortfolioProject,
    PortfolioScenario,
    PortfolioStressResult,
    SimulationCash,
    WorkoutPolicy,
    freeze_financing,
    size_debt,
    stress_financed_portfolio,
)

CLOSE = date(2028, 1, 1)
PAYMENT = date(2029, 1, 1)
BASE_CASH = {"gb": 10_000, "ie": 12_500}
STATES = ("neither", "gb-only", "ie-only", "both")
COMMON = (90, 0, 0, 10)
INDEPENDENT = (81, 9, 9, 1)


def market() -> MarketPathSet:
    """Supply one common stressed FX path and the unweighted financial-close base."""
    series = {
        "gbp-usd": MarketPathSeries("fx", "USD/GBP", None, None),
        "eur-usd": MarketPathSeries("fx", "USD/EUR", None, None),
        "usd-gbp": MarketPathSeries("fx", "GBP/USD", None, None),
    }
    return MarketPathSet(
        "portfolio-reference",
        "synthetic",
        CLOSE,
        MarketPathCalendar("annual", PAYMENT, PAYMENT),
        series,
        (
            MarketPath(
                "stress",
                Decimal(1),
                (
                    MarketObservation(
                        PAYMENT, {"gbp-usd": 1, "eur-usd": 0.8, "usd-gbp": 1}
                    ),
                ),
            ),
        ),
        (
            MarketPath(
                "base",
                None,
                (
                    MarketObservation(
                        PAYMENT, {"gbp-usd": 1.25, "eur-usd": 1, "usd-gbp": 0.8}
                    ),
                ),
            ),
        ),
        {},
    )


def base_projects(source: MarketPathSet) -> tuple[PortfolioProject, ...]:
    """Size both facilities on the common base and freeze their legal schedules."""
    rates = source.stresses[0].observations[0].values
    projects = []
    for entity, operating, spot, notional, covenant, cap in (
        ("gb", "GBP", rates["gbp-usd"], 4_000, 10_000, 500),
        ("ie", "EUR", rates["eur-usd"], 5_000, 11_500, 10_000),
    ):
        base_usd = float(BASE_CASH[entity] * spot)
        sizing = size_debt(
            [base_usd],
            annual_rate=0,
            target_dscr=1.25,
            minimum_dscr=covenant / 10_000,
            eligible_cost=20_000,
            gearing_cap=1,
            tenor=1,
        )
        terms = freeze_financing(
            sizing,
            account=CashAccount(entity, "operating-and-debt", "USD"),
            operating_currency=operating,
            closes_on=CLOSE,
            periods=(
                FinancePeriod(
                    PAYMENT,
                    distribution_request_minor=10_000,
                    distribution_limit_minor=cap,
                ),
            ),
            policy=WorkoutPolicy(covenant, 1),
            facility_id=f"{entity}-usd",
            initial_coupon_bps=0,
        )
        projects.append(
            PortfolioProject(
                terms,
                (
                    PortfolioFxForward(
                        FxQuote(PAYMENT, operating, "USD", spot), notional
                    ),
                ),
            )
        )
    return tuple(projects)


def cash(state: str) -> dict[str, SimulationCash]:
    """Apply the supplied project shock state to the local-currency operating cash."""
    return {
        entity: SimulationCash(
            (
                FinancingCashPeriod(
                    PAYMENT,
                    amount * 3 // 5 if state in (f"{entity}-only", "both") else amount,
                ),
            )
        )
        for entity, amount in BASE_CASH.items()
    }


def compare(
    source: MarketPathSet,
    projects: tuple[PortfolioProject, ...],
    weights: tuple[int, ...],
) -> PortfolioStressResult:
    """Replay the four joint states and the unweighted base under the same contracts."""
    return stress_financed_portfolio(
        projects,
        market=source,
        scenarios=(
            PortfolioScenario("base", "neither", None, cash("neither")),
            *(
                PortfolioScenario("stress", state, Fraction(weight, 100), cash(state))
                for state, weight in zip(STATES, weights, strict=True)
            ),
        ),
        reporting_currency="GBP",
        group_default_entities=("gb",),
    )


def main() -> None:
    """Print reporting results and verify the independent hand reference."""
    states = {
        "neither": (Fraction(11, 10), 500, 1_500, 0, False),
        "gb-only": (Fraction(9, 10), 0, 1_000, 3_000, True),
        "ie-only": (Fraction(9, 10), 500, 500, 3_000, False),
        "both": (Fraction(7, 10), 0, 0, 6_000, True),
    }
    source = market()
    projects = base_projects(source)
    for name, weights, any_default, fifth in (
        ("common", COMMON, Fraction(1, 10), Fraction(7, 10)),
        ("independent", INDEPENDENT, Fraction(19, 100), Fraction(9, 10)),
    ):
        report = compare(source, projects, weights)
        base = next(draw for draw in report.draws if draw.path_id == "base")
        checks = (
            base.minimum_dscr == Fraction(5, 4),
            base.net_equity_cash_minor == 2_400,
            base.periods[0].retained_cash_minor == 1_600,
            report.group_default_weight == Fraction(1, 10),
            report.any_local_default_weight == any_default,
            report.quantile("minimum_dscr", Fraction(1, 20)) == fifth,
            all(
                project.financing.terms.committed_principal_minor == 10_000
                for project in base.projects
            ),
            all(project.financing.constraints_passed for project in base.projects),
        )
        if not all(checks):
            raise RuntimeError(f"{name} base or probability reconciliation failed.")
        for draw in report.draws:
            if draw.path_id == "stress":
                period = draw.periods[0]
                actual = (
                    draw.minimum_dscr,
                    draw.net_equity_cash_minor,
                    period.retained_cash_minor,
                    period.closing_arrears_minor,
                    draw.group_default_on is not None,
                )
                if actual != states[draw.draw_id]:
                    raise RuntimeError(
                        f"{name} state {draw.draw_id} failed reconciliation."
                    )
                if any(
                    project.hedge_settlements_minor != (1_000,)
                    for project in draw.projects
                ):
                    raise RuntimeError(
                        f"{name} state {draw.draw_id} drifted from frozen hedges."
                    )
        print(
            f"{name}: 5% DSCR {float(fifth):.2f}x, "
            f"group default {float(report.group_default_weight):.0%}, "
            f"any local default {float(any_default):.0%}"
        )


if __name__ == "__main__":
    main()
