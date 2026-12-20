"""Schedule construction uses and committed funding through commissioning."""

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from typing import Literal

from .cash import CashAccount, CashPosting, _minor_units
from .dated import _require_date


def _nonnegative_minor(value: int, label: str) -> int:
    amount = _minor_units(value, label)
    if amount < 0:
        raise ValueError(f"{label} must be nonnegative.")
    return amount


@dataclass(frozen=True, slots=True)
class ConstructionSpend:
    """Projected development, base build and overrun uses on a payment date.

    Amounts are nonnegative nominal minor units of the construction account's
    currency. Overrun is spend in addition to base build.
    """

    on: date
    development_minor: int = 0
    base_build_minor: int = 0
    overrun_minor: int = 0

    def __post_init__(self) -> None:
        """Validate the payment date and exact minor-unit amounts."""
        _require_date(self.on, "Construction spend date")
        for field, label in (
            ("development_minor", "Development spend"),
            ("base_build_minor", "Base build spend"),
            ("overrun_minor", "Overrun spend"),
        ):
            amount = _nonnegative_minor(getattr(self, field), label)
            object.__setattr__(self, field, amount)


@dataclass(frozen=True, slots=True)
class ConstructionTerms:
    """Calendar and nominal minor-unit inputs for one construction account.

    COD is the commercial operation date. Both commitments are drawable from
    the first payment date. Contingency budgets track coverage of overrun uses.
    Initial working capital is a use on actual COD.
    """

    account: CashAccount
    planned_cod: date
    actual_cod: date
    equity_commitment_minor: int
    debt_commitment_minor: int
    funding_order: Literal["equity_first", "proportional"] = "equity_first"
    contingency_budget_minor: int = 0
    initial_working_capital_minor: int = 0

    def __post_init__(self) -> None:
        """Validate the account, dates, funding order and amounts."""
        if not isinstance(self.account, CashAccount):
            raise ValueError("Construction account must be a CashAccount.")
        _require_date(self.planned_cod, "Planned COD")
        _require_date(self.actual_cod, "Actual COD")
        if self.funding_order not in ("equity_first", "proportional"):
            raise ValueError("Funding order must be equity_first or proportional.")
        for field, label in (
            ("equity_commitment_minor", "Equity commitment"),
            ("debt_commitment_minor", "Debt commitment"),
            ("contingency_budget_minor", "Contingency budget"),
            ("initial_working_capital_minor", "Initial working capital"),
        ):
            amount = _nonnegative_minor(getattr(self, field), label)
            object.__setattr__(self, field, amount)


@dataclass(frozen=True, slots=True)
class ConstructionDraw:
    """One day's uses, funding and closing undrawn and contingency balances."""

    on: date
    development_minor: int
    base_build_minor: int
    overrun_minor: int
    working_capital_minor: int
    equity_draw_minor: int
    debt_draw_minor: int
    equity_undrawn_minor: int
    debt_undrawn_minor: int
    contingency_applied_minor: int
    contingency_remaining_minor: int

    @property
    def uses_minor(self) -> int:
        """Return gross scheduled uses, including all overrun spend."""
        return (
            self.development_minor
            + self.base_build_minor
            + self.overrun_minor
            + self.working_capital_minor
        )

    @property
    def funding_gap_minor(self) -> int:
        """Return the portion of today's uses left unfunded."""
        return self.uses_minor - self.equity_draw_minor - self.debt_draw_minor


@dataclass(frozen=True, slots=True)
class ConstructionFunding:
    """Projected nominal draws through actual COD for one entity and currency."""

    terms: ConstructionTerms
    draws: tuple[ConstructionDraw, ...]

    @property
    def delay_days(self) -> int:
        """Return actual COD less planned COD in signed calendar days."""
        return (self.terms.actual_cod - self.terms.planned_cod).days

    @property
    def funding_gap_minor(self) -> int:
        """Return the cumulative unmet funding requirement through actual COD."""
        return sum(draw.funding_gap_minor for draw in self.draws)

    @property
    def postings(self) -> tuple[CashPosting, ...]:
        """Return projected postings for reconciling sources and full uses.

        Reconciliation from zero opening cash produces a negative closing
        balance for any gap. These entries describe the projection, including
        unfunded payment obligations, and should be used in a forecast ledger.
        """
        account = self.terms.account
        prefix = (
            f"construction:{account.entity_id!r}:{account.account_id!r}:"
            f"{account.currency}"
        )
        return tuple(
            CashPosting(f"{prefix}:{draw.on}:{component}", account, draw.on, amount)
            for draw in self.draws
            for component, amount in (
                ("equity", draw.equity_draw_minor),
                ("debt", draw.debt_draw_minor),
                ("development", -draw.development_minor),
                ("base_build", -draw.base_build_minor),
                ("overrun", -draw.overrun_minor),
                ("working_capital", -draw.working_capital_minor),
            )
            if amount
        )


def _spend_by_date(
    spend: Iterable[ConstructionSpend], actual_cod: date
) -> defaultdict[date, list[ConstructionSpend]]:
    by_date: defaultdict[date, list[ConstructionSpend]] = defaultdict(list)
    for line in spend:
        if not isinstance(line, ConstructionSpend):
            raise ValueError("Construction spend must contain ConstructionSpend rows.")
        if line.on > actual_cod:
            raise ValueError(f"Construction spend on {line.on} follows actual COD.")
        by_date[line.on].append(line)
    by_date.setdefault(actual_cod, [])
    return by_date


def _equity_drawn(terms: ConstructionTerms, funded: int, commitment: int) -> int:
    if terms.funding_order == "equity_first":
        return min(funded, terms.equity_commitment_minor)
    if funded == 0:
        return 0
    # Round cumulative equity to the nearest minor unit, with ties to equity.
    return (2 * funded * terms.equity_commitment_minor + commitment) // (2 * commitment)


def schedule_construction(
    terms: ConstructionTerms, spend: Iterable[ConstructionSpend]
) -> ConstructionFunding:
    """Fund dated uses in chronological order up to the commitments.

    Same-day spend is summed before drawing. The schedule always includes
    actual COD, and any delay-related spend must be supplied explicitly.
    Proportional funding targets the original commitment ratio cumulatively,
    rounding equity half up to the minor unit and assigning the rest to debt.
    """
    if not isinstance(terms, ConstructionTerms):
        raise ValueError("Construction terms must be a ConstructionTerms object.")
    by_date = _spend_by_date(spend, terms.actual_cod)
    commitment = terms.equity_commitment_minor + terms.debt_commitment_minor
    contingency = terms.contingency_budget_minor
    equity_drawn = debt_drawn = 0
    draws = []
    for on, lines in sorted(by_date.items()):
        development = sum(line.development_minor for line in lines)
        base_build = sum(line.base_build_minor for line in lines)
        overrun = sum(line.overrun_minor for line in lines)
        working_capital = (
            terms.initial_working_capital_minor if on == terms.actual_cod else 0
        )
        uses = development + base_build + overrun + working_capital
        funded = min(commitment, equity_drawn + debt_drawn + uses)
        next_equity = _equity_drawn(terms, funded, commitment)
        next_debt = funded - next_equity
        contingency_applied = min(contingency, overrun)
        contingency -= contingency_applied
        draws.append(
            ConstructionDraw(
                on=on,
                development_minor=development,
                base_build_minor=base_build,
                overrun_minor=overrun,
                working_capital_minor=working_capital,
                equity_draw_minor=next_equity - equity_drawn,
                debt_draw_minor=next_debt - debt_drawn,
                equity_undrawn_minor=terms.equity_commitment_minor - next_equity,
                debt_undrawn_minor=terms.debt_commitment_minor - next_debt,
                contingency_applied_minor=contingency_applied,
                contingency_remaining_minor=contingency,
            )
        )
        equity_drawn, debt_drawn = next_equity, next_debt
    return ConstructionFunding(terms, tuple(draws))
