"""Cash consolidation for a stable, explicitly controlled group."""

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from fractions import Fraction
from graphlib import TopologicalSorter
from typing import Literal

from .cash import CashAccount, CashPosting, _minor_units, _require_id, reconcile_cash
from .dated import _require_date
from .fx import FxRates, _require_currency
from .group_funding import (
    DebtMovement,
    DividendPayment,
    GroupAccount,
    GroupDebt,
    GroupFundingEvent,
    GroupOwnership,
    ReserveDeposit,
    _amount,
    _SettlementLedger,
)


@dataclass(frozen=True, slots=True)
class DividendWithholding:
    """External tax cash paid from the same account as a net internal dividend.

    Supply the net dividend first, then this payment on the same settlement day.
    """

    event_id: str
    on: date
    dividend_id: str
    amount_minor: int

    def __post_init__(self) -> None:
        """Validate the tax payment reference, date and positive cash amount."""
        _require_id(self.event_id, "Withholding event ID")
        _require_id(self.dividend_id, "Net dividend ID")
        _require_date(self.on, "Withholding settlement date")
        object.__setattr__(
            self, "amount_minor", _amount(self.amount_minor, "Withholding", minimum=1)
        )


@dataclass(frozen=True, slots=True)
class RepatriationLimit:
    """Optional gross dividend cap in native minor units for one payment route."""

    payer: CashAccount
    recipient: CashAccount
    maximum_minor: int

    def __post_init__(self) -> None:
        """Validate the legal accounts, currency and cap."""
        if (
            not isinstance(self.payer, CashAccount)
            or not isinstance(self.recipient, CashAccount)
            or self.payer.entity_id == self.recipient.entity_id
            or self.payer.currency != self.recipient.currency
        ):
            raise ValueError(
                "A dividend cap requires distinct entities in one currency."
            )
        object.__setattr__(
            self, "maximum_minor", _amount(self.maximum_minor, "Gross dividend cap")
        )


@dataclass(frozen=True, slots=True)
class TranslationReserveInput:
    """Supplied opening reserve and other translation in reporting minor units."""

    entity_id: str
    opening_minor: int
    other_translation_minor: int

    def __post_init__(self) -> None:
        """Validate the supplied signed reporting-currency amounts."""
        _require_id(self.entity_id, "Reserve entity ID")
        for field in ("opening_minor", "other_translation_minor"):
            object.__setattr__(self, field, _minor_units(getattr(self, field), field))


@dataclass(frozen=True, slots=True)
class CashTranslation:
    """Opening cash, settled flow and closing cash in reporting minor units."""

    opening_minor: Fraction
    settled_minor: Fraction
    closing_minor: Fraction

    @property
    def cash_fx_minor(self) -> Fraction:
        """Return the residual due to using opening, settlement and closing FX."""
        return self.closing_minor - self.opening_minor - self.settled_minor


@dataclass(frozen=True, slots=True)
class ConsolidatedAccount:
    """Cash available or restricted at one legal account, with an FX bridge."""

    account: CashAccount
    restricted: bool
    opening_native_minor: int
    closing_native_minor: int
    translated: CashTranslation


@dataclass(frozen=True, slots=True)
class ConsolidatedEntity:
    """Closing economic ownership and cash for a fully consolidated entity."""

    entity_id: str
    parent_fraction: Fraction
    cash: CashTranslation

    @property
    def parent_attributed_cash_minor(self) -> Fraction:
        """Return the parent's economic share of closing cash."""
        return self.cash.closing_minor * self.parent_fraction

    @property
    def noncontrolling_attributed_cash_minor(self) -> Fraction:
        """Return the residual economic share of closing cash."""
        return self.cash.closing_minor * (1 - self.parent_fraction)


@dataclass(frozen=True, slots=True)
class ConsolidatedCashPosting:
    """A legal-account posting valued at its settlement date."""

    posting: CashPosting
    reporting_minor: Fraction
    eliminated: bool
    withholding: bool


@dataclass(frozen=True, slots=True)
class CashElimination:
    """Matched internal cash legs removed from group settled flow."""

    event_id: str
    on: date
    kind: Literal["draw", "principal", "interest", "dividend", "reserve"]
    payer: CashAccount
    recipient: CashAccount
    amount_native_minor: int
    amount_reporting_minor: Fraction


@dataclass(frozen=True, slots=True)
class ConsolidatedDebt:
    """Closing principal and whether it is payable, receivable or eliminated."""

    debt: GroupDebt
    closing_native_minor: int
    closing_reporting_minor: Fraction
    treatment: Literal["payable", "receivable", "eliminated"]


@dataclass(frozen=True, slots=True)
class TranslationReserveBalance:
    """Roll-forward of a supplied reserve including the entity's cash FX effect."""

    supplied: TranslationReserveInput
    cash_fx_minor: Fraction

    @property
    def closing_minor(self) -> Fraction:
        """Return opening reserve plus supplied other translation and cash FX."""
        return (
            self.supplied.opening_minor
            + self.supplied.other_translation_minor
            + self.cash_fx_minor
        )


@dataclass(frozen=True, slots=True)
class PortfolioConsolidation:
    """Group cash and auditable legal-account, ownership and elimination detail."""

    parent_id: str
    reporting_currency: str
    start: date
    end: date
    cash: CashTranslation
    accounts: tuple[ConsolidatedAccount, ...]
    entities: tuple[ConsolidatedEntity, ...]
    debt: tuple[ConsolidatedDebt, ...]
    postings: tuple[ConsolidatedCashPosting, ...]
    cash_eliminations: tuple[CashElimination, ...]
    tax_leakage_minor: Fraction
    translation_reserves: tuple[TranslationReserveBalance, ...]

    @property
    def group_unrestricted_cash_minor(self) -> Fraction:
        """Return consolidated closing cash excluding restricted accounts."""
        return sum(
            (
                row.translated.closing_minor
                for row in self.accounts
                if not row.restricted
            ),
            start=Fraction(),
        )

    @property
    def parent_unrestricted_cash_minor(self) -> Fraction:
        """Return translated unrestricted cash already in the parent's accounts."""
        return sum(
            (
                row.translated.closing_minor
                for row in self.accounts
                if row.account.entity_id == self.parent_id and not row.restricted
            ),
            start=Fraction(),
        )


PortfolioEvent = GroupFundingEvent | CashPosting | DividendWithholding
DividendRoute = tuple[CashAccount, CashAccount]


def _controlled(ownership: GroupOwnership, parent: str, on: date) -> set[str]:
    children: defaultdict[str, list[str]] = defaultdict(list)
    for interest in ownership.interests_at(on):
        if interest.control == "sole":
            children[interest.owner_id].append(interest.owned_id)
    included = {parent}
    pending = [parent]
    while pending:
        for child in children[pending.pop()]:
            included.add(child)
            pending.append(child)
    return included


def _closing_ownership(
    ownership: GroupOwnership, parent: str, start: date, end: date
) -> dict[str, Fraction]:
    if not any(entity.entity_id == parent for entity in ownership.entities):
        raise ValueError("The consolidation parent must be a declared entity.")
    included = _controlled(ownership, parent, start)
    dates = {
        on
        for interest in ownership.interests
        for on in (interest.start, interest.end)
        if on is not None and start < on <= end
    }
    for on in sorted(dates):
        if _controlled(ownership, parent, on) != included:
            raise ValueError(
                f"Consolidation perimeter changes on {on}. Split the period."
            )
    # Economic interests may pass through a declared unconsolidated entity.
    graph: TopologicalSorter[str] = TopologicalSorter()
    incoming: defaultdict[str, list[tuple[str, Fraction]]] = defaultdict(list)
    graph.add(parent)
    for interest in ownership.interests_at(end):
        graph.add(interest.owned_id, interest.owner_id)
        incoming[interest.owned_id].append((interest.owner_id, interest.fraction))
    shares: dict[str, Fraction] = {}
    for entity in graph.static_order():
        shares[entity] = (
            Fraction(1)
            if entity == parent
            else sum(
                (shares[owner] * fraction for owner, fraction in incoming[entity]),
                start=Fraction(),
            )
        )
    return {entity: shares[entity] for entity in sorted(included)}


@dataclass(frozen=True, slots=True)
class _ReportingFX:
    rates: FxRates
    currency: str

    def convert(self, minor: int, currency: str, on: date) -> Fraction:
        if minor == 0:
            return Fraction()
        return minor * Fraction(str(self.rates.rate(currency, self.currency, on)))


class _ConsolidationLedger:
    def __init__(
        self,
        funding: _SettlementLedger,
        limits: Iterable[RepatriationLimit],
        members: set[str],
        fx: _ReportingFX,
    ) -> None:
        self.funding = funding
        self.members = members
        self.fx = fx
        self.limits: dict[DividendRoute, int] = {}
        for limit in limits:
            if not isinstance(limit, RepatriationLimit):
                raise ValueError("Expected a RepatriationLimit.")
            route = limit.payer, limit.recipient
            if any(account not in funding.accounts for account in route):
                raise ValueError("A capped route requires declared accounts.")
            if route in self.limits:
                raise ValueError("Duplicate dividend cap for a payment route.")
            self.limits[route] = limit.maximum_minor
        self.gross: defaultdict[DividendRoute, int] = defaultdict(int)
        self.net_dividends: dict[str, tuple[date, DividendRoute]] = {}
        self.withheld: set[str] = set()
        self.postings: list[CashPosting] = []
        self.translated: defaultdict[CashAccount, Fraction] = defaultdict(Fraction)
        self.translated_postings: list[ConsolidatedCashPosting] = []
        self.eliminations: list[CashElimination] = []
        self.tax = Fraction()

    def _record_gross(self, route: DividendRoute, minor: int) -> None:
        self.gross[route] += minor
        limit = self.limits.get(route)
        if limit is not None and self.gross[route] > limit:
            raise ValueError(
                f"Gross dividends exceed the repatriation cap for {route!r}."
            )

    def _withhold(self, event: DividendWithholding) -> CashPosting:
        if event.dividend_id in self.withheld:
            raise ValueError("Duplicate withholding for the same net dividend.")
        dividend = self.net_dividends.get(event.dividend_id)
        if dividend is None or dividend[0] != event.on:
            raise ValueError(
                "Withholding requires an earlier net dividend on the same date."
            )
        _, route = dividend
        payer, _ = route
        self._record_gross(route, event.amount_minor)
        self.withheld.add(event.dividend_id)
        posting = CashPosting(
            f"{event.event_id}:out", payer, event.on, -event.amount_minor
        )
        self.funding._apply(posting, event.event_id)
        if payer.entity_id in self.members:
            self.tax += self.fx.convert(event.amount_minor, payer.currency, event.on)
        return posting

    def settle(self, event: PortfolioEvent, event_id: str) -> None:
        eliminated = False
        postings: tuple[CashPosting, ...]
        if isinstance(event, CashPosting):
            if event.transfer_id is not None:
                raise ValueError("External cash postings cannot declare transfer IDs.")
            self.funding._apply(event, event_id)
            postings = (event,)
        elif isinstance(event, DividendWithholding):
            postings = (self._withhold(event),)
        else:
            postings = self.funding.settle(event).postings
            if isinstance(event, DividendPayment) and event.recipient is not None:
                route = event.payer, event.recipient
                self._record_gross(route, event.amount_minor)
                self.net_dividends[event_id] = event.on, route
            if len(postings) == 2 and all(
                row.account.entity_id in self.members for row in postings
            ):
                eliminated = True
                outgoing, incoming = postings
                kind = (
                    event.kind
                    if isinstance(event, DebtMovement)
                    else "dividend"
                    if isinstance(event, DividendPayment)
                    else "reserve"
                )
                amount = incoming.amount_minor
                self.eliminations.append(
                    CashElimination(
                        event_id,
                        event.on,
                        kind,
                        outgoing.account,
                        incoming.account,
                        amount,
                        self.fx.convert(amount, incoming.account.currency, event.on),
                    )
                )
        self.postings.extend(postings)
        for posting in postings:
            if posting.account.entity_id in self.members:
                translated = self.fx.convert(
                    posting.amount_minor, posting.account.currency, posting.on
                )
                self.translated[posting.account] += translated
                self.translated_postings.append(
                    ConsolidatedCashPosting(
                        posting,
                        translated,
                        eliminated,
                        isinstance(event, DividendWithholding),
                    )
                )


def _sum_cash(rows: Iterable[CashTranslation]) -> CashTranslation:
    opening = settled = closing = Fraction()
    for row in rows:
        opening += row.opening_minor
        settled += row.settled_minor
        closing += row.closing_minor
    return CashTranslation(opening, settled, closing)


def _ordered_events(
    events: Iterable[PortfolioEvent], start: date, end: date
) -> Iterable[tuple[PortfolioEvent, str]]:
    seen: set[str] = set()
    previous = start
    for event in events:
        if isinstance(event, CashPosting):
            event_id = event.posting_id
        elif isinstance(
            event, (DebtMovement, DividendPayment, ReserveDeposit, DividendWithholding)
        ):
            event_id = event.event_id
        else:
            raise ValueError("Expected a portfolio event.")
        if not previous <= event.on <= end:
            raise ValueError(
                "Portfolio events must be in period and in settlement order."
            )
        if event_id in seen:
            raise ValueError(f"Duplicate portfolio event ID {event_id!r}.")
        yield event, event_id
        previous = event.on
        seen.add(event_id)


def _cash_balances(
    ledger: _ConsolidationLedger,
    shares: dict[str, Fraction],
    start: date,
    end: date,
) -> tuple[tuple[ConsolidatedAccount, ...], dict[str, ConsolidatedEntity]]:
    funding, rates = ledger.funding, ledger.fx
    balances = reconcile_cash(funding.opening, ledger.postings, start=start, end=end)
    account_rows = tuple(
        ConsolidatedAccount(
            row.account,
            funding.accounts[row.account].restricted,
            row.opening_minor,
            row.closing_minor,
            CashTranslation(
                rates.convert(row.opening_minor, row.account.currency, start),
                ledger.translated[row.account],
                rates.convert(row.closing_minor, row.account.currency, end),
            ),
        )
        for row in balances
        if row.account.entity_id in shares
    )
    by_entity: defaultdict[str, list[CashTranslation]] = defaultdict(list)
    for account in account_rows:
        by_entity[account.account.entity_id].append(account.translated)
    entity_rows = {
        entity: ConsolidatedEntity(entity, share, _sum_cash(by_entity[entity]))
        for entity, share in shares.items()
    }
    return account_rows, entity_rows


def _closing_debt(
    funding: _SettlementLedger, members: set[str], rates: _ReportingFX, end: date
) -> tuple[ConsolidatedDebt, ...]:
    debt_rows = []
    for debt_id, debt in sorted(funding.debts.items()):
        borrower_in = debt.borrower_id in members
        lender_in = debt.lender_id is not None and debt.lender_id in members
        if borrower_in or lender_in:
            principal = funding.principal[debt_id]
            treatment: Literal["payable", "receivable", "eliminated"]
            if borrower_in and lender_in:
                treatment = "eliminated"
            else:
                treatment = "payable" if borrower_in else "receivable"
            debt_rows.append(
                ConsolidatedDebt(
                    debt,
                    principal,
                    rates.convert(principal, debt.currency, end),
                    treatment,
                )
            )

    return tuple(debt_rows)


def _translation_reserves(
    translation_reserves: Iterable[TranslationReserveInput],
    entity_rows: dict[str, ConsolidatedEntity],
) -> tuple[TranslationReserveBalance, ...]:
    reserves: dict[str, TranslationReserveBalance] = {}
    for reserve in translation_reserves:
        if (
            not isinstance(reserve, TranslationReserveInput)
            or reserve.entity_id not in entity_rows
        ):
            raise ValueError(
                "Translation reserve inputs require a consolidated entity."
            )
        if reserve.entity_id in reserves:
            raise ValueError("Duplicate translation reserve input.")
        reserves[reserve.entity_id] = TranslationReserveBalance(
            reserve, entity_rows[reserve.entity_id].cash.cash_fx_minor
        )
    return tuple(reserves[key] for key in sorted(reserves))


def consolidate_portfolio(
    ownership: GroupOwnership,
    accounts: Iterable[GroupAccount],
    debts: Iterable[GroupDebt],
    events: Iterable[PortfolioEvent],
    *,
    parent_id: str,
    reporting_currency: str,
    fx: FxRates,
    start: date,
    end: date,
    repatriation_limits: Iterable[RepatriationLimit] = (),
    translation_reserves: Iterable[TranslationReserveInput] = (),
) -> PortfolioConsolidation:
    """Settle and translate a group with a stable sole-control perimeter.

    Supply funding instructions in settlement order together with external cash
    postings and any explicit dividend withholding. Within each date, input
    order determines legal-account liquidity. FX uses the start, settlement
    and closing dates with no rounding to whole reporting minor units.
    """
    if not isinstance(ownership, GroupOwnership) or not isinstance(fx, FxRates):
        raise ValueError("GroupOwnership and FxRates are required.")
    _require_id(parent_id, "Consolidation parent ID")
    _require_currency(reporting_currency)
    _require_date(start, "Consolidation start")
    _require_date(end, "Consolidation end")
    if end < start:
        raise ValueError("Consolidation end precedes its start.")

    shares = _closing_ownership(ownership, parent_id, start, end)
    members = set(shares)
    rates = _ReportingFX(fx, reporting_currency)
    funding = _SettlementLedger(ownership, accounts, debts)
    ledger = _ConsolidationLedger(funding, repatriation_limits, members, rates)
    for event, event_id in _ordered_events(events, start, end):
        ledger.settle(event, event_id)

    account_rows, entity_rows = _cash_balances(ledger, shares, start, end)
    return PortfolioConsolidation(
        parent_id,
        reporting_currency,
        start,
        end,
        _sum_cash(row.cash for row in entity_rows.values()),
        account_rows,
        tuple(entity_rows.values()),
        _closing_debt(funding, members, rates, end),
        tuple(ledger.translated_postings),
        tuple(ledger.eliminations),
        ledger.tax,
        _translation_reserves(translation_reserves, entity_rows),
    )
