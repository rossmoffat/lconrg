"""Dated legal ownership and funding cash movements in native currencies."""

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from fractions import Fraction
from graphlib import CycleError, TopologicalSorter
from typing import Literal

from .cash import (
    CashAccount,
    CashBalance,
    CashPosting,
    _minor_units,
    _require_id,
    reconcile_cash,
)
from .dated import _require_date
from .fx import _require_currency


@dataclass(frozen=True, slots=True)
class GroupEntity:
    """A legal entity with a stable identifier, role and functional currency."""

    entity_id: str
    kind: Literal["company", "holding_company", "joint_venture"]
    functional_currency: str

    def __post_init__(self) -> None:
        """Validate the declared legal entity dimensions."""
        _require_id(self.entity_id, "Entity ID")
        if self.kind not in ("company", "holding_company", "joint_venture"):
            raise ValueError("Unknown group entity kind.")
        _require_currency(self.functional_currency)


@dataclass(frozen=True, slots=True)
class OwnershipInterest:
    """A direct economic interest and separately declared control.

    Effective from `start` inclusive until `end` exclusive. An omitted end
    leaves the interest open. A residual share can be held outside the model.
    """

    owner_id: str
    owned_id: str
    fraction: Fraction
    start: date
    end: date | None = None
    control: Literal["none", "sole", "joint"] = "none"

    def __post_init__(self) -> None:
        """Validate ownership dimensions, exact fractions and effective dates."""
        _require_id(self.owner_id, "Owner ID")
        _require_id(self.owned_id, "Owned entity ID")
        if self.owner_id == self.owned_id:
            raise ValueError("An entity cannot own itself.")
        if not isinstance(self.fraction, Fraction) or not 0 < self.fraction <= 1:
            raise ValueError("Ownership requires an exact Fraction in (0, 1].")
        _require_date(self.start, "Ownership start")
        if self.end is not None:
            _require_date(self.end, "Ownership end")
            if self.end <= self.start:
                raise ValueError("Ownership end must follow its start.")
        if self.control not in ("none", "sole", "joint"):
            raise ValueError("Unknown ownership control declaration.")


@dataclass(frozen=True, slots=True)
class GroupOwnership:
    """Validated legal entities and dated direct ownership declarations."""

    entities: tuple[GroupEntity, ...]
    interests: tuple[OwnershipInterest, ...]

    def __post_init__(self) -> None:
        """Validate the ownership graph at every effective change."""
        entities = tuple(self.entities)
        interests = tuple(self.interests)
        if not entities or any(not isinstance(e, GroupEntity) for e in entities):
            raise ValueError("Ownership requires one or more GroupEntity objects.")
        entity_ids = {entity.entity_id for entity in entities}
        if len(entity_ids) != len(entities):
            raise ValueError("Duplicate group entity ID.")
        _validate_ownership(interests, entity_ids)
        object.__setattr__(self, "entities", entities)
        object.__setattr__(self, "interests", interests)

    def interests_at(self, on: date) -> tuple[OwnershipInterest, ...]:
        """Return direct interests effective on the given civil date."""
        _require_date(on, "Ownership query date")
        return tuple(
            interest
            for interest in self.interests
            if interest.start <= on and (interest.end is None or on < interest.end)
        )


def _validate_ownership(
    interests: tuple[OwnershipInterest, ...], entity_ids: set[str]
) -> None:
    begins: defaultdict[date, list[OwnershipInterest]] = defaultdict(list)
    ends: defaultdict[date, list[OwnershipInterest]] = defaultdict(list)
    for interest in interests:
        if not isinstance(interest, OwnershipInterest):
            raise ValueError("Expected an OwnershipInterest.")
        if {interest.owner_id, interest.owned_id} - entity_ids:
            raise ValueError("Ownership refers to an undeclared entity.")
        begins[interest.start].append(interest)
        if interest.end is not None:
            ends[interest.end].append(interest)

    active: dict[tuple[str, str], OwnershipInterest] = {}
    for on in sorted(begins.keys() | ends.keys()):
        for interest in ends.get(on, ()):
            del active[interest.owner_id, interest.owned_id]
        for interest in begins.get(on, ()):
            key = (interest.owner_id, interest.owned_id)
            if key in active:
                raise ValueError(f"Overlapping ownership for {key!r} on {on}.")
            active[key] = interest
        _validate_active_interests(active.values(), on)


def _validate_active_interests(
    interests: Iterable[OwnershipInterest], on: date
) -> None:
    interests_by_entity: defaultdict[str, list[OwnershipInterest]] = defaultdict(list)
    graph: TopologicalSorter[str] = TopologicalSorter()
    for interest in interests:
        interests_by_entity[interest.owned_id].append(interest)
        graph.add(interest.owned_id, interest.owner_id)
    for entity_id, direct in interests_by_entity.items():
        if sum(interest.fraction for interest in direct) > 1:
            raise ValueError(f"Ownership of {entity_id!r} exceeds 100% on {on}.")
        controls = [
            interest.control for interest in direct if interest.control != "none"
        ]
        if "sole" in controls and len(controls) > 1:
            raise ValueError(f"Conflicting control of {entity_id!r} on {on}.")
    try:
        graph.prepare()
    except CycleError as exc:
        raise ValueError(f"Circular ownership on {on}.") from exc


def _amount(value: int, label: str, *, minimum: int = 0) -> int:
    amount = _minor_units(value, label)
    if amount < minimum:
        raise ValueError(f"{label} must be at least {minimum} minor units.")
    return amount


def _accounts(*accounts: CashAccount) -> None:
    if any(not isinstance(account, CashAccount) for account in accounts):
        raise ValueError("Group funding accounts must be CashAccount objects.")


@dataclass(frozen=True, slots=True)
class GroupAccount:
    """Opening native-currency cash, with an optional debit restriction."""

    account: CashAccount
    opening_minor: int = 0
    restricted: bool = False

    def __post_init__(self) -> None:
        """Validate account identity, restriction and nonnegative opening cash."""
        _accounts(self.account)
        object.__setattr__(
            self, "opening_minor", _amount(self.opening_minor, "Opening cash")
        )
        if not isinstance(self.restricted, bool):
            raise ValueError("Account restriction must be a boolean.")


@dataclass(frozen=True, slots=True)
class GroupDebt:
    """Principal position for a facility of one legal borrower.

    A supplied lender ID identifies an intercompany loan. An omitted lender
    identifies external debt. Amounts are in the facility currency.
    """

    debt_id: str
    borrower_id: str
    currency: str
    opening_principal_minor: int = 0
    lender_id: str | None = None

    def __post_init__(self) -> None:
        """Validate the parties, currency and opening principal."""
        _require_id(self.debt_id, "Debt ID")
        _require_id(self.borrower_id, "Borrower ID")
        _require_currency(self.currency)
        if self.lender_id is not None:
            _require_id(self.lender_id, "Lender ID")
            if self.lender_id == self.borrower_id:
                raise ValueError("An entity cannot lend to itself.")
        principal = _amount(self.opening_principal_minor, "Opening principal")
        object.__setattr__(self, "opening_principal_minor", principal)


def _event(event_id: str, on: date, amount: int) -> int:
    _require_id(event_id, "Funding event ID")
    _require_date(on, "Funding settlement date")
    return _amount(amount, "Funding amount", minimum=1)


@dataclass(frozen=True, slots=True)
class DebtMovement:
    """A settled draw, principal repayment or cash interest payment."""

    event_id: str
    on: date
    debt_id: str
    kind: Literal["draw", "principal", "interest"]
    borrower_account: CashAccount
    amount_minor: int
    lender_account: CashAccount | None = None

    def __post_init__(self) -> None:
        """Validate the event, movement kind and account types."""
        amount = _event(self.event_id, self.on, self.amount_minor)
        object.__setattr__(self, "amount_minor", amount)
        _require_id(self.debt_id, "Debt ID")
        if self.kind not in ("draw", "principal", "interest"):
            raise ValueError("Unknown debt movement kind.")
        _accounts(self.borrower_account)
        if self.lender_account is not None:
            _accounts(self.lender_account)


@dataclass(frozen=True, slots=True)
class DividendPayment:
    """An instructed cash dividend, with no recipient account for external owners."""

    event_id: str
    on: date
    entitled_on: date
    payer: CashAccount
    recipient: CashAccount | None
    amount_minor: int

    def __post_init__(self) -> None:
        """Validate event dimensions and the supplied ownership record date."""
        amount = _event(self.event_id, self.on, self.amount_minor)
        object.__setattr__(self, "amount_minor", amount)
        _require_date(self.entitled_on, "Dividend ownership record date")
        if self.entitled_on > self.on:
            raise ValueError("Dividend ownership record date follows settlement.")
        _accounts(self.payer)
        if self.recipient is not None:
            _accounts(self.recipient)


@dataclass(frozen=True, slots=True)
class ReserveDeposit:
    """An instructed deposit into a restricted account of the same entity."""

    event_id: str
    on: date
    source: CashAccount
    reserve: CashAccount
    amount_minor: int

    def __post_init__(self) -> None:
        """Validate the event, party and currency."""
        amount = _event(self.event_id, self.on, self.amount_minor)
        object.__setattr__(self, "amount_minor", amount)
        _accounts(self.source, self.reserve)
        if self.source == self.reserve or (
            self.source.entity_id != self.reserve.entity_id
            or self.source.currency != self.reserve.currency
        ):
            raise ValueError(
                "Reserve deposit requires distinct same-entity, same-currency accounts."
            )


GroupFundingEvent = DebtMovement | DividendPayment | ReserveDeposit


@dataclass(frozen=True, slots=True)
class GroupFundingSettlement:
    """One submitted event together with all of its generated cash postings."""

    event: GroupFundingEvent
    postings: tuple[CashPosting, ...]


@dataclass(frozen=True, slots=True)
class GroupDebtBalance:
    """The facility terms including opening principal and the closing principal."""

    debt: GroupDebt
    closing_principal_minor: int


@dataclass(frozen=True, slots=True)
class GroupFundingResult:
    """Entity-level settlement trail, cash balances and debt by facility."""

    accounts: tuple[GroupAccount, ...]
    cash: tuple[CashBalance, ...]
    debt: tuple[GroupDebtBalance, ...]
    settlements: tuple[GroupFundingSettlement, ...]

    @property
    def postings(self) -> tuple[CashPosting, ...]:
        """Return the cash postings in settlement order."""
        return tuple(
            posting
            for settlement in self.settlements
            for posting in settlement.postings
        )


def _cash_postings(
    event: GroupFundingEvent, payer: CashAccount | None, recipient: CashAccount | None
) -> tuple[CashPosting, ...]:
    transfer = event.event_id if payer is not None and recipient is not None else None
    postings = []
    if payer is not None:
        postings.append(
            CashPosting(
                f"{event.event_id}:out",
                payer,
                event.on,
                -event.amount_minor,
                transfer_id=transfer,
            )
        )
    if recipient is not None:
        postings.append(
            CashPosting(
                f"{event.event_id}:in",
                recipient,
                event.on,
                event.amount_minor,
                transfer_id=transfer,
            )
        )
    return tuple(postings)


def _settle_debt(
    event: DebtMovement,
    debts: dict[str, GroupDebt],
    principal: dict[str, int],
) -> tuple[CashPosting, ...]:
    debt = debts.get(event.debt_id)
    if debt is None:
        raise ValueError(f"No declared debt {event.debt_id!r}.")
    borrower, lender = event.borrower_account, event.lender_account
    if (borrower.entity_id, borrower.currency) != (debt.borrower_id, debt.currency):
        raise ValueError(f"Wrong borrower account for debt {event.debt_id!r}.")
    if debt.lender_id is None:
        if lender is not None:
            raise ValueError(
                f"External debt {event.debt_id!r} cannot have a group lender account."
            )
    elif lender is None or (lender.entity_id, lender.currency) != (
        debt.lender_id,
        debt.currency,
    ):
        raise ValueError(f"Wrong lender account for debt {event.debt_id!r}.")
    if event.kind == "draw":
        principal[event.debt_id] += event.amount_minor
        return _cash_postings(event, lender, borrower)
    if event.kind == "principal":
        if event.amount_minor > principal[event.debt_id]:
            raise ValueError(f"Repayment exceeds principal of debt {event.debt_id!r}.")
        principal[event.debt_id] -= event.amount_minor
    return _cash_postings(event, borrower, lender)


def _settle_dividend(
    event: DividendPayment, ownership: GroupOwnership
) -> tuple[CashPosting, ...]:
    interests = tuple(
        interest
        for interest in ownership.interests_at(event.entitled_on)
        if interest.owned_id == event.payer.entity_id
    )
    recipient = event.recipient
    if recipient is None:
        if sum(interest.fraction for interest in interests) >= 1:
            raise ValueError(
                f"Dividend {event.event_id!r} has no external ownership share."
            )
    else:
        if event.payer.currency != recipient.currency:
            raise ValueError("Dividend cash legs require the same native currency.")
        if not any(interest.owner_id == recipient.entity_id for interest in interests):
            raise ValueError(
                f"Dividend {event.event_id!r} requires a direct owner "
                "on its record date."
            )
    return _cash_postings(event, event.payer, recipient)


def _positions(
    ownership: GroupOwnership,
    accounts: Iterable[GroupAccount],
    debts: Iterable[GroupDebt],
) -> tuple[dict[CashAccount, GroupAccount], dict[str, GroupDebt]]:
    entity_ids = {entity.entity_id for entity in ownership.entities}
    account_index: dict[CashAccount, GroupAccount] = {}
    for row in accounts:
        if not isinstance(row, GroupAccount) or row.account.entity_id not in entity_ids:
            raise ValueError("Group accounts must belong to declared legal entities.")
        if row.account in account_index:
            raise ValueError(f"Duplicate group account {row.account!r}.")
        account_index[row.account] = row
    return account_index, _debt_positions(debts, entity_ids)


def _debt_positions(
    debts: Iterable[GroupDebt], entity_ids: set[str]
) -> dict[str, GroupDebt]:
    debt_index: dict[str, GroupDebt] = {}
    for debt in debts:
        if not isinstance(debt, GroupDebt) or debt.borrower_id not in entity_ids:
            raise ValueError("Group debt requires a declared borrower.")
        if debt.lender_id is not None and debt.lender_id not in entity_ids:
            raise ValueError("Intercompany debt requires a declared lender.")
        if debt.debt_id in debt_index:
            raise ValueError(f"Duplicate debt ID {debt.debt_id!r}.")
        debt_index[debt.debt_id] = debt
    return debt_index


class _SettlementLedger:
    def __init__(
        self,
        ownership: GroupOwnership,
        accounts: Iterable[GroupAccount],
        debts: Iterable[GroupDebt],
    ) -> None:
        self.ownership = ownership
        self.accounts, self.debts = _positions(ownership, accounts, debts)
        self.opening = {
            account: row.opening_minor for account, row in self.accounts.items()
        }
        self.available = dict(self.opening)
        self.principal = {
            debt_id: debt.opening_principal_minor
            for debt_id, debt in self.debts.items()
        }

    def settle(self, event: GroupFundingEvent) -> GroupFundingSettlement:
        if isinstance(event, DebtMovement):
            postings = _settle_debt(event, self.debts, self.principal)
        elif isinstance(event, DividendPayment):
            postings = _settle_dividend(event, self.ownership)
        else:
            reserve = self.accounts.get(event.reserve)
            if reserve is None or not reserve.restricted:
                raise ValueError(
                    "Reserve deposits require a declared restricted recipient account."
                )
            postings = _cash_postings(event, event.source, event.reserve)
        for posting in postings:
            self._apply(posting, event.event_id)
        return GroupFundingSettlement(event, postings)

    def _apply(self, posting: CashPosting, event_id: str) -> None:
        position = self.accounts.get(posting.account)
        if position is None:
            raise ValueError(f"Funding event {event_id!r} uses an undeclared account.")
        if posting.amount_minor < 0 and position.restricted:
            raise ValueError(f"Funding event {event_id!r} debits a restricted account.")
        balance = self.available[posting.account] + posting.amount_minor
        if balance < 0:
            raise ValueError(
                f"Insufficient cash in the paying account for {event_id!r}."
            )
        self.available[posting.account] = balance


def _settlement_order(
    events: Iterable[GroupFundingEvent], start: date, end: date
) -> Iterable[GroupFundingEvent]:
    seen: set[str] = set()
    previous = start
    for event in events:
        if not isinstance(event, (DebtMovement, DividendPayment, ReserveDeposit)):
            raise ValueError("Expected a group funding event.")
        if not start <= event.on <= end:
            raise ValueError(f"Funding event {event.event_id!r} is outside the period.")
        if event.on < previous:
            raise ValueError("Funding events must be supplied in settlement order.")
        if event.event_id in seen:
            raise ValueError(f"Duplicate funding event ID {event.event_id!r}.")
        previous = event.on
        seen.add(event.event_id)
        yield event


def settle_group_funding(
    ownership: GroupOwnership,
    accounts: Iterable[GroupAccount],
    debts: Iterable[GroupDebt],
    events: Iterable[GroupFundingEvent],
    *,
    start: date,
    end: date,
) -> GroupFundingResult:
    """Settle instructed funding events in an inclusive period.

    Within a day, the supplied event order determines liquidity. Accounts
    cannot overdraw or use another account's balance. Restricted accounts
    accept credits and cannot be debited in this model. Transfers are native
    currency only. Every intercompany movement has two equal and opposite
    legs on the same day. An invalid event rejects the entire input.
    """
    if not isinstance(ownership, GroupOwnership):
        raise ValueError("A GroupOwnership declaration is required.")
    _require_date(start, "Funding period start")
    _require_date(end, "Funding period end")
    if end < start:
        raise ValueError("Funding period end precedes its start.")
    ledger = _SettlementLedger(ownership, accounts, debts)
    settlements = tuple(
        ledger.settle(event) for event in _settlement_order(events, start, end)
    )
    cash = reconcile_cash(
        ledger.opening,
        (posting for settlement in settlements for posting in settlement.postings),
        start=start,
        end=end,
    )
    debt = tuple(
        GroupDebtBalance(ledger.debts[debt_id], ledger.principal[debt_id])
        for debt_id in sorted(ledger.debts)
    )
    return GroupFundingResult(
        tuple(ledger.accounts[balance.account] for balance in cash),
        cash,
        debt,
        settlements,
    )
