"""Allocate project-company cash to debt, reserves and distributions."""

from bisect import bisect_left
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from itertools import pairwise
from typing import Literal

from .cash import (
    CashAccount,
    CashBalance,
    CashPosting,
    _minor_units,
    _require_id,
    _validate_postings,
)
from .dated import _require_date


def _nonnegative(value: int, label: str) -> int:
    amount = _minor_units(value, label)
    if amount < 0:
        raise ValueError(f"{label} must be nonnegative.")
    return amount


def _cash_postings(entries: Iterable[CashPosting]) -> tuple[CashPosting, ...]:
    postings = tuple(entries)
    if any(not isinstance(posting, CashPosting) for posting in postings):
        raise ValueError("Finance cash inputs require CashPosting objects.")
    return postings


@dataclass(frozen=True, slots=True)
class FinanceCashFlows:
    """Dated operating cash postings on the unrestricted project account."""

    receipts: tuple[CashPosting, ...] = ()
    operating_costs: tuple[CashPosting, ...] = ()
    working_capital: tuple[CashPosting, ...] = ()
    taxes: tuple[CashPosting, ...] = ()
    maintenance: tuple[CashPosting, ...] = ()

    def __post_init__(self) -> None:
        """Snapshot each category so inputs can be read repeatedly."""
        for name in (
            "receipts",
            "operating_costs",
            "working_capital",
            "taxes",
            "maintenance",
        ):
            object.__setattr__(self, name, _cash_postings(getattr(self, name)))

    def _groups(self) -> tuple[tuple[CashPosting, ...], ...]:
        return (
            self.receipts,
            self.operating_costs,
            self.working_capital,
            self.taxes,
            self.maintenance,
        )


@dataclass(frozen=True, slots=True)
class FinanceFacility:
    """Facility cash service due in local currency, with lowest rank paid first.

    Senior facilities form the first tier. Junior and shareholder loans share
    the second tier. Priority is unique within each tier.
    """

    facility_id: str
    tier: Literal["senior", "junior", "shareholder"]
    priority: int
    service: tuple[CashPosting, ...] = ()
    opening_arrears_minor: int = 0

    def __post_init__(self) -> None:
        """Validate priority, tier and arrears."""
        _require_id(self.facility_id, "Facility ID")
        if self.tier not in ("senior", "junior", "shareholder"):
            raise ValueError("Facility tier must be senior, junior or shareholder.")
        _nonnegative(self.priority, "Facility priority")
        _nonnegative(self.opening_arrears_minor, "Opening arrears")
        service = _cash_postings(self.service)
        if any(posting.amount_minor >= 0 for posting in service):
            raise ValueError("Facility service requires negative cash postings.")
        object.__setattr__(self, "service", service)


@dataclass(frozen=True, slots=True)
class FinanceReserve:
    """Restricted account and opening balance, with lowest rank used first."""

    account: CashAccount
    priority: int
    opening_minor: int = 0

    def __post_init__(self) -> None:
        """Validate the opening position."""
        if not isinstance(self.account, CashAccount):
            raise ValueError("Reserve account must be a CashAccount.")
        _nonnegative(self.priority, "Reserve priority")
        _nonnegative(self.opening_minor, "Reserve opening balance")


@dataclass(frozen=True, slots=True)
class ReserveRequirement:
    """Closing reserve target and maximum authorized senior draw this period."""

    account: CashAccount
    target_minor: int
    draw_limit_minor: int = 0

    def __post_init__(self) -> None:
        """Validate required funding and authorized support."""
        if not isinstance(self.account, CashAccount):
            raise ValueError("Reserve account must be a CashAccount.")
        _nonnegative(self.target_minor, "Reserve target")
        _nonnegative(self.draw_limit_minor, "Reserve draw limit")


@dataclass(frozen=True, slots=True)
class FinancePeriod:
    """Inclusive closing date and supplied reserve and distribution terms."""

    end: date
    reserves: tuple[ReserveRequirement, ...] = ()
    distribution_request_minor: int = 0
    distribution_limit_minor: int = 0
    distribution_cash_floor_minor: int = 0

    def __post_init__(self) -> None:
        """Validate the date and distribution terms."""
        _require_date(self.end, "Finance period end")
        _nonnegative(self.distribution_request_minor, "Distribution request")
        _nonnegative(self.distribution_limit_minor, "Distribution limit")
        _nonnegative(self.distribution_cash_floor_minor, "Distribution cash floor")
        reserves = tuple(self.reserves)
        if any(not isinstance(rule, ReserveRequirement) for rule in reserves):
            raise ValueError("Period reserve rules require ReserveRequirement objects.")
        object.__setattr__(self, "reserves", reserves)


@dataclass(frozen=True, slots=True)
class FinanceFacilityResult:
    """Scheduled local service, actual payments and arrears for a facility."""

    facility_id: str
    tier: Literal["senior", "junior", "shareholder"]
    priority: int
    opening_arrears_minor: int
    scheduled_minor: int
    paid_from_cash_minor: int
    paid_from_reserves_minor: int

    @property
    def paid_minor(self) -> int:
        """Return actual service from unrestricted and restricted cash."""
        return self.paid_from_cash_minor + self.paid_from_reserves_minor

    @property
    def closing_arrears_minor(self) -> int:
        """Return due but unpaid service carried into the next period."""
        return self.opening_arrears_minor + self.scheduled_minor - self.paid_minor


@dataclass(frozen=True, slots=True)
class FinanceReserveResult:
    """Restricted balance and target for a reserve account."""

    balance: CashBalance
    target_minor: int

    @property
    def shortfall_minor(self) -> int:
        """Return the unfunded part of the closing target."""
        return max(0, self.target_minor - self.balance.closing_minor)


@dataclass(frozen=True, slots=True)
class FinancePeriodResult:
    """Dated operating cash and financing allocation in nominal minor units."""

    start: date
    end: date
    cash: CashBalance
    receipts_minor: int
    operating_costs_minor: int
    working_capital_minor: int
    taxes_minor: int
    maintenance_minor: int
    facilities: tuple[FinanceFacilityResult, ...]
    reserves: tuple[FinanceReserveResult, ...]
    distribution_request_minor: int
    distribution_paid_minor: int

    @property
    def cfads_minor(self) -> int:
        """Return period cash flow available for debt service before financing."""
        return (
            self.receipts_minor
            + self.operating_costs_minor
            + self.working_capital_minor
            + self.taxes_minor
            + self.maintenance_minor
        )

    @property
    def liquidity_shortfall_minor(self) -> int:
        """Return the outstanding projected operating cash deficit."""
        return max(0, -self.cash.closing_minor)

    @property
    def distribution_unpaid_minor(self) -> int:
        """Return the denied request, which creates no payable."""
        return self.distribution_request_minor - self.distribution_paid_minor


@dataclass(slots=True)
class _ReservePosition:
    opening: int
    requirement: ReserveRequirement
    drawn: int = 0
    deposited: int = 0

    def draw(self, needed: int) -> int:
        amount = min(
            needed,
            int(self.requirement.draw_limit_minor) - self.drawn,
            self.opening - self.drawn,
        )
        self.drawn += amount
        return amount

    def top_up(self, cash: int) -> int:
        self.deposited = min(
            max(0, cash),
            max(0, int(self.requirement.target_minor) - self.opening + self.drawn),
        )
        return self.deposited

    def result(self) -> FinanceReserveResult:
        return FinanceReserveResult(
            CashBalance(
                self.requirement.account, self.opening, self.deposited, self.drawn
            ),
            int(self.requirement.target_minor),
        )


def _reserve_positions(
    period: FinancePeriod, balances: dict[CashAccount, int]
) -> list[_ReservePosition]:
    rules = {rule.account: rule for rule in period.reserves}
    if len(rules) != len(period.reserves) or rules.keys() != balances.keys():
        raise ValueError("Supply exactly one requirement per reserve in each period.")
    return [
        _ReservePosition(amount, rules[account]) for account, amount in balances.items()
    ]


def _pay(
    facility: FinanceFacility,
    opening: int,
    due: int,
    cash: int,
    reserves: Sequence[_ReservePosition] = (),
) -> FinanceFacilityResult:
    from_cash = min(max(0, cash), opening + due)
    unfunded = opening + due - from_cash
    from_reserves = 0
    for reserve in reserves:
        from_reserves += reserve.draw(unfunded - from_reserves)
    return FinanceFacilityResult(
        facility.facility_id,
        facility.tier,
        int(facility.priority),
        opening,
        due,
        from_cash,
        from_reserves,
    )


def _allocate(
    cash: int,
    facilities: tuple[FinanceFacility, ...],
    arrears: dict[str, int],
    scheduled: dict[str, int],
    reserves: list[_ReservePosition],
) -> tuple[tuple[FinanceFacilityResult, ...], tuple[FinanceReserveResult, ...], int]:
    rows = []
    senior_shortfall = False
    for facility in facilities:
        if facility.tier != "senior":
            break
        key = facility.facility_id
        row = _pay(facility, arrears[key], scheduled.get(key, 0), cash, reserves)
        rows.append(row)
        cash -= row.paid_from_cash_minor
        senior_shortfall |= row.closing_arrears_minor > 0
    if not senior_shortfall:
        for reserve in reserves:
            cash -= reserve.top_up(cash)
    reserve_rows = tuple(reserve.result() for reserve in reserves)
    blocked = senior_shortfall or any(row.shortfall_minor for row in reserve_rows)
    for facility in facilities[len(rows) :]:
        key = facility.facility_id
        row = _pay(
            facility, arrears[key], scheduled.get(key, 0), 0 if blocked else cash
        )
        rows.append(row)
        cash -= row.paid_from_cash_minor
    return tuple(rows), reserve_rows, cash


def _validate(
    account: CashAccount,
    start: date,
    ends: tuple[date, ...],
    reserves: tuple[FinanceReserve, ...],
    facilities: tuple[FinanceFacility, ...],
    flows: FinanceCashFlows,
) -> None:
    if not ends or start > ends[0] or any(a >= b for a, b in pairwise(ends)):
        raise ValueError("Finance periods must have strictly increasing closing dates.")
    reserve_accounts = {reserve.account for reserve in reserves}
    if (
        account in reserve_accounts
        or len(reserve_accounts) != len(reserves)
        or any(
            reserve.entity_id != account.entity_id
            or reserve.currency != account.currency
            for reserve in reserve_accounts
        )
    ):
        raise ValueError(
            "Reserves require distinct accounts of the project entity and currency."
        )
    if len({reserve.priority for reserve in reserves}) != len(reserves):
        raise ValueError("Reserve priorities must be unique.")
    if len({facility.facility_id for facility in facilities}) != len(facilities):
        raise ValueError("Facility IDs must be unique.")
    if len({(f.tier == "senior", f.priority) for f in facilities}) != len(facilities):
        raise ValueError("Facility priorities must be unique within each payment tier.")

    postings = tuple(posting for group in flows._groups() for posting in group)
    postings += tuple(
        posting for facility in facilities for posting in facility.service
    )
    if any(posting.transfer_id is not None for posting in postings):
        raise ValueError(
            "Use external operating cash or local service, without transfer postings."
        )
    _validate_postings(postings, {account: 0}, start, ends[-1])


def _by_period(ends: tuple[date, ...], postings: tuple[CashPosting, ...]) -> list[int]:
    totals = [0] * len(ends)
    for posting in postings:
        totals[bisect_left(ends, posting.on)] += posting.amount_minor
    return totals


def calculate_finance(
    account: CashAccount,
    *,
    start: date,
    periods: Sequence[FinancePeriod],
    opening_cash_minor: int = 0,
    cash_flows: FinanceCashFlows = FinanceCashFlows(),
    facilities: Sequence[FinanceFacility] = (),
    reserves: Sequence[FinanceReserve] = (),
) -> tuple[FinancePeriodResult, ...]:
    """Apply the project-company cash waterfall at inclusive dated period closes.

    Aggregate signed operating cash and service by settlement date, carrying
    cash, reserves and unpaid debt service forward. All inputs use one entity
    and currency.
    """
    if not isinstance(account, CashAccount):
        raise ValueError("Project account must be a CashAccount.")
    _require_date(start, "Finance start")
    periods = tuple(periods)
    ends = tuple(period.end for period in periods)
    cash = _minor_units(opening_cash_minor, "Opening cash")
    ordered_reserves = tuple(sorted(reserves, key=lambda reserve: reserve.priority))
    ordered_facilities = tuple(
        sorted(
            facilities,
            key=lambda facility: (facility.tier != "senior", facility.priority),
        )
    )
    _validate(account, start, ends, ordered_reserves, ordered_facilities, cash_flows)

    groups = cash_flows._groups()
    components = zip(*(_by_period(ends, group) for group in groups), strict=True)
    operating = tuple(posting for group in groups for posting in group)
    receipts = _by_period(ends, tuple(p for p in operating if p.amount_minor > 0))
    payments = _by_period(ends, tuple(p for p in operating if p.amount_minor < 0))
    scheduled = {f.facility_id: _by_period(ends, f.service) for f in ordered_facilities}
    reserve_balances = {r.account: int(r.opening_minor) for r in ordered_reserves}
    arrears = {f.facility_id: int(f.opening_arrears_minor) for f in ordered_facilities}
    result = []
    for index, (period, amounts) in enumerate(zip(periods, components, strict=True)):
        positions = _reserve_positions(period, reserve_balances)
        service, restricted, available = _allocate(
            cash + sum(amounts),
            ordered_facilities,
            arrears,
            {key: -values[index] for key, values in scheduled.items()},
            positions,
        )
        arrears = {row.facility_id: row.closing_arrears_minor for row in service}
        reserve_balances = {
            row.balance.account: row.balance.closing_minor for row in restricted
        }
        distribution = 0
        if not any(arrears.values()) and not any(
            row.shortfall_minor for row in restricted
        ):
            distribution = min(
                int(period.distribution_request_minor),
                int(period.distribution_limit_minor),
                max(0, available - int(period.distribution_cash_floor_minor)),
            )
        settled_payments = (
            -payments[index]
            + sum(row.paid_from_cash_minor for row in service)
            + sum(position.deposited for position in positions)
            + distribution
        )
        balance = CashBalance(account, cash, receipts[index], settled_payments)
        revenue, costs, working_capital, taxes, maintenance = amounts
        result.append(
            FinancePeriodResult(
                start,
                period.end,
                balance,
                revenue,
                costs,
                working_capital,
                taxes,
                maintenance,
                service,
                restricted,
                int(period.distribution_request_minor),
                distribution,
            )
        )
        cash = balance.closing_minor
        if index + 1 < len(ends):
            start = period.end + timedelta(days=1)
    return tuple(result)
