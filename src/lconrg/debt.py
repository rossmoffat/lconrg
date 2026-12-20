"""Project dated facility principal, interest and fees in native minor units."""

from bisect import bisect_right
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from fractions import Fraction
from itertools import pairwise
from typing import Literal

from .cash import CashAccount, CashPosting, _minor_units, _require_id
from .construction import ConstructionFunding
from .dated import _require_date

_Rate = Decimal | float | int


def _rate(value: _Rate, label: str) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (Decimal, float, int)):
        raise ValueError(f"{label} must be a finite annual decimal rate.")
    try:
        return Fraction(str(value))
    except ValueError as exc:
        raise ValueError(f"{label} must be a finite annual decimal rate.") from exc


def _nonnegative_rate(value: _Rate, label: str) -> Fraction:
    rate = _rate(value, label)
    if rate < 0:
        raise ValueError(f"{label} must be nonnegative.")
    return rate


def _positive_minor(value: int, label: str) -> int:
    amount = _minor_units(value, label)
    if amount <= 0:
        raise ValueError(f"{label} must be positive.")
    return amount


def _round_minor(amount: Fraction) -> int:
    """Round a nonnegative amount to the nearest minor unit, ties up."""
    return int(amount + Fraction(1, 2))


@dataclass(frozen=True, slots=True)
class DebtAmount:
    """One positive, dated draw or cash fee."""

    on: date
    amount_minor: int

    def __post_init__(self) -> None:
        """Validate the date and normalise the positive minor-unit amount."""
        _require_date(self.on, "Debt movement date")
        amount = _positive_minor(self.amount_minor, "Debt movement amount")
        object.__setattr__(self, "amount_minor", amount)


@dataclass(frozen=True, slots=True)
class FixedDebtRate:
    """One nonnegative nominal annual decimal interest rate."""

    annual_rate: _Rate

    def __post_init__(self) -> None:
        """Reject an invalid interest rate."""
        _nonnegative_rate(self.annual_rate, "Fixed interest rate")


@dataclass(frozen=True, slots=True)
class DebtRateReset:
    """A supplied annual decimal index rate effective on the reset date."""

    on: date
    annual_index_rate: _Rate

    def __post_init__(self) -> None:
        """Validate the effective date and index rate."""
        _require_date(self.on, "Rate reset date")
        _rate(self.annual_index_rate, "Index rate")


@dataclass(frozen=True, slots=True)
class FloatingDebtRate:
    """Explicit index resets and margin, with an optional all-in rate floor."""

    resets: tuple[DebtRateReset, ...]
    margin: _Rate
    floor: _Rate | None = None

    def __post_init__(self) -> None:
        """Require strictly increasing reset dates and nonnegative all-in rates."""
        resets = tuple(self.resets)
        if not resets or any(not isinstance(r, DebtRateReset) for r in resets):
            raise ValueError("Floating interest requires explicit DebtRateReset rows.")
        _increasing_dates(tuple(reset.on for reset in resets), "Rate reset dates")
        margin = _rate(self.margin, "Interest margin")
        floor = (
            None
            if self.floor is None
            else _nonnegative_rate(self.floor, "Interest floor")
        )
        for reset in resets:
            all_in = _rate(reset.annual_index_rate, "Index rate") + margin
            if floor is None and all_in < 0:
                raise ValueError("A negative all-in rate requires an explicit floor.")
        object.__setattr__(self, "resets", resets)


@dataclass(frozen=True, slots=True, kw_only=True)
class DebtFacility:
    """Terms and dated movements for one nonrevolving, single-currency facility.

    The availability window includes the start and conversion dates. Set both
    dates equal for a term-only draw. Construction interest, subject to the
    capitalisation election, accrues up to but excluding conversion. Interest
    settles on the supplied payment dates and at conversion and maturity.
    Scheduled principal starts after the grace date or conversion, whichever
    applies. Maturity always pays any residual.
    """

    facility_id: str
    account: CashAccount
    start: date
    conversion: date
    maturity: date
    commitment_minor: int
    rate: FixedDebtRate | FloatingDebtRate
    payment_dates: tuple[date, ...]
    amortisation: Literal["linear", "bullet"] = "bullet"
    grace_until: date | None = None
    day_count: Literal["act_360", "act_365f"] = "act_365f"
    capitalise_construction_interest: bool = False
    upfront_fee_rate: _Rate = 0
    commitment_fee_rate: _Rate = 0
    draws: tuple[DebtAmount, ...] = ()
    fees: tuple[DebtAmount, ...] = ()

    def __post_init__(self) -> None:
        """Validate facility terms and copy mutable input sequences."""
        _require_id(self.facility_id, "Facility ID")
        if not isinstance(self.account, CashAccount):
            raise ValueError("Facility account must be a CashAccount.")
        _validate_calendar(self)
        _validate_pricing(self)
        amount = _positive_minor(self.commitment_minor, "Facility commitment")
        object.__setattr__(self, "commitment_minor", amount)
        for name, earliest, latest in (
            ("draws", self.start, self.conversion),
            ("fees", self.start, self.maturity),
        ):
            rows = tuple(getattr(self, name))
            if any(
                not isinstance(row, DebtAmount) or not earliest <= row.on <= latest
                for row in rows
            ):
                raise ValueError(f"Facility {name} require DebtAmount rows in range.")
            object.__setattr__(self, name, rows)


def _increasing_dates(dates: tuple[date, ...], label: str) -> None:
    if any(left >= right for left, right in pairwise(dates)):
        raise ValueError(f"{label} must be strictly increasing.")


def _validate_calendar(facility: DebtFacility) -> None:
    for on in (facility.start, facility.conversion, facility.maturity):
        _require_date(on, "Facility date")
    if not facility.start <= facility.conversion < facility.maturity:
        raise ValueError("Facility dates must satisfy start <= conversion < maturity.")
    if facility.grace_until is not None:
        _require_date(facility.grace_until, "Principal grace date")
        if not facility.conversion <= facility.grace_until <= facility.maturity:
            raise ValueError("Principal grace date must be within the term.")
    dates = tuple(facility.payment_dates)
    for on in dates:
        _require_date(on, "Debt service date")
        if not facility.start < on <= facility.maturity:
            raise ValueError("Debt service dates must follow start and be in range.")
    _increasing_dates(dates, "Debt service dates")
    object.__setattr__(facility, "payment_dates", dates)


def _validate_pricing(facility: DebtFacility) -> None:
    if not isinstance(facility.rate, (FixedDebtRate, FloatingDebtRate)):
        raise ValueError("Facility interest requires a fixed or floating rate.")
    if (
        isinstance(facility.rate, FloatingDebtRate)
        and facility.rate.resets[0].on > facility.start
    ):
        raise ValueError("The initial floating rate must cover the facility start.")
    if facility.day_count not in ("act_360", "act_365f"):
        raise ValueError("Day count must be act_360 or act_365f.")
    if facility.amortisation not in ("linear", "bullet"):
        raise ValueError("Amortisation must be linear or bullet.")
    if not isinstance(facility.capitalise_construction_interest, bool):
        raise ValueError("Construction interest capitalisation must be a boolean.")
    _nonnegative_rate(facility.upfront_fee_rate, "Upfront fee rate")
    _nonnegative_rate(facility.commitment_fee_rate, "Commitment fee rate")


@dataclass(frozen=True, slots=True)
class DebtPeriod:
    """Facility account for an interval and its movements at the closing date."""

    start: date
    end: date
    opening_minor: int
    draws_minor: int
    capitalised_interest_minor: int
    cash_interest_minor: int
    scheduled_principal_minor: int
    balloon_minor: int
    upfront_fee_minor: int
    commitment_fee_minor: int
    cash_fees_minor: int
    undrawn_minor: int

    @property
    def principal_repaid_minor(self) -> int:
        """Return principal paid by scheduled repayment and maturity balloon."""
        return self.scheduled_principal_minor + self.balloon_minor

    @property
    def closing_minor(self) -> int:
        """Return opening plus draws and capitalisation less principal paid."""
        return (
            self.opening_minor
            + self.draws_minor
            + self.capitalised_interest_minor
            - self.principal_repaid_minor
        )


@dataclass(frozen=True, slots=True)
class DebtFacilitySchedule:
    """Dated principal and cash movements for one facility."""

    facility: DebtFacility
    periods: tuple[DebtPeriod, ...]

    @property
    def postings(self) -> tuple[CashPosting, ...]:
        """Return gross projected cash movements on the project account."""
        return tuple(self._postings())

    def _postings(self, *, include_draws: bool = True) -> Iterable[CashPosting]:
        account = self.facility.account
        facility_id = self.facility.facility_id
        for row in self.periods:
            components = (
                ("draw", row.draws_minor if include_draws else 0),
                ("interest", -row.cash_interest_minor),
                ("scheduled-principal", -row.scheduled_principal_minor),
                ("balloon", -row.balloon_minor),
                ("upfront-fee", -row.upfront_fee_minor),
                ("commitment-fee", -row.commitment_fee_minor),
                ("cash-fee", -row.cash_fees_minor),
            )
            for kind, amount in components:
                if amount:
                    yield CashPosting(
                        f"debt:{facility_id!r}:{row.end}:{kind}",
                        account,
                        row.end,
                        amount,
                    )


@dataclass(frozen=True, slots=True)
class DebtSchedule:
    """Facility schedules and gross cash movements for a set of financings."""

    facilities: tuple[DebtFacilitySchedule, ...]

    @property
    def postings(self) -> tuple[CashPosting, ...]:
        """Return all debt cash movements for use with the cash ledger."""
        return _ordered_postings(
            entry for schedule in self.facilities for entry in schedule.postings
        )

    def postings_with_construction(
        self, funding: ConstructionFunding, *, facility_id: str
    ) -> tuple[CashPosting, ...]:
        """Combine sources and uses with debt cash, counting ordinary draws once.

        Match the nominated facility's ordinary draws against the construction
        funding dates and amounts, and require the same account and actual COD.
        Preserve the construction postings for those draws and append all other
        facility postings. Financing fees are additional cash uses.
        """
        if not isinstance(funding, ConstructionFunding):
            raise ValueError("Construction funding must be a ConstructionFunding.")
        for schedule in self.facilities:
            if schedule.facility.facility_id == facility_id:
                _match_construction(schedule, funding)
                break
        else:
            raise ValueError("Construction facility is missing from the debt schedule.")
        additional = (
            entry
            for item in self.facilities
            for entry in item._postings(include_draws=item is not schedule)
        )
        return _ordered_postings((*funding.postings, *additional))


def _ordered_postings(entries: Iterable[CashPosting]) -> tuple[CashPosting, ...]:
    return tuple(sorted(entries, key=lambda entry: (entry.on, entry.posting_id)))


def _match_construction(
    schedule: DebtFacilitySchedule, funding: ConstructionFunding
) -> None:
    facility = schedule.facility
    if (
        facility.account != funding.terms.account
        or facility.conversion != funding.terms.actual_cod
        or facility.commitment_minor < funding.terms.debt_commitment_minor
    ):
        raise ValueError("Construction facility account, COD or commitment differs.")
    scheduled = {
        row.end: row.draws_minor for row in schedule.periods if row.draws_minor
    }
    funded = {
        row.on: row.debt_draw_minor for row in funding.draws if row.debt_draw_minor
    }
    if scheduled != funded:
        raise ValueError("Construction debt draws differ by date or amount.")


@dataclass(frozen=True, slots=True)
class _RateCurve:
    dates: tuple[date, ...]
    rates: tuple[Fraction, ...]

    def on(self, on: date) -> Fraction:
        return self.rates[bisect_right(self.dates, on) - 1]


def _rate_curve(facility: DebtFacility) -> _RateCurve:
    rate = facility.rate
    if isinstance(rate, FixedDebtRate):
        return _RateCurve((facility.start,), (_rate(rate.annual_rate, "Rate"),))
    margin = _rate(rate.margin, "Margin")
    rates = tuple(
        _rate(reset.annual_index_rate, "Rate") + margin for reset in rate.resets
    )
    if rate.floor is not None:
        floor = _rate(rate.floor, "Floor")
        rates = tuple(max(floor, annual_rate) for annual_rate in rates)
    return _RateCurve(tuple(reset.on for reset in rate.resets), rates)


@dataclass(slots=True)
class _Accrual:
    balance: int = 0
    used_commitment: int = 0
    interest: Fraction = Fraction(0)
    fee: Fraction = Fraction(0)

    def add(
        self,
        facility: DebtFacility,
        curve: _RateCurve,
        start: date,
        end: date,
        basis: int,
        fee_rate: Fraction,
    ) -> None:
        year_fraction = Fraction((end - start).days, basis)
        self.interest += self.balance * curve.on(start) * year_fraction
        if start < facility.conversion:
            self.fee += (
                (facility.commitment_minor - self.used_commitment)
                * fee_rate
                * year_fraction
            )

    def settle_interest(self) -> int:
        interest = _round_minor(self.interest)
        self.interest = Fraction(0)
        return interest

    def settle_fee(self) -> int:
        fee = _round_minor(self.fee)
        self.fee = Fraction(0)
        return fee


@dataclass(slots=True)
class _Events:
    draws: int = 0
    fees: int = 0


@dataclass(frozen=True, slots=True)
class _Calendar:
    settlements: frozenset[date]
    principal_dates: tuple[date, ...]
    curve: _RateCurve
    basis: int
    fee_rate: Fraction
    upfront: int

    @classmethod
    def from_facility(cls, facility: DebtFacility) -> "_Calendar":
        settlements = frozenset(
            (*facility.payment_dates, facility.conversion, facility.maturity)
        )
        grace = facility.grace_until or facility.conversion
        principal_dates = tuple(sorted(on for on in settlements if on > grace))
        return cls(
            settlements,
            principal_dates,
            _rate_curve(facility),
            360 if facility.day_count == "act_360" else 365,
            _rate(facility.commitment_fee_rate, "Commitment fee rate"),
            _round_minor(
                facility.commitment_minor
                * _rate(facility.upfront_fee_rate, "Upfront fee rate")
            ),
        )


def _scheduled_principal(
    facility: DebtFacility, calendar: _Calendar, balance: int, on: date
) -> int:
    if facility.amortisation == "bullet" or on not in calendar.principal_dates:
        return 0
    left = (
        len(calendar.principal_dates) - bisect_right(calendar.principal_dates, on) + 1
    )
    return _round_minor(Fraction(balance, left))


def _period(
    facility: DebtFacility,
    calendar: _Calendar,
    state: _Accrual,
    start: date,
    end: date,
    event: _Events,
) -> DebtPeriod:
    opening = state.balance
    state.add(facility, calendar.curve, start, end, calendar.basis, calendar.fee_rate)
    cash_interest = capitalised = commitment_fee = 0
    if end in calendar.settlements:
        interest = state.settle_interest()
        if end <= facility.conversion and facility.capitalise_construction_interest:
            capitalised = interest
        else:
            cash_interest = interest
        commitment_fee = state.settle_fee()

    new_principal = event.draws + capitalised
    state.used_commitment += new_principal
    if state.used_commitment > facility.commitment_minor:
        raise ValueError(f"Commitment exceeded for {facility.facility_id!r} on {end}.")

    remaining = opening + new_principal
    scheduled = _scheduled_principal(facility, calendar, remaining, end)
    balloon = remaining - scheduled if end == facility.maturity else 0
    state.balance = remaining - scheduled - balloon
    return DebtPeriod(
        start=start,
        end=end,
        opening_minor=opening,
        draws_minor=event.draws,
        capitalised_interest_minor=capitalised,
        cash_interest_minor=cash_interest,
        scheduled_principal_minor=scheduled,
        balloon_minor=balloon,
        upfront_fee_minor=calendar.upfront if end == facility.start else 0,
        commitment_fee_minor=commitment_fee,
        cash_fees_minor=event.fees,
        undrawn_minor=facility.commitment_minor - state.used_commitment
        if end < facility.conversion
        else 0,
    )


def _schedule_facility(facility: DebtFacility) -> DebtFacilitySchedule:
    calendar = _Calendar.from_facility(facility)
    events: defaultdict[date, _Events] = defaultdict(_Events)
    for draw in facility.draws:
        events[draw.on].draws += draw.amount_minor
    for fee in facility.fees:
        events[fee.on].fees += fee.amount_minor
    resets = {
        on for on in calendar.curve.dates if facility.start < on < facility.maturity
    }
    dates = sorted({facility.start, *calendar.settlements, *events, *resets})
    state = _Accrual()
    previous = facility.start
    rows = []
    for on in dates:
        rows.append(_period(facility, calendar, state, previous, on, events[on]))
        previous = on
    return DebtFacilitySchedule(facility, tuple(rows))


def schedule_debt(facilities: Iterable[DebtFacility]) -> DebtSchedule:
    """Schedule dated debt balances and gross postings from explicit facility terms.

    Each facility starts at zero. Actual-day accrual uses the preceding
    balance on each interval, accruing interest and undrawn fees exactly
    between settlements. Capitalised interest uses commitment with no cash
    posting. At each date, draws and capitalisation precede scheduled
    principal and the maturity balloon.
    """
    ids = set()
    schedules = []
    for facility in facilities:
        if not isinstance(facility, DebtFacility):
            raise ValueError("Facilities require DebtFacility objects.")
        if facility.facility_id in ids:
            raise ValueError(f"Duplicate facility ID {facility.facility_id!r}.")
        ids.add(facility.facility_id)
        schedules.append(_schedule_facility(facility))
    return DebtSchedule(tuple(schedules))
