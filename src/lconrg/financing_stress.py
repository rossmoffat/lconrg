"""Freeze a sized annual financing and replay dated lender stresses."""

import json
from calendar import monthrange
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from datetime import date
from fractions import Fraction
from itertools import pairwise
from numbers import Integral
from typing import Self

from .cash import CashAccount, _minor_units, _require_id
from .dated import _require_date
from .debt import _positive_minor, _round_minor
from .debt_sizing import DebtSizingAdjustment, DebtSizingPeriod, DebtSizingResult
from .debt_workout import (
    WorkoutFacility,
    WorkoutPeriod,
    WorkoutPeriodResult,
    WorkoutPolicy,
    WorkoutService,
    calculate_debt_workout,
)
from .finance import (
    FinanceCashFlows,
    FinancePeriod,
    FinanceReserve,
    ReserveRequirement,
    _nonnegative,
    _reserve_positions,
    _validate,
)
from .fx import FxQuote, _finite, _require_currency

_BPS = 10_000
_StoredClass = (
    CashAccount | FinancePeriod | FinanceReserve | ReserveRequirement | WorkoutPolicy
)


@dataclass(frozen=True, slots=True)
class FrozenFinancing:
    """Dated financial-close terms for one senior facility in project currency."""

    account: CashAccount
    operating_currency: str
    closes_on: date
    facility_id: str
    committed_principal_minor: int
    scheduled_principal_minor: tuple[int, ...]
    initial_coupon_bps: int
    reset_dates: tuple[date, ...]
    reset_margin_bps: int
    periods: tuple[FinancePeriod, ...]
    policy: WorkoutPolicy
    reserves: tuple[FinanceReserve, ...]
    opening_cash_minor: int
    gearing_limit_minor: int
    sizing_dscr: float

    def __post_init__(self) -> None:
        """Validate and snapshot the complete contractual terms."""
        if not isinstance(self.account, CashAccount) or not isinstance(
            self.policy, WorkoutPolicy
        ):
            raise ValueError("A project CashAccount and WorkoutPolicy are required.")
        _require_currency(self.operating_currency)
        _require_date(self.closes_on, "Financial close")
        _require_id(self.facility_id, "Facility ID")
        _nonnegative(self.initial_coupon_bps, "Initial period coupon in basis points")
        _minor_units(self.reset_margin_bps, "Reset margin in basis points")
        _minor_units(self.opening_cash_minor, "Opening cash")
        _nonnegative(self.gearing_limit_minor, "Sizing gearing limit")
        sizing_dscr = _finite(self.sizing_dscr, "Effective sizing DSCR")
        if sizing_dscr < 1:
            raise ValueError("Effective sizing DSCR must be at least one.")
        object.__setattr__(self, "sizing_dscr", sizing_dscr)
        principal = tuple(
            _nonnegative(value, "Scheduled principal")
            for value in self.scheduled_principal_minor
        )
        if not principal or sum(principal) != _positive_minor(
            self.committed_principal_minor, "Committed principal"
        ):
            raise ValueError("Scheduled principal must reconcile to committed debt.")
        object.__setattr__(self, "scheduled_principal_minor", principal)
        self._freeze_calendar(len(principal))

    def _freeze_calendar(self, tenor: int) -> None:
        periods = tuple(self.periods)
        reserves = tuple(self.reserves)
        if any(not isinstance(row, FinancePeriod) for row in periods):
            raise ValueError("Calendar requires FinancePeriod terms.")
        if any(not isinstance(row, FinanceReserve) for row in reserves):
            raise ValueError("Reserves require FinanceReserve objects.")
        ends = tuple(row.end for row in periods)
        anniversary = tuple(
            _anniversary(self.closes_on, year) for year in range(1, tenor + 1)
        )
        if ends[:tenor] != anniversary:
            raise ValueError(
                "Contractual closes must be annual financial-close anniversaries."
            )
        _validate(self.account, self.closes_on, ends, reserves, (), FinanceCashFlows())
        opening = {row.account: int(row.opening_minor) for row in reserves}
        for period in periods:
            _reserve_positions(period, opening)
        resets = tuple(self.reset_dates)
        for reset in resets:
            _require_date(reset, "Reset date")
        if any(a >= b for a, b in pairwise(resets)) or not set(resets).issubset(
            anniversary[:-1]
        ):
            raise ValueError("Reset dates must be unique, ordered pre-maturity closes.")
        if not resets and self.reset_margin_bps:
            raise ValueError("A reset margin requires at least one future reset.")
        object.__setattr__(self, "periods", periods)
        object.__setattr__(self, "reserves", reserves)
        object.__setattr__(self, "reset_dates", resets)

    @property
    def maturity(self) -> date:
        """Return the final contractual payment close."""
        return self.periods[len(self.scheduled_principal_minor) - 1].end

    def to_json(self) -> str:
        """Serialize version-one close terms in deterministic JSON."""
        return json.dumps(
            {"version": 1, **asdict(self)},
            sort_keys=True,
            allow_nan=False,
            default=_json_scalar,
        )

    @classmethod
    def from_json(cls, value: str) -> Self:
        """Restore and validate version-one close terms for an offline replay."""
        document = json.loads(value, object_pairs_hook=_unique_fields)
        if not isinstance(document, dict):
            raise ValueError("Financing close JSON requires an object.")
        version = document.pop("version", None)
        if type(version) is not int or version != 1:
            raise ValueError("Unsupported financing close JSON version.")
        if document.keys() != {field.name for field in fields(cls)}:
            raise ValueError("Invalid financing close JSON fields.")
        try:
            document["account"] = CashAccount(
                **_record(document["account"], CashAccount)
            )
            document["closes_on"] = _read_date(document["closes_on"])
            document["reset_dates"] = tuple(
                map(_read_date, _array(document["reset_dates"]))
            )
            document["scheduled_principal_minor"] = _array(
                document["scheduled_principal_minor"]
            )
            document["periods"] = tuple(map(_read_period, _array(document["periods"])))
            document["policy"] = WorkoutPolicy(
                **_record(document["policy"], WorkoutPolicy)
            )
            document["reserves"] = tuple(
                FinanceReserve(**_read_reserve(row, FinanceReserve))
                for row in _array(document["reserves"])
            )
            return cls(**document)
        except (AttributeError, KeyError, TypeError) as exc:
            raise ValueError("Invalid financing close JSON values.") from exc


def _anniversary(start: date, year: int) -> date:
    end_year = start.year + year
    day = min(start.day, monthrange(end_year, start.month)[1])
    return date(end_year, start.month, day)


def _json_scalar(value: object) -> str | int:
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, Integral):
        return int(value)
    raise TypeError("Financing close contains an unsupported JSON value.")


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Financing close JSON contains duplicate fields.")
    return result


def _read_date(value: str) -> date:
    parsed = date.fromisoformat(value)
    if parsed.isoformat() != value:
        raise ValueError("Financing close JSON dates must use YYYY-MM-DD.")
    return parsed


def _array(value: object) -> list:
    if not isinstance(value, list):
        raise ValueError("Financing close JSON requires an array.")
    return value


def _record(
    value: object,
    kind: type[_StoredClass],
) -> dict:
    if not isinstance(value, dict) or value.keys() != {
        field.name for field in fields(kind)
    }:
        raise ValueError(f"Invalid financing close JSON fields for {kind.__name__}.")
    return value


def _read_reserve(
    value: object, kind: type[FinanceReserve | ReserveRequirement]
) -> dict:
    data = _record(value, kind)
    return data | {"account": CashAccount(**_record(data["account"], CashAccount))}


def _read_period(value: object) -> FinancePeriod:
    data = _record(value, FinancePeriod)
    return FinancePeriod(
        **(
            data
            | {
                "end": _read_date(data["end"]),
                "reserves": tuple(
                    ReserveRequirement(**_read_reserve(row, ReserveRequirement))
                    for row in _array(data["reserves"])
                ),
            }
        )
    )


def _plan_amount(value: float, label: str) -> Fraction:
    amount = Fraction(str(_finite(value, label)))
    if amount < 0:
        raise ValueError(f"{label} must be nonnegative.")
    return amount


def _matches_amount(actual: Fraction, expected: Fraction) -> bool:
    return abs(actual - expected) <= max(actual, expected) / 10**12


def _sizing_ledger(
    row: DebtSizingPeriod, previous_closing: Fraction, coupon: Fraction
) -> Fraction:
    opening = _plan_amount(row.opening_debt, "Sized opening debt")
    interest = _plan_amount(row.interest, "Sized interest")
    principal = _plan_amount(row.principal, "Sized scheduled principal")
    closing = _plan_amount(row.closing_debt, "Sized closing debt")
    service = _plan_amount(row.service, "Sized debt service")
    if not _matches_amount(interest, opening * coupon):
        raise ValueError("Initial coupon must match the sizing rate.")
    if not all(
        (
            _matches_amount(opening, previous_closing),
            _matches_amount(principal + closing, opening),
            _matches_amount(principal + interest, service),
        )
    ):
        raise ValueError("Sizing opening, service and closing debt must reconcile.")
    return closing


def _sculpted_principal(
    sizing: DebtSizingResult, initial_coupon_bps: int
) -> tuple[int, tuple[int, ...]]:
    if not isinstance(sizing, DebtSizingResult) or sizing.debt is None:
        raise ValueError("A successful debt sizing result is required.")
    exact_debt = _plan_amount(sizing.debt, "Sized debt")
    committed = _positive_minor(int(exact_debt), "Rounded committed principal")
    rows = tuple(sizing.periods)
    if not rows or any(not isinstance(row, DebtSizingPeriod) for row in rows):
        raise ValueError("Sizing requires a complete annual audit.")
    if tuple(row.year for row in rows) != tuple(range(1, len(rows) + 1)):
        raise ValueError("Sizing periods must be consecutive from year one.")
    adjustments = tuple(row.adjustment for row in rows) + tuple(
        sizing.feedback_residuals
    )
    for adjustment in adjustments:
        if not isinstance(adjustment, DebtSizingAdjustment):
            raise ValueError("Sizing requires valid cash adjustments.")
        if _finite(adjustment.reserve_cash, "Sizing reserve adjustment"):
            raise ValueError("Reserve feedback is unsupported for frozen financing.")

    coupon = Fraction(_nonnegative(initial_coupon_bps, "Initial coupon"), _BPS)
    cumulative = Fraction()
    rounded = [0]
    closing = exact_debt
    for row in rows:
        closing = _sizing_ledger(row, closing, coupon)
        # Sum the reported principals without rounding each addition, then
        # round once at sizing precision before assigning whole minor units.
        cumulative += Fraction.from_float(float(row.principal))
        prefix = min(cumulative, Fraction(committed))
        rounded.append(min(committed, int(float(prefix))))
    if closing or not _matches_amount(cumulative, exact_debt):
        raise ValueError(
            "Sizing principal payments must reconcile to the funded amount."
        )
    rounded[-1] = committed
    return committed, tuple(b - a for a, b in pairwise(rounded))


def freeze_financing(
    sizing: DebtSizingResult,
    *,
    account: CashAccount,
    operating_currency: str,
    closes_on: date,
    periods: Sequence[FinancePeriod],
    policy: WorkoutPolicy,
    facility_id: str,
    initial_coupon_bps: int,
    reset_dates: Sequence[date] = (),
    reset_margin_bps: int = 0,
    reserves: Sequence[FinanceReserve] = (),
    opening_cash_minor: int = 0,
    follow_up_periods: Sequence[FinancePeriod] = (),
) -> FrozenFinancing:
    """Commit annual sizing in minor units and freeze the workout terms.

    Round debt and cumulative principal down before maturity. Allocate the
    remaining principal at maturity to reconcile to the closed commitment.
    """
    committed, principal = _sculpted_principal(sizing, initial_coupon_bps)
    payments = tuple(periods)
    if len(payments) != len(principal):
        raise ValueError("Supply one contractual close per annual sizing period.")
    gearing_limit = int(_plan_amount(sizing.gearing_limit, "Sized gearing limit"))
    if committed > gearing_limit:
        raise ValueError("Committed principal exceeds the sizing gearing limit.")
    return FrozenFinancing(
        account=account,
        operating_currency=operating_currency,
        closes_on=closes_on,
        facility_id=facility_id,
        committed_principal_minor=committed,
        scheduled_principal_minor=principal,
        initial_coupon_bps=initial_coupon_bps,
        reset_dates=tuple(reset_dates),
        reset_margin_bps=reset_margin_bps,
        periods=payments + tuple(follow_up_periods),
        policy=policy,
        reserves=tuple(reserves),
        opening_cash_minor=opening_cash_minor,
        gearing_limit_minor=gearing_limit,
        sizing_dscr=sizing.effective_dscr,
    )


@dataclass(frozen=True, slots=True)
class FinancingCashPeriod:
    """Operating cash, FX, signed debt-currency hedge cash, cure and recovery."""

    end: date
    operating_cfads_minor: int
    fx_quote: FxQuote | None = None
    sponsor_cure_minor: int = 0
    recovery_proceeds_minor: int = 0
    hedge_settlement_minor: int = 0

    def __post_init__(self) -> None:
        """Validate supplied cash and its exact-date FX quote."""
        _require_date(self.end, "Stress cash date")
        _minor_units(self.operating_cfads_minor, "Operating CFADS")
        _nonnegative(self.sponsor_cure_minor, "Sponsor cure cash")
        _nonnegative(self.recovery_proceeds_minor, "Recovery proceeds")
        _minor_units(self.hedge_settlement_minor, "Debt-currency hedge settlement")
        if self.fx_quote is not None and (
            not isinstance(self.fx_quote, FxQuote) or self.fx_quote.on != self.end
        ):
            raise ValueError("Use an FX quote on the stress cash close date.")


@dataclass(frozen=True, slots=True)
class FinancingStressPeriod:
    """Workout audit and original sizing tests on one stressed close."""

    workout: WorkoutPeriodResult
    coupon_bps: int
    sizing_dscr: Fraction

    @property
    def sizing_dscr_passed(self) -> bool | None:
        """Check original sizing coverage when contractual service is due."""
        ratio = self.workout.dscr
        return ratio >= self.sizing_dscr if ratio is not None else None

    @property
    def cash_interest_limit_minor(self) -> Fraction | None:
        """Return the original sizing cash-interest ceiling when service is due."""
        if self.workout.dscr is None:
            return None
        return Fraction(max(0, self.workout.cfads_minor)) / self.sizing_dscr

    @property
    def cash_interest_passed(self) -> bool | None:
        """Check contractual interest before reserve, sponsor and recovery cash."""
        limit = self.cash_interest_limit_minor
        interest = self.workout.facilities[0].scheduled_interest_minor
        return interest <= limit if limit is not None else None

    @property
    def reserve_funded(self) -> bool:
        """Check carried restricted balances against the frozen close targets."""
        return not any(row.shortfall_minor for row in self.workout.reserves)

    @property
    def service_current(self) -> bool:
        """Check for unpaid interest and principal, including any acceleration."""
        debt = self.workout.facilities[0]
        return not (debt.closing_interest_due_minor or debt.closing_principal_due_minor)

    @property
    def constraints_passed(self) -> bool:
        """Check applicable sizing, covenant and liquidity requirements together."""
        return (
            self.sizing_dscr_passed is not False
            and self.cash_interest_passed is not False
            and not self.workout.covenant_breach
            and self.workout.cash.closing_minor >= 0
            and self.reserve_funded
            and self.service_current
            and self.workout.default_on is None
        )


@dataclass(frozen=True, slots=True)
class FinancingStressResult:
    """One replay of a frozen financing, including maturity and default outcomes."""

    terms: FrozenFinancing
    periods: tuple[FinancingStressPeriod, ...]

    @property
    def gearing_passed(self) -> bool:
        """Check the original gearing cap against the closed commitment."""
        return self.terms.committed_principal_minor <= self.terms.gearing_limit_minor

    @property
    def paid_at_maturity(self) -> bool:
        """Check principal and interest at maturity before any later recoveries."""
        index = len(self.terms.scheduled_principal_minor) - 1
        debt = self.periods[index].workout.facilities[0]
        return not (debt.closing_principal_minor or debt.closing_interest_due_minor)

    @property
    def default_on(self) -> date | None:
        """Return the first economic default date, when one occurs."""
        return self.periods[-1].workout.default_on

    @property
    def constraints_passed(self) -> bool:
        """Require close constraints, maturity payoff and applicable period tests."""
        return (
            self.gearing_passed
            and self.paid_at_maturity
            and all(row.constraints_passed for row in self.periods)
        )


def _converted_cfads(row: FinancingCashPeriod, terms: FrozenFinancing) -> int:
    cash = int(row.operating_cfads_minor)
    quote = row.fx_quote
    source, target = terms.operating_currency, terms.account.currency
    if source == target:
        if quote is not None:
            raise ValueError("Same-currency operating CFADS requires no FX quote.")
        return cash
    if quote is None or (quote.source, quote.target) != (source, target):
        raise ValueError(
            "Supply a direct operating-to-project FX quote at every close."
        )
    magnitude = _round_minor(abs(cash) * Fraction(str(quote.rate)))
    return -magnitude if cash < 0 else magnitude


def _coupon_path(
    terms: FrozenFinancing, rate_fixings_bps: Mapping[date, int] | None
) -> tuple[int, ...]:
    if rate_fixings_bps is not None and not isinstance(rate_fixings_bps, Mapping):
        raise ValueError("Rate fixings require a mapping from dates to basis points.")
    fixings = {} if rate_fixings_bps is None else dict(rate_fixings_bps)
    for fixing_date in fixings:
        _require_date(fixing_date, "Fixing date")
    if fixings.keys() != set(terms.reset_dates):
        raise ValueError("Supply one rate fixing per contractual reset date only.")
    coupon = int(terms.initial_coupon_bps)
    result = []
    for period in terms.periods:
        result.append(coupon if period.end <= terms.maturity else 0)
        if period.end in fixings:
            fixing = _minor_units(fixings[period.end], "Reference rate in basis points")
            coupon = _nonnegative(
                fixing + int(terms.reset_margin_bps), "Reset coupon in basis points"
            )
    return tuple(result)


def replay_financing(
    terms: FrozenFinancing,
    *,
    cash_path: Sequence[FinancingCashPeriod],
    rate_fixings_bps: Mapping[date, int] | None = None,
) -> FinancingStressResult:
    """Replay dated operating cash and future fixings without re-sizing debt."""
    if not isinstance(terms, FrozenFinancing):
        raise ValueError("Frozen financing terms are required.")
    path = tuple(cash_path)
    if any(not isinstance(row, FinancingCashPeriod) for row in path) or tuple(
        row.end for row in path
    ) != tuple(period.end for period in terms.periods):
        raise ValueError(
            "Supply one stress cash observation per frozen close in order."
        )

    coupons = _coupon_path(terms, rate_fixings_bps)
    principal = terms.scheduled_principal_minor + (0,) * (
        len(path) - len(terms.scheduled_principal_minor)
    )
    workout_periods = tuple(
        WorkoutPeriod(
            period,
            _converted_cfads(cash, terms) + int(cash.hedge_settlement_minor),
            (WorkoutService(terms.facility_id, coupon, payment),),
            cash.sponsor_cure_minor,
            cash.recovery_proceeds_minor,
        )
        for period, cash, coupon, payment in zip(
            terms.periods, path, coupons, principal, strict=True
        )
    )
    workout = calculate_debt_workout(
        terms.account,
        policy=terms.policy,
        periods=workout_periods,
        facilities=(
            WorkoutFacility(
                terms.facility_id, "senior", 0, terms.committed_principal_minor
            ),
        ),
        reserves=terms.reserves,
        opening_cash_minor=terms.opening_cash_minor,
    )
    dscr = Fraction(str(terms.sizing_dscr))
    return FinancingStressResult(
        terms,
        tuple(
            FinancingStressPeriod(row, coupon, dscr)
            for row, coupon in zip(workout, coupons, strict=True)
        ),
    )
