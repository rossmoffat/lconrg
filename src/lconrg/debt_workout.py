"""Project covenant lock-ups and recoveries under supplied workout terms."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from fractions import Fraction
from typing import Literal

from .cash import CashAccount, CashBalance, _minor_units, _require_id
from .finance import (
    FinanceCashFlows,
    FinanceFacility,
    FinanceFacilityResult,
    FinancePeriod,
    FinanceReserve,
    FinanceReserveResult,
    _allocate,
    _nonnegative,
    _pay,
    _reserve_positions,
    _validate,
)

_BPS = 10_000


@dataclass(frozen=True, slots=True)
class WorkoutFacility:
    """Opening debt and rank in the existing payment waterfall."""

    facility_id: str
    tier: Literal["senior", "junior", "shareholder"]
    priority: int
    opening_principal_minor: int
    opening_principal_due_minor: int = 0
    opening_interest_due_minor: int = 0

    def __post_init__(self) -> None:
        """Validate rank and the split of unpaid balances."""
        FinanceFacility(self.facility_id, self.tier, self.priority)
        principal = _nonnegative(self.opening_principal_minor, "Opening principal")
        overdue = _nonnegative(
            self.opening_principal_due_minor, "Opening principal due"
        )
        _nonnegative(self.opening_interest_due_minor, "Opening interest due")
        if overdue > principal:
            raise ValueError("Opening principal due exceeds opening principal.")


@dataclass(frozen=True, slots=True)
class WorkoutService:
    """Period coupon in basis points and planned principal in minor units."""

    facility_id: str
    interest_rate_bps: int = 0
    principal_minor: int = 0

    def __post_init__(self) -> None:
        """Validate the supplied coupon and principal amount."""
        _require_id(self.facility_id, "Facility ID")
        _nonnegative(self.interest_rate_bps, "Period interest rate in basis points")
        _nonnegative(self.principal_minor, "Planned principal")


@dataclass(frozen=True, slots=True)
class WorkoutWriteDown:
    """Explicit noncash concession at a post-default period close."""

    facility_id: str
    principal_minor: int = 0
    interest_minor: int = 0

    def __post_init__(self) -> None:
        """Validate concession amounts."""
        _require_id(self.facility_id, "Facility ID")
        _nonnegative(self.principal_minor, "Principal write-down")
        _nonnegative(self.interest_minor, "Interest write-down")
        if not (self.principal_minor or self.interest_minor):
            raise ValueError("A write-down must reduce a balance.")


@dataclass(frozen=True, slots=True)
class WorkoutPolicy:
    """Covenant, payment-default and sweep terms fixed over the projection."""

    minimum_dscr_bps: int
    default_after_unpaid_periods: int
    sweep_bps: int = 0
    sweep_cash_floor_minor: int = 0

    def __post_init__(self) -> None:
        """Validate the policy thresholds."""
        _nonnegative(self.minimum_dscr_bps, "Minimum DSCR in basis points")
        if not _nonnegative(
            self.default_after_unpaid_periods, "Unpaid periods to default"
        ):
            raise ValueError("Default timing requires at least one unpaid period.")
        if _nonnegative(self.sweep_bps, "Sweep in basis points") > _BPS:
            raise ValueError("Sweep cannot exceed 100 percent.")
        _nonnegative(self.sweep_cash_floor_minor, "Sweep cash floor")


@dataclass(frozen=True, slots=True)
class WorkoutPeriod:
    """Dated CFADS and expressly supplied financing events."""

    terms: FinancePeriod
    cfads_minor: int
    service: tuple[WorkoutService, ...]
    sponsor_cure_minor: int = 0
    recovery_proceeds_minor: int = 0
    write_downs: tuple[WorkoutWriteDown, ...] = ()

    def __post_init__(self) -> None:
        """Validate and snapshot period inputs."""
        if not isinstance(self.terms, FinancePeriod):
            raise ValueError("Workout periods require FinancePeriod terms.")
        _minor_units(self.cfads_minor, "CFADS")
        _nonnegative(self.sponsor_cure_minor, "Sponsor cure cash")
        _nonnegative(self.recovery_proceeds_minor, "Net external recovery proceeds")
        service = tuple(self.service)
        write_downs = tuple(self.write_downs)
        if any(not isinstance(row, WorkoutService) for row in service):
            raise ValueError("Service inputs require WorkoutService objects.")
        if any(not isinstance(row, WorkoutWriteDown) for row in write_downs):
            raise ValueError("Concessions require WorkoutWriteDown objects.")
        object.__setattr__(self, "service", service)
        object.__setattr__(self, "write_downs", write_downs)


@dataclass(frozen=True, slots=True)
class WorkoutFacilityResult:
    """Debt movements and unpaid balances in minor units."""

    facility_id: str
    opening_principal_minor: int
    opening_principal_due_minor: int
    opening_interest_due_minor: int
    scheduled_principal_minor: int
    scheduled_interest_minor: int
    principal_written_down_minor: int
    interest_written_down_minor: int
    principal_paid_minor: int
    interest_paid_minor: int
    paid_from_reserves_minor: int
    sweep_minor: int
    accelerated_principal_minor: int

    @property
    def paid_from_cash_minor(self) -> int:
        """Return unrestricted service or recovery before any sweep."""
        return (
            self.principal_paid_minor
            + self.interest_paid_minor
            - self.paid_from_reserves_minor
        )

    @property
    def closing_principal_minor(self) -> int:
        """Return outstanding principal, including principal due."""
        return (
            self.opening_principal_minor
            - self.principal_written_down_minor
            - self.principal_paid_minor
            - self.sweep_minor
        )

    @property
    def closing_principal_due_minor(self) -> int:
        """Return overdue principal, including acceleration recognized at close."""
        return (
            self.opening_principal_due_minor
            + self.scheduled_principal_minor
            - self.principal_written_down_minor
            - self.principal_paid_minor
            + self.accelerated_principal_minor
        )

    @property
    def closing_interest_due_minor(self) -> int:
        """Return accrued and unpaid cash interest."""
        return (
            self.opening_interest_due_minor
            + self.scheduled_interest_minor
            - self.interest_written_down_minor
            - self.interest_paid_minor
        )


@dataclass(frozen=True, slots=True)
class WorkoutPeriodResult:
    """Cash, covenant test and workout status at an inclusive close."""

    end: date
    cash: CashBalance
    cfads_minor: int
    sponsor_cure_minor: int
    recovery_proceeds_minor: int
    facilities: tuple[WorkoutFacilityResult, ...]
    reserves: tuple[FinanceReserveResult, ...]
    dscr: Fraction | None
    covenant_breach: bool
    distribution_locked: bool
    cured: bool
    unpaid_periods: int
    default_on: date | None
    distribution_request_minor: int
    distribution_paid_minor: int

    @property
    def distribution_unpaid_minor(self) -> int:
        """Return the unpaid request, which creates no liability."""
        return self.distribution_request_minor - self.distribution_paid_minor


@dataclass(slots=True)
class _Debt:
    facility: FinanceFacility
    principal: int
    principal_due: int
    interest_due: int
    new_principal: int = 0
    new_interest: int = 0
    principal_written_down: int = 0
    interest_written_down: int = 0

    @property
    def arrears_after_concessions(self) -> int:
        return (
            self.principal_due
            + self.interest_due
            - self.principal_written_down
            - self.interest_written_down
        )

    def prepare(
        self,
        service: WorkoutService,
        concession: WorkoutWriteDown | None,
        defaulted: bool,
    ) -> None:
        self.new_principal = self.new_interest = 0
        self.principal_written_down = self.interest_written_down = 0
        if not defaulted:
            self.new_principal = min(
                int(service.principal_minor), self.principal - self.principal_due
            )
            self.new_interest = (
                self.principal * int(service.interest_rate_bps) + _BPS // 2
            ) // _BPS
        if concession is not None:
            self.principal_written_down = int(concession.principal_minor)
            self.interest_written_down = int(concession.interest_minor)
            if (
                self.principal_written_down > self.principal_due
                or self.interest_written_down > self.interest_due
            ):
                raise ValueError("Post-default write-down exceeds the unpaid balance.")

    def settle(
        self, payment: FinanceFacilityResult, sweep_budget: int, accelerated: bool
    ) -> WorkoutFacilityResult:
        interest_paid = min(
            payment.paid_minor,
            self.interest_due + self.new_interest - self.interest_written_down,
        )
        principal_paid = payment.paid_minor - interest_paid
        sweep = min(sweep_budget, self.principal - principal_paid)
        row = WorkoutFacilityResult(
            self.facility.facility_id,
            self.principal,
            self.principal_due,
            self.interest_due,
            self.new_principal,
            self.new_interest,
            self.principal_written_down,
            self.interest_written_down,
            principal_paid,
            interest_paid,
            payment.paid_from_reserves_minor,
            sweep,
            self.principal - self.principal_due - self.new_principal
            if accelerated
            else 0,
        )
        self.principal = row.closing_principal_minor
        self.principal_due = row.closing_principal_due_minor
        self.interest_due = row.closing_interest_due_minor
        return row


def _pre_default_payments(
    period: WorkoutPeriod,
    available: int,
    facilities: tuple[FinanceFacility, ...],
    debts: dict[str, _Debt],
    reserves: dict[CashAccount, int],
) -> tuple[tuple[FinanceFacilityResult, ...], tuple[FinanceReserveResult, ...], int]:
    arrears = {key: debt.arrears_after_concessions for key, debt in debts.items()}
    due = {key: debt.new_interest + debt.new_principal for key, debt in debts.items()}
    cure = int(period.sponsor_cure_minor)
    if cure:
        provisional, restricted, residual = _allocate(
            available,
            facilities,
            arrears,
            due,
            _reserve_positions(period.terms, reserves),
        )
        need = (
            max(0, -residual)
            + sum(row.shortfall_minor for row in restricted)
            + sum(row.closing_arrears_minor for row in provisional)
        )
        if cure > need:
            raise ValueError(
                "Sponsor cure cash exceeds the pre-cure funding shortfall."
            )
    return _allocate(
        available + cure,
        facilities,
        arrears,
        due,
        _reserve_positions(period.terms, reserves),
    )


def _recover(
    period: WorkoutPeriod,
    available: int,
    debts: dict[str, _Debt],
    reserves: dict[CashAccount, int],
) -> tuple[tuple[FinanceFacilityResult, ...], tuple[FinanceReserveResult, ...], int]:
    positions = _reserve_positions(period.terms, reserves)
    payments = []
    for debt in debts.values():
        row = _pay(
            debt.facility,
            debt.arrears_after_concessions,
            0,
            available,
            positions if debt.facility.tier == "senior" else (),
        )
        available -= row.paid_from_cash_minor
        payments.append(row)
    return (
        tuple(payments),
        tuple(position.result() for position in positions),
        available,
    )


def _opening_positions(
    account: CashAccount,
    periods: tuple[WorkoutPeriod, ...],
    facilities: Sequence[WorkoutFacility],
    reserves: Sequence[FinanceReserve],
) -> tuple[tuple[FinanceFacility, ...], dict[str, _Debt], dict[CashAccount, int]]:
    openings = tuple(facilities)
    reserve_inputs = tuple(reserves)
    if not openings or any(not isinstance(row, WorkoutFacility) for row in openings):
        raise ValueError("At least one WorkoutFacility is required.")
    if not periods or any(not isinstance(row, WorkoutPeriod) for row in periods):
        raise ValueError("At least one WorkoutPeriod is required.")
    if any(not isinstance(row, FinanceReserve) for row in reserve_inputs):
        raise ValueError("Reserves require FinanceReserve objects.")
    ordered = sorted(openings, key=lambda row: (row.tier != "senior", row.priority))
    ordered_reserves = tuple(sorted(reserve_inputs, key=lambda row: row.priority))
    debts = tuple(
        FinanceFacility(row.facility_id, row.tier, row.priority) for row in ordered
    )
    ends = tuple(period.terms.end for period in periods)
    _validate(account, ends[0], ends, ordered_reserves, debts, FinanceCashFlows())
    positions = {
        facility.facility_id: _Debt(
            facility,
            int(row.opening_principal_minor),
            int(row.opening_principal_due_minor),
            int(row.opening_interest_due_minor),
        )
        for row, facility in zip(ordered, debts, strict=True)
    }
    reserve_balances = {row.account: int(row.opening_minor) for row in ordered_reserves}
    return debts, positions, reserve_balances


def _prepare_period(
    period: WorkoutPeriod, positions: dict[str, _Debt], defaulted: bool
) -> None:
    if defaulted and period.sponsor_cure_minor:
        raise ValueError("Sponsor cure is only supported before economic default.")
    if not defaulted and (period.write_downs or period.recovery_proceeds_minor):
        raise ValueError("Recoveries and write-downs require a prior economic default.")
    service = {row.facility_id: row for row in period.service}
    concessions = {row.facility_id: row for row in period.write_downs}
    if len(service) != len(period.service) or service.keys() != positions.keys():
        raise ValueError("Supply one service rule per facility and period.")
    if (
        len(concessions) != len(period.write_downs)
        or not concessions.keys() <= positions.keys()
    ):
        raise ValueError("Write-downs require unique known facility IDs.")
    for key, debt in positions.items():
        debt.prepare(service[key], concessions.get(key), defaulted)


def calculate_debt_workout(
    account: CashAccount,
    *,
    policy: WorkoutPolicy,
    periods: Sequence[WorkoutPeriod],
    facilities: Sequence[WorkoutFacility],
    reserves: Sequence[FinanceReserve] = (),
    opening_cash_minor: int = 0,
) -> tuple[WorkoutPeriodResult, ...]:
    """Simulate supplied single-company covenant and economic workout terms."""
    if not isinstance(account, CashAccount) or not isinstance(policy, WorkoutPolicy):
        raise ValueError("A project CashAccount and WorkoutPolicy are required.")
    periods = tuple(periods)
    debts, positions, reserve_balances = _opening_positions(
        account, periods, facilities, reserves
    )
    cash = _minor_units(opening_cash_minor, "Opening cash")
    default_on = None
    unpaid_periods = 0
    prior_lock = False
    result = []
    for period in periods:
        defaulted = default_on is not None
        _prepare_period(period, positions, defaulted)

        cfads = int(period.cfads_minor)
        proceeds = int(period.recovery_proceeds_minor)
        available = cash + cfads + proceeds
        if defaulted:
            payments, restricted, available = _recover(
                period, available, positions, reserve_balances
            )
        else:
            payments, restricted, available = _pre_default_payments(
                period, available, debts, positions, reserve_balances
            )
        reserve_balances = {
            row.balance.account: row.balance.closing_minor for row in restricted
        }
        arrears = any(row.closing_arrears_minor for row in payments)
        if not defaulted:
            unpaid_periods = unpaid_periods + 1 if arrears else 0
        accelerated = (
            not defaulted and unpaid_periods >= policy.default_after_unpaid_periods
        )
        if accelerated:
            default_on = period.terms.end

        scheduled = sum(row.scheduled_minor for row in payments)
        dscr = Fraction(cfads, scheduled) if scheduled else None
        breach = dscr is not None and dscr < Fraction(
            int(policy.minimum_dscr_bps), _BPS
        )
        cash_blocked = (
            arrears or any(row.shortfall_minor for row in restricted) or available < 0
        )
        locked = cash_blocked or breach or default_on is not None
        sweep_budget = (
            0
            if cash_blocked or default_on is not None
            else (
                max(0, available - int(policy.sweep_cash_floor_minor))
                * int(policy.sweep_bps)
                // _BPS
            )
        )
        debt_rows = []
        for payment in payments:
            debt = positions[payment.facility_id]
            row = debt.settle(
                payment,
                sweep_budget if debt.facility.tier == "senior" else 0,
                accelerated,
            )
            debt_rows.append(row)
            sweep_budget -= row.sweep_minor
            available -= row.sweep_minor

        request = int(period.terms.distribution_request_minor)
        distribution = (
            0
            if locked
            else min(
                request,
                int(period.terms.distribution_limit_minor),
                max(0, available - int(period.terms.distribution_cash_floor_minor)),
            )
        )
        inflow = max(0, cfads) + int(period.sponsor_cure_minor) + proceeds
        cash_balance = CashBalance(
            account, cash, inflow, cash + inflow - available + distribution
        )
        result.append(
            WorkoutPeriodResult(
                period.terms.end,
                cash_balance,
                cfads,
                int(period.sponsor_cure_minor),
                proceeds,
                tuple(debt_rows),
                restricted,
                dscr,
                breach,
                locked,
                prior_lock and not locked,
                unpaid_periods,
                default_on,
                request,
                distribution,
            )
        )
        cash = cash_balance.closing_minor
        prior_lock = locked
    return tuple(result)
