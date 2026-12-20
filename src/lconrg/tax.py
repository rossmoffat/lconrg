"""Dated current corporation tax for a bounded standalone UK trading case."""

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, timedelta
from fractions import Fraction
from math import ceil
from typing import Literal

from .cash import CashAccount, CashPosting, _minor_units, _require_id
from .dated import _require_date

_Pool = Literal["main", "special"]
_Basis = Literal["unlevered", "actual"]
_POOLS: tuple[_Pool, ...] = ("main", "special")
_RULE_ID = "uk-ct-2025-26-v1"
_RULES_START, _CHANGE, _RULES_END = (date(y, 4, 1) for y in (2025, 2026, 2027))
_INTEREST_FLOOR = 200_000_000
_LOSS_ALLOWANCE = 500_000_000
_LOWER, _UPPER = 5_000_000, 25_000_000
_ORDINARY_LIMIT = 150_000_000
_ONE_DAY = timedelta(days=1)
_EXCLUSIONS = ("external CIR determinations", "CT instalments", "VAT", "withholding")


def _nonnegative(value: int, label: str) -> int:
    amount = _minor_units(value, label)
    if amount < 0:
        raise ValueError(f"{label} must be nonnegative.")
    return amount


def _pence(value: Fraction) -> int:
    return int(value + Fraction(1, 2))


@dataclass(frozen=True, slots=True)
class UKTaxScope:
    """Caller confirmations for the statutory profile and assumed claims.

    Confirm tax adjustments, eligibility, provenance, whole-trade classification
    and absence of unsupported tax treatments with the evidence reference.
    """

    evidence: str
    standalone_uk_trade: bool
    full_ordinary_wda: bool
    maximum_eligible_loss_relief: bool
    simple_trading_interest: bool
    vat_excluded: bool
    withholding_excluded: bool

    def __post_init__(self) -> None:
        """Validate the case confirmations."""
        _require_id(self.evidence, "Scope evidence")
        confirmations = (
            self.standalone_uk_trade,
            self.full_ordinary_wda,
            self.maximum_eligible_loss_relief,
            self.simple_trading_interest,
            self.vat_excluded,
            self.withholding_excluded,
        )
        if any(value is not True for value in confirmations):
            raise ValueError("The UK tax profile requires all scope confirmations.")


@dataclass(frozen=True, slots=True)
class TaxAccrual:
    """Signed, already classified nominal accrual with a unique source ID."""

    source_id: str
    on: date
    amount_minor: int
    category: Literal["trade", "adjustment", "eligible_interest"]
    evidence: str

    def __post_init__(self) -> None:
        """Validate the classified accrual."""
        _require_id(self.source_id, "Accrual source ID")
        _require_id(self.evidence, "Accrual evidence")
        _require_date(self.on, "Accrual date")
        amount = _minor_units(self.amount_minor, "Accrual")
        if self.category == "eligible_interest":
            _nonnegative(amount, "Eligible interest debit")
        elif self.category not in ("trade", "adjustment"):
            raise ValueError("Unsupported tax accrual classification.")


@dataclass(frozen=True, slots=True)
class TaxAsset:
    """Wholly qualifying ordinary pool acquisition or opening register entry."""

    asset_id: str
    eligible_on: date
    pool: _Pool
    cost_minor: int
    source_id: str
    evidence: str

    def __post_init__(self) -> None:
        """Validate the supported acquisition."""
        _require_id(self.asset_id, "Asset ID")
        _require_id(self.source_id, "Asset source ID")
        _require_id(self.evidence, "Asset evidence")
        _require_date(self.eligible_on, "Asset eligibility date")
        if self.pool not in _POOLS or _nonnegative(self.cost_minor, "Asset cost") == 0:
            raise ValueError("Specify a positive cost and a supported allowance pool.")


@dataclass(frozen=True, slots=True)
class TaxSale:
    """Confirmed unconnected market sale of an entire registered asset."""

    asset_id: str
    on: date
    proceeds_minor: int
    source_id: str
    evidence: str
    ordinary_market_sale: bool

    def __post_init__(self) -> None:
        """Validate the sale classification."""
        _require_id(self.asset_id, "Asset ID")
        _require_id(self.source_id, "Sale source ID")
        _require_id(self.evidence, "Sale evidence")
        _require_date(self.on, "Sale date")
        _nonnegative(self.proceeds_minor, "Sale proceeds")
        if self.ordinary_market_sale is not True:
            raise ValueError("Only evidenced unconnected market sales are supported.")


@dataclass(frozen=True, slots=True)
class TaxLoss:
    """Eligible unrelieved trade loss, identified by its originating period."""

    start: date
    end: date
    amount_minor: int
    evidence: str

    def __post_init__(self) -> None:
        """Validate the loss vintage."""
        _require_date(self.start, "Loss period start")
        _require_date(self.end, "Loss period end")
        _require_id(self.evidence, "Loss evidence")
        if self.start < date(2017, 4, 1) or self.end < self.start:
            raise ValueError("Losses require an eligible post-1 April 2017 vintage.")
        if (self.end.year - self.start.year, self.end.month, self.end.day) >= (
            1,
            self.start.month,
            self.start.day,
        ):
            raise ValueError("A loss vintage may cover at most twelve months.")
        object.__setattr__(
            self, "amount_minor", _nonnegative(self.amount_minor, "Loss balance")
        )


@dataclass(frozen=True, slots=True)
class TaxOpening:
    """Opening pool and loss balances at close before the first period."""

    as_of: date
    evidence: str
    main_minor: int = 0
    special_minor: int = 0
    assets: tuple[TaxAsset, ...] = ()
    unlevered_losses: tuple[TaxLoss, ...] = ()
    actual_losses: tuple[TaxLoss, ...] = ()
    restricted_interest_minor: int = 0

    def __post_init__(self) -> None:
        """Freeze the source register and loss histories."""
        object.__setattr__(self, "assets", tuple(self.assets))
        object.__setattr__(self, "unlevered_losses", tuple(self.unlevered_losses))
        object.__setattr__(self, "actual_losses", tuple(self.actual_losses))


@dataclass(frozen=True, slots=True)
class UKTaxPeriod:
    """Inclusive accounting period and projected bank dates by calculation basis."""

    period_id: str
    start: date
    end: date
    operating: tuple[TaxAccrual, ...]
    finance: tuple[TaxAccrual, ...]
    additions: tuple[TaxAsset, ...] = ()
    sales: tuple[TaxSale, ...] = ()
    unlevered_paid_on: date | None = None
    actual_paid_on: date | None = None

    def __post_init__(self) -> None:
        """Freeze the activity records before validation and calculation."""
        object.__setattr__(self, "operating", tuple(self.operating))
        object.__setattr__(self, "finance", tuple(self.finance))
        object.__setattr__(self, "additions", tuple(self.additions))
        object.__setattr__(self, "sales", tuple(self.sales))


@dataclass(frozen=True, slots=True)
class UKTaxCase:
    """Single-entity input for headless project tax comparison in GBP pence."""

    case_id: str
    account: CashAccount
    rule_id: str
    scope: UKTaxScope
    opening: TaxOpening
    periods: tuple[UKTaxPeriod, ...]

    def __post_init__(self) -> None:
        """Freeze the accounting period sequence."""
        object.__setattr__(self, "periods", tuple(self.periods))


@dataclass(frozen=True, slots=True)
class TaxPoolRow:
    """Allowance and disposal bridge from opening to closing written-down value."""

    pool: _Pool
    opening_minor: int
    additions_minor: int
    disposals_minor: int
    rate: Fraction
    allowance_minor: int
    charge_minor: int
    closing_minor: int


@dataclass(frozen=True, slots=True)
class TaxLossRow:
    """Movement in one eligible loss vintage."""

    vintage: TaxLoss
    used_minor: int
    closing_minor: int
    created_minor: int = 0


@dataclass(frozen=True, slots=True)
class TaxFinancialYear:
    """Allocation to a financial year before rounding to a cash amount."""

    year_start: date
    days: int
    taxable_minor: Fraction
    marginal_relief_minor: Fraction
    tax_minor: Fraction


@dataclass(frozen=True, slots=True)
class TaxPeriodResult:
    """Tax and cash reconciliation for one period and basis."""

    period: UKTaxPeriod
    operating_minor: int
    interest_minor: int
    before_losses_minor: int
    losses: tuple[TaxLossRow, ...]
    taxable_minor: int
    financial_years: tuple[TaxFinancialYear, ...]
    liability_minor: int
    due_on: date
    payment: CashPosting | None


@dataclass(frozen=True, slots=True)
class TaxSchedule:
    """Actual and hypothetical schedules with auditable input and rule provenance."""

    case: UKTaxCase
    pools: tuple[tuple[TaxPoolRow, ...], ...]
    unlevered: tuple[TaxPeriodResult, ...]
    actual: tuple[TaxPeriodResult, ...]
    exclusions: tuple[str, ...] = _EXCLUSIONS

    @property
    def postings(self) -> tuple[CashPosting, ...]:
        """Return projected actual CT payments in settlement order."""
        return tuple(
            sorted(
                (row.payment for row in self.actual if row.payment is not None),
                key=lambda posting: (posting.on, posting.posting_id),
            )
        )

    def combine_cash(
        self, base_postings: Iterable[CashPosting]
    ) -> tuple[CashPosting, ...]:
        """Combine actual tax cash with other movements once."""
        combined = (*base_postings, *self.postings)
        ids = {posting.posting_id for posting in combined}
        if len(ids) != len(combined):
            raise ValueError("Duplicate cash posting ID in combined tax cash schedule.")
        hypothetical_ids = {
            row.payment.posting_id for row in self.unlevered if row.payment is not None
        }
        if ids.intersection(hypothetical_ids) or any(
            posting.accrual_id in hypothetical_ids for posting in combined
        ):
            raise ValueError("Hypothetical CT payments cannot enter actual cash.")
        accruals = [
            (posting.account.entity_id, posting.accrual_id)
            for posting in combined
            if posting.accrual_id is not None
        ]
        if len(set(accruals)) != len(accruals):
            raise ValueError("Duplicate cash settlement of an accrual.")
        return tuple(
            sorted(combined, key=lambda posting: (posting.on, posting.posting_id))
        )


def _valid_period(period: UKTaxPeriod, expected_start: date) -> None:
    _require_id(period.period_id, "Tax period ID")
    _require_date(period.start, "Tax period start")
    _require_date(period.end, "Tax period end")
    if period.start != expected_start or period.start.day != 1:
        raise ValueError(
            "Tax periods must be consecutive and start at a month boundary."
        )
    if not _RULES_START <= period.start <= period.end < _RULES_END:
        raise ValueError("Tax period falls outside the dated UK rule profile.")
    if period.end != period.start.replace(year=period.start.year + 1) - _ONE_DAY:
        raise ValueError("Only full twelve-month UK tax periods are supported.")


def _unique(ids: set[str], value: str, label: str) -> None:
    if value in ids:
        raise ValueError(f"Duplicate {label}.")
    ids.add(value)


def _start_losses(losses: tuple[TaxLoss, ...], opening_on: date) -> tuple[TaxLoss, ...]:
    ordered = tuple(sorted(losses, key=lambda item: item.start))
    previous_end = date.min
    for loss in ordered:
        if not previous_end < loss.start <= loss.end <= opening_on:
            raise ValueError("Opening loss vintages must be prior and nonoverlapping.")
        previous_end = loss.end
    return ordered


def _allocation(period: UKTaxPeriod) -> tuple[int, int]:
    old_days = max(0, (min(period.end + _ONE_DAY, _CHANGE) - period.start).days)
    return old_days, (period.end - period.start).days + 1 - old_days


def _pool_rates(period: UKTaxPeriod) -> tuple[Fraction, Fraction]:
    old, new = _allocation(period)
    # FA 2026 s28 rounds the hybrid percentage upward to two decimal places.
    main = ceil(Fraction(old * 1800 + new * 1400, old + new))
    return Fraction(main, 10_000), Fraction(6, 100)


def _roll_pool(
    pool: _Pool,
    opening: int,
    additions: int,
    sales: int,
    rate: Fraction,
) -> TaxPoolRow:
    net = opening + additions - sales
    charge = max(0, -net)
    allowance = _pence(max(0, net) * rate)
    return TaxPoolRow(
        pool,
        opening,
        additions,
        sales,
        rate,
        allowance,
        charge,
        max(0, net) - allowance,
    )


def _check_activity(
    period: UKTaxPeriod,
    sources: set[str],
    registry: dict[str, TaxAsset | None],
) -> dict[_Pool, int]:
    activity: tuple[TaxAccrual | TaxAsset | TaxSale, ...] = (
        *period.operating,
        *period.finance,
        *period.additions,
        *period.sales,
    )
    for item in activity:
        on = item.eligible_on if isinstance(item, TaxAsset) else item.on
        if not period.start <= on <= period.end:
            raise ValueError("Tax activity date must fall in its accounting period.")
        _unique(sources, item.source_id, "tax source ID")
    for asset in period.additions:
        if asset.asset_id in registry:
            raise ValueError("Duplicate registered tax asset ID.")
        registry[asset.asset_id] = asset

    disposals: dict[_Pool, int] = {"main": 0, "special": 0}
    for sale in period.sales:
        sold_asset = registry.get(sale.asset_id)
        if sold_asset is None or sale.on < sold_asset.eligible_on:
            raise ValueError("Sale requires an owned asset and valid eligibility date.")
        if sale.proceeds_minor > sold_asset.cost_minor:
            raise ValueError(
                "Sale above qualifying cost requires separate gains treatment."
            )
        disposals[sold_asset.pool] += int(sale.proceeds_minor)
        registry[sale.asset_id] = None
    return disposals


def _accrual_totals(period: UKTaxPeriod) -> tuple[int, int]:
    if not period.operating or not period.finance:
        raise ValueError(
            "Provide operating and finance accruals, including explicit zeros."
        )
    if any(line.category == "eligible_interest" for line in period.operating) or any(
        line.category != "eligible_interest" for line in period.finance
    ):
        raise ValueError(
            "Allocate operating and eligible trading interest sources separately."
        )
    interest = sum(int(line.amount_minor) for line in period.finance)
    if interest > _INTEREST_FLOOR:
        raise ValueError(
            "Interest above the de minimis requires an external CIR determination."
        )
    return sum(int(line.amount_minor) for line in period.operating), interest


def _roll_losses(
    period: UKTaxPeriod,
    opening: tuple[TaxLoss, ...],
    profit: int,
) -> tuple[int, tuple[TaxLossRow, ...], tuple[TaxLoss, ...]]:
    positive = max(0, profit)
    maximum = _LOSS_ALLOWANCE + max(0, positive - _LOSS_ALLOWANCE) // 2
    remaining = min(positive, maximum)
    rows = []
    closing = []
    for loss in opening:
        used = min(loss.amount_minor, remaining)
        balance = loss.amount_minor - used
        remaining -= used
        rows.append(TaxLossRow(loss, used, balance))
        if balance:
            closing.append(TaxLoss(loss.start, loss.end, balance, loss.evidence))
    if profit < 0:
        created = TaxLoss(period.start, period.end, -profit, period.period_id)
        closing.append(created)
        rows.append(TaxLossRow(created, 0, -profit, -profit))
    return positive - sum(row.used_minor for row in rows), tuple(rows), tuple(closing)


def _financial_year_tax(
    period: UKTaxPeriod, taxable: int
) -> tuple[TaxFinancialYear, ...]:
    # Both financial years have identical bands and rates. Allocate the
    # full-year calculation by days, without multiplying the thresholds.
    relief = (
        Fraction(3, 200) * max(0, _UPPER - taxable) if taxable > _LOWER else Fraction(0)
    )
    whole = (
        taxable * Fraction(19, 100)
        if taxable <= _LOWER
        else taxable * Fraction(1, 4) - relief
    )
    days = _allocation(period)
    rows = []
    for start, duration in zip((_RULES_START, _CHANGE), days, strict=True):
        if duration:
            share = Fraction(duration, sum(days))
            rows.append(
                TaxFinancialYear(
                    start, duration, taxable * share, relief * share, whole * share
                )
            )
    return tuple(rows)


def _settlement(
    case: UKTaxCase,
    period: UKTaxPeriod,
    basis: _Basis,
    amount: int,
) -> tuple[date, CashPosting | None]:
    month_index = period.end.month - 1 + 10
    due = date(period.end.year + month_index // 12, month_index % 12 + 1, 1)
    paid_on = period.actual_paid_on if basis == "actual" else period.unlevered_paid_on
    if paid_on is not None:
        _require_date(paid_on, "Projected tax payment date")
        if not period.end < paid_on <= due:
            raise ValueError(
                "Tax payment must follow close and meet the ordinary deadline."
            )
    if amount == 0:
        return due, None
    if paid_on is None:
        raise ValueError("Positive current tax requires a projected bank payment date.")
    posting_id = (
        f"ct:{case.account.entity_id!r}:{case.case_id!r}:{basis}:{period.start}"
    )
    return due, CashPosting(
        posting_id, case.account, paid_on, -amount, accrual_id=posting_id
    )


def _period_result(
    case: UKTaxCase,
    period: UKTaxPeriod,
    basis: _Basis,
    operating: int,
    interest: int,
    pools: tuple[TaxPoolRow, ...],
    opening_losses: tuple[TaxLoss, ...],
) -> tuple[TaxPeriodResult, tuple[TaxLoss, ...]]:
    profit = (
        operating
        - interest
        + sum(row.charge_minor - row.allowance_minor for row in pools)
    )
    taxable, losses, closing_losses = _roll_losses(period, opening_losses, profit)
    if taxable > _ORDINARY_LIMIT:
        raise ValueError(
            "Taxable profits above £1.5m require an external CT payment plan."
        )
    years = _financial_year_tax(period, taxable)
    liability = _pence(sum((year.tax_minor for year in years), Fraction(0)))
    due, payment = _settlement(case, period, basis, liability)
    return TaxPeriodResult(
        period,
        operating,
        interest,
        profit,
        losses,
        taxable,
        years,
        liability,
        due,
        payment,
    ), closing_losses


def _open_registry(
    opening: TaxOpening, sources: set[str]
) -> dict[str, TaxAsset | None]:
    registry: dict[str, TaxAsset | None] = {}
    for asset in opening.assets:
        if asset.asset_id in registry or asset.eligible_on > opening.as_of:
            raise ValueError("Opening asset IDs must be unique and already eligible.")
        _unique(sources, asset.source_id, "tax source ID")
        registry[asset.asset_id] = asset
    return registry


def calculate_tax(case: UKTaxCase) -> TaxSchedule:
    """Calculate UK corporation tax on actual and unlevered project assumptions."""
    _require_id(case.case_id, "Tax case ID")
    if not isinstance(case.account, CashAccount) or case.account.currency != "GBP":
        raise ValueError("UK corporation tax requires one GBP cash account.")
    if case.rule_id != _RULE_ID or not isinstance(case.scope, UKTaxScope):
        raise ValueError("Specify the supported versioned UK tax profile and scope.")
    if not case.periods:
        raise ValueError("Specify at least one accounting period.")
    opening = case.opening
    _require_date(opening.as_of, "Opening tax balance date")
    _require_id(opening.evidence, "Opening tax balance evidence")
    if _nonnegative(opening.restricted_interest_minor, "Restricted interest"):
        raise ValueError(
            "Opening restricted interest requires an external CIR determination."
        )
    balances = (
        _nonnegative(opening.main_minor, "Opening main pool"),
        _nonnegative(opening.special_minor, "Opening special pool"),
    )
    sources: set[str] = set()
    period_ids: set[str] = set()
    registry = _open_registry(opening, sources)
    expected = opening.as_of + _ONE_DAY
    unlevered_losses = _start_losses(opening.unlevered_losses, opening.as_of)
    actual_losses = _start_losses(opening.actual_losses, opening.as_of)
    all_pools = []
    unlevered = []
    actual = []
    for period in case.periods:
        _valid_period(period, expected)
        _unique(period_ids, period.period_id, "tax period ID")
        sales = _check_activity(period, sources, registry)
        operating, interest = _accrual_totals(period)
        pools = tuple(
            _roll_pool(
                pool,
                start,
                sum(
                    int(asset.cost_minor)
                    for asset in period.additions
                    if asset.pool == pool
                ),
                sales[pool],
                rate,
            )
            for pool, start, rate in zip(
                _POOLS, balances, _pool_rates(period), strict=True
            )
        )
        u, unlevered_losses = _period_result(
            case, period, "unlevered", operating, 0, pools, unlevered_losses
        )
        a, actual_losses = _period_result(
            case, period, "actual", operating, interest, pools, actual_losses
        )
        all_pools.append(pools)
        unlevered.append(u)
        actual.append(a)
        balances = (pools[0].closing_minor, pools[1].closing_minor)
        expected = period.end + _ONE_DAY
    return TaxSchedule(case, tuple(all_pools), tuple(unlevered), tuple(actual))
