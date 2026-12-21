"""Dated current corporation tax for supported project trading cases."""

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, timedelta
from fractions import Fraction
from math import ceil
from typing import Literal

from .cash import CashAccount, CashPosting, _minor_units, _require_id
from .dated import _require_date
from .tax_cash import (
    UKVAT,
    TaxCashAdjustment,
    TaxReturnCash,
    UKWithholding,
    _ancillary_cash,
    _month_start,
)
from .tax_ie_cash import IrishVAT, IrishWithholding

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
_FIRST_LARGE_LIMIT = 1_000_000_000
_LARGE_LIMIT = 2_000_000_000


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
        )
        if any(value is not True for value in confirmations):
            raise ValueError("The UK tax profile requires all scope confirmations.")
        if (
            type(self.vat_excluded) is not bool
            or type(self.withholding_excluded) is not bool
        ):
            raise ValueError("Specify explicit VAT and withholding coverage.")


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
class TaxInterestDetermination:
    """Externally determined trading CIR amounts for one aligned full year.

    Evidence identifies the standalone group's calculation. For reactivation,
    identify the reporting-company allocation and the independent release limit.
    """

    evidence: str
    capacity_minor: int
    disallowed_minor: int
    reactivated_minor: int = 0
    reactivation_limit_minor: int = 0
    reactivation_evidence: str | None = None

    def __post_init__(self) -> None:
        """Validate source and amount types."""
        _require_id(self.evidence, "CIR determination evidence")
        for field in (
            "capacity_minor",
            "disallowed_minor",
            "reactivated_minor",
            "reactivation_limit_minor",
        ):
            object.__setattr__(self, field, _nonnegative(getattr(self, field), field))
        if self.reactivation_limit_minor or self.reactivated_minor:
            _require_id(
                self.reactivation_evidence or "",
                "CIR reporting-company allocation evidence",
            )


@dataclass(frozen=True, slots=True)
class TaxInterestRow:
    """Reconcile qualifying finance and the separate restricted-interest stock."""

    debit_minor: int
    opening_minor: int
    disallowed_minor: int
    reactivated_minor: int

    @property
    def deduction_minor(self) -> int:
        """Return the actual trade deduction."""
        return self.debit_minor - self.disallowed_minor + self.reactivated_minor

    @property
    def closing_minor(self) -> int:
        """Return the unreactivated balance."""
        return self.opening_minor + self.disallowed_minor - self.reactivated_minor


@dataclass(frozen=True, slots=True)
class TaxInstalmentPlan:
    """Confirmed standard large-company payments on a full-year forecast.

    Evidence confirms the regime, including prior-year status and absence of
    exceptions. The four bank dates correspond to the four nominal deadlines.
    """

    evidence: str
    paid_on: tuple[date, ...]

    def __post_init__(self) -> None:
        """Freeze the four forecast bank dates."""
        _require_id(self.evidence, "Instalment regime evidence")
        object.__setattr__(self, "paid_on", tuple(self.paid_on))
        if len(self.paid_on) != 4:
            raise ValueError("Provide four projected CT instalment dates.")
        for on in self.paid_on:
            _require_date(on, "Projected CT instalment date")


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
    interest_determination: TaxInterestDetermination | None = None
    unlevered_instalments: TaxInstalmentPlan | None = None
    actual_instalments: TaxInstalmentPlan | None = None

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
    vat: UKVAT | None = None
    withholding: UKWithholding | None = None

    def __post_init__(self) -> None:
        """Freeze the accounting period sequence."""
        object.__setattr__(self, "periods", tuple(self.periods))


@dataclass(frozen=True, slots=True)
class IrishTaxScope:
    """Evidence for a continuing Irish ordinary trade and the stated claims."""

    evidence: str
    ordinary_irish_trade: bool
    no_opening_loss_or_interest_balances: bool
    same_trade_carryforward_only: bool
    small_company_current_year_ros: bool
    vat_excluded: bool
    withholding_excluded: bool

    def __post_init__(self) -> None:
        """Require affirmative scope and explicit ancillary coverage."""
        _require_id(self.evidence, "Irish tax scope evidence")
        if any(
            value is not True
            for value in (
                self.ordinary_irish_trade,
                self.no_opening_loss_or_interest_balances,
                self.same_trade_carryforward_only,
                self.small_company_current_year_ros,
            )
        ):
            raise ValueError("The Irish tax profile requires all scope confirmations.")
        if (
            type(self.vat_excluded) is not bool
            or type(self.withholding_excluded) is not bool
        ):
            raise ValueError("Specify explicit Irish VAT and withholding coverage.")


@dataclass(frozen=True, slots=True)
class IrishInterestLimit:
    """Part 35D classification of the complete eligible debit for one full year.

    The ordinary 30% route requires confirmed single-rate tax EBITDA and no
    exemptions, elections, interest income, opening capacity or other offsets.
    An entity outside the legal standalone exemption can still be modeled on
    its own for tax purposes.
    """

    evidence: str
    treatment: Literal["de_minimis", "ordinary_30_percent"]
    tax_ebitda_minor: int | None = None
    standalone_exemption_unavailable: bool = False

    def __post_init__(self) -> None:
        """Validate the supplied Part 35D classification and amounts."""
        _require_id(self.evidence, "Irish Part 35D evidence")
        if (
            self.treatment == "de_minimis"
            and self.tax_ebitda_minor is None
            and self.standalone_exemption_unavailable is False
        ):
            return
        if self.treatment != "ordinary_30_percent" or self.tax_ebitda_minor is None:
            raise ValueError("Specify a supported Irish Part 35D treatment and inputs.")
        if self.standalone_exemption_unavailable is not True:
            raise ValueError(
                "Confirm that the Irish standalone exemption is unavailable."
            )
        object.__setattr__(
            self, "tax_ebitda_minor", _nonnegative(self.tax_ebitda_minor, "Tax EBITDA")
        )


@dataclass(frozen=True, slots=True)
class IrishPlantAsset:
    """Owned ordinary plant with documented expenditure and trade use dates.

    The confirmation covers ordinary relief, continuous wholly exclusive
    trade use from first use, and ownership through the case close.
    """

    asset_id: str
    source_id: str
    expenditure_on: date
    first_in_use_on: date
    expenditure_minor: int
    qualifying_cost_minor: int
    evidence: str
    ordinary_owned_trade_plant: bool
    opening_claimed_minor: int = 0

    def __post_init__(self) -> None:
        """Check identity, dates, cost and scope evidence."""
        _require_id(self.asset_id, "Irish plant asset ID")
        _require_id(self.source_id, "Irish plant expenditure source ID")
        _require_id(self.evidence, "Irish plant eligibility and use evidence")
        _require_date(self.expenditure_on, "Irish plant expenditure date")
        _require_date(self.first_in_use_on, "Irish plant first use date")
        if not date(2003, 2, 1) <= self.expenditure_on <= self.first_in_use_on:
            raise ValueError(
                "Irish plant requires supported expenditure and first use dates."
            )
        if self.ordinary_owned_trade_plant is not True:
            raise ValueError(
                "Irish plant requires ordinary owned trade use without disposals, "
                "cessation, leasing or accelerated relief."
            )
        for name in (
            "expenditure_minor",
            "qualifying_cost_minor",
            "opening_claimed_minor",
        ):
            object.__setattr__(self, name, _nonnegative(getattr(self, name), name))
        if not 0 < self.qualifying_cost_minor <= self.expenditure_minor:
            raise ValueError(
                "Irish qualifying original cost must be positive and within spend."
            )
        if self.opening_claimed_minor > self.qualifying_cost_minor:
            raise ValueError(
                "Opening Irish plant claims cannot exceed qualifying original cost."
            )


@dataclass(frozen=True, slots=True)
class IrishPlantAllowanceRow:
    """One period's original-cost and cumulative-allowance movement in EUR cents."""

    asset: IrishPlantAsset
    opening_cost_minor: int
    additions_minor: int
    closing_cost_minor: int
    opening_claimed_minor: int
    allowance_minor: int
    closing_claimed_minor: int

    @property
    def unallowed_minor(self) -> int:
        """Return the original cost still unallowed at period close."""
        return self.closing_cost_minor - self.closing_claimed_minor


@dataclass(frozen=True, slots=True)
class IrishTaxPaymentPlan:
    """Projected preliminary and balance bank dates on one calculation basis."""

    evidence: str
    preliminary_on: date
    balance_on: date

    def __post_init__(self) -> None:
        """Validate dates and their evidence."""
        _require_id(self.evidence, "Irish tax payment evidence")
        _require_date(self.preliminary_on, "Irish preliminary tax payment date")
        _require_date(self.balance_on, "Irish balance tax payment date")


@dataclass(frozen=True, slots=True)
class IrishTaxPeriod:
    """A calendar accounting year of a continuing Irish trade."""

    period_id: str
    start: date
    end: date
    operating: tuple[TaxAccrual, ...]
    finance: tuple[TaxAccrual, ...]
    interest_limit: IrishInterestLimit
    unlevered_payments: IrishTaxPaymentPlan | None = None
    actual_payments: IrishTaxPaymentPlan | None = None

    def __post_init__(self) -> None:
        """Freeze the activity records."""
        object.__setattr__(self, "operating", tuple(self.operating))
        object.__setattr__(self, "finance", tuple(self.finance))


@dataclass(frozen=True, slots=True)
class IrishTaxCase:
    """One Irish entity in EUR cents, with separate actual and hypothetical bases."""

    case_id: str
    account: CashAccount
    rule_id: str
    scope: IrishTaxScope
    prior_unlevered_ct_minor: int
    prior_actual_ct_minor: int
    prior_period_evidence: str
    periods: tuple[IrishTaxPeriod, ...]
    vat: IrishVAT | None = None
    withholding: IrishWithholding | None = None
    plant_assets: tuple[IrishPlantAsset, ...] = ()

    def __post_init__(self) -> None:
        """Freeze the accounting period sequence."""
        object.__setattr__(self, "periods", tuple(self.periods))
        object.__setattr__(self, "plant_assets", tuple(self.plant_assets))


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

    period: UKTaxPeriod | IrishTaxPeriod
    operating_minor: int
    interest_minor: int
    before_losses_minor: int
    losses: tuple[TaxLossRow, ...]
    taxable_minor: int
    financial_years: tuple[TaxFinancialYear, ...]
    liability_minor: int
    due_on: date
    payment: CashPosting | None
    settlements: tuple[TaxReturnCash, ...]
    interest: TaxInterestRow


@dataclass(frozen=True, slots=True)
class TaxSchedule:
    """Actual and hypothetical schedules with auditable input and rule provenance."""

    case: UKTaxCase | IrishTaxCase
    pools: tuple[tuple[TaxPoolRow, ...], ...]
    unlevered: tuple[TaxPeriodResult, ...]
    actual: tuple[TaxPeriodResult, ...]
    vat_returns: tuple[TaxReturnCash, ...] = ()
    withholding_returns: tuple[TaxReturnCash, ...] = ()
    adjustments: tuple[TaxCashAdjustment, ...] = ()
    irish_plant_allowances: tuple[tuple[IrishPlantAllowanceRow, ...], ...] = ()

    @property
    def exclusions(self) -> tuple[str, ...]:
        """Identify the ancillary schedules excluded by the caller."""
        return tuple(
            label
            for label, value in (
                ("VAT", self.case.vat),
                ("withholding", self.case.withholding),
            )
            if value is None
        )

    @property
    def postings(self) -> tuple[CashPosting, ...]:
        """Return actual CT and ancillary remittances in settlement order."""
        settlements = (
            *(settlement for row in self.actual for settlement in row.settlements),
            *self.vat_returns,
            *self.withholding_returns,
        )
        return tuple(
            sorted(
                (row.posting for row in settlements if row.posting is not None),
                key=lambda posting: (posting.on, posting.posting_id),
            )
        )

    def combine_cash(
        self, base_postings: Iterable[CashPosting]
    ) -> tuple[CashPosting, ...]:
        """Combine actual tax cash with other movements once."""
        base = tuple(base_postings)
        matched = {posting.posting_id: posting for posting in base}
        if len(matched) != len(base):
            raise ValueError("Duplicate cash posting ID in combined tax cash schedule.")
        adjustments = {row.source_id: row for row in self.adjustments}
        for adjustment in self.adjustments:
            posting = matched.get(adjustment.source_id)
            if (
                posting is None
                or posting.account != self.case.account
                or posting.on != adjustment.on
                or posting.amount_minor != adjustment.expected_minor
                or posting.transfer_id is not None
            ):
                raise ValueError(
                    "Tax adjustment requires the original evidenced cash posting."
                )
        cash = []
        for posting in base:
            row = adjustments.get(posting.posting_id)
            if row is None:
                cash.append(posting)
            elif row.replaces_source:
                cash.append(
                    CashPosting(
                        row.adjustment_id,
                        posting.account,
                        posting.on,
                        row.amount_minor,
                        accrual_id=posting.accrual_id,
                    )
                )
            else:
                cash.extend(
                    (
                        posting,
                        CashPosting(
                            row.adjustment_id,
                            posting.account,
                            posting.on,
                            row.amount_minor,
                        ),
                    )
                )
        combined = (*cash, *self.postings)
        ids = {posting.posting_id for posting in combined}
        if len(ids) != len(combined):
            raise ValueError("Duplicate cash posting ID in combined tax cash schedule.")
        hypothetical_ids = {
            item.posting.posting_id
            for row in self.unlevered
            for item in row.settlements
            if item.posting is not None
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
    if not isinstance(period, UKTaxPeriod):
        raise ValueError("UK tax requires UK accounting periods.")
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


def _accrual_totals(period: UKTaxPeriod | IrishTaxPeriod) -> tuple[int, int]:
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
    return (
        sum(int(line.amount_minor) for line in period.operating),
        sum(int(line.amount_minor) for line in period.finance),
    )


def _interest_row(
    debit: int,
    opening: int,
    decision: TaxInterestDetermination | None,
) -> TaxInterestRow:
    if decision is None:
        if debit > _INTEREST_FLOOR or opening:
            raise ValueError(
                "Interest or carried restrictions require external CIR evidence."
            )
        return TaxInterestRow(debit, opening, 0, 0)
    if decision.capacity_minor < _INTEREST_FLOOR or decision.disallowed_minor != max(
        0, debit - decision.capacity_minor
    ):
        raise ValueError(
            "External CIR capacity and current disallowance do not reconcile."
        )
    if decision.reactivation_limit_minor > max(0, decision.capacity_minor - debit):
        raise ValueError(
            "CIR reactivation limit exceeds the remaining evidenced capacity."
        )
    if decision.reactivated_minor != min(opening, decision.reactivation_limit_minor):
        raise ValueError(
            "CIR reactivation must match opening stock and the evidenced limit."
        )
    if decision.disallowed_minor and decision.reactivated_minor:
        raise ValueError(
            "Combined CIR disallowance and reactivation are outside this profile."
        )
    return TaxInterestRow(
        debit, opening, decision.disallowed_minor, decision.reactivated_minor
    )


def _roll_losses(
    period: UKTaxPeriod,
    opening: tuple[TaxLoss, ...],
    profit: int,
) -> tuple[int, tuple[TaxLossRow, ...], tuple[TaxLoss, ...]]:
    positive = max(0, profit)
    maximum = _LOSS_ALLOWANCE + max(0, positive - _LOSS_ALLOWANCE) // 2
    return _apply_losses(period, opening, profit, maximum)


def _apply_losses(
    period: UKTaxPeriod | IrishTaxPeriod,
    opening: tuple[TaxLoss, ...],
    profit: int,
    maximum: int,
) -> tuple[int, tuple[TaxLossRow, ...], tuple[TaxLoss, ...]]:
    positive = max(0, profit)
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


def _instalments(
    account: CashAccount,
    prefix: str,
    period: UKTaxPeriod,
    taxable: int,
    amount: int,
    plan: TaxInstalmentPlan,
) -> tuple[TaxReturnCash, ...]:
    # SI 1998/3175 and HMRC guidance for confirmed full-year large companies.
    if not _ORDINARY_LIMIT < taxable <= _LARGE_LIMIT:
        raise ValueError(
            "CT instalments require the supported large-company profit band."
        )
    rows = []
    previous = 0
    for index, paid in enumerate(plan.paid_on, 1):
        due = _month_start(period.start, 3 * index + 3).replace(day=14)
        if not period.start <= paid <= due or (
            index > 1 and paid <= plan.paid_on[index - 2]
        ):
            raise ValueError(
                "CT instalment bank dates must be ordered and meet each deadline."
            )
        cumulative = _pence(Fraction(amount * index, 4))
        leg = cumulative - previous
        key = f"{prefix}:instalment:{index}"
        posting = CashPosting(key, account, paid, -leg, accrual_id=key)
        rows.append(TaxReturnCash(period.end, due, leg, posting))
        previous = cumulative
    return tuple(rows)


def _settlement(
    case: UKTaxCase,
    period: UKTaxPeriod,
    basis: _Basis,
    taxable: int,
    amount: int,
    previous_taxable: int | None,
) -> tuple[date, CashPosting | None, tuple[TaxReturnCash, ...]]:
    prefix = f"ct:{case.account.entity_id!r}:{case.case_id!r}:{basis}:{period.start}"
    paid_on = period.actual_paid_on if basis == "actual" else period.unlevered_paid_on
    plan = (
        period.actual_instalments if basis == "actual" else period.unlevered_instalments
    )
    first_large = (
        _ORDINARY_LIMIT < taxable <= _FIRST_LARGE_LIMIT
        and previous_taxable is not None
        and previous_taxable <= _ORDINARY_LIMIT
    )
    if plan is not None:
        if paid_on is not None:
            raise ValueError("Choose ordinary CT payment or an instalment plan.")
        if first_large:
            raise ValueError(
                "CT instalment plan conflicts with the first-large-year exception."
            )
        rows = _instalments(case.account, prefix, period, taxable, amount, plan)
        return _month_start(period.start, 15).replace(day=14), None, rows
    if taxable > _LARGE_LIMIT:
        raise ValueError("Very large company CT payments are outside this profile.")
    if taxable > _ORDINARY_LIMIT and not first_large:
        raise ValueError(
            "Taxable profits above £1.5m require an external CT payment plan "
            "or a supported first-large-year exception."
        )
    due = _month_start(period.end, 10)
    if paid_on is not None:
        _require_date(paid_on, "Projected tax payment date")
        if not period.end < paid_on <= due:
            raise ValueError(
                "Tax payment must follow close and meet the ordinary deadline."
            )
    if amount == 0:
        return due, None, ()
    if paid_on is None:
        raise ValueError("Positive current tax requires a projected bank payment date.")
    posting = CashPosting(prefix, case.account, paid_on, -amount, accrual_id=prefix)
    return due, posting, (TaxReturnCash(period.end, due, amount, posting),)


def _period_result(
    case: UKTaxCase,
    period: UKTaxPeriod,
    basis: _Basis,
    operating: int,
    interest: TaxInterestRow,
    pools: tuple[TaxPoolRow, ...],
    opening_losses: tuple[TaxLoss, ...],
    previous_taxable: int | None,
) -> tuple[TaxPeriodResult, tuple[TaxLoss, ...]]:
    profit = (
        operating
        - interest.deduction_minor
        + sum(row.charge_minor - row.allowance_minor for row in pools)
    )
    taxable, losses, closing_losses = _roll_losses(period, opening_losses, profit)
    years = _financial_year_tax(period, taxable)
    liability = _pence(sum((year.tax_minor for year in years), Fraction(0)))
    due, payment, settlements = _settlement(
        case, period, basis, taxable, liability, previous_taxable
    )
    return TaxPeriodResult(
        period,
        operating,
        interest.deduction_minor,
        profit,
        losses,
        taxable,
        years,
        liability,
        due,
        payment,
        settlements,
        interest,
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


def calculate_tax(case: UKTaxCase | IrishTaxCase) -> TaxSchedule:
    """Calculate current tax under the case's jurisdiction-specific rules."""
    if isinstance(case, IrishTaxCase):
        from .tax_ie import _calculate_irish_tax

        return _calculate_irish_tax(case)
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
    restricted = _nonnegative(opening.restricted_interest_minor, "Restricted interest")
    if case.scope.vat_excluded != (
        case.vat is None
    ) or case.scope.withholding_excluded != (case.withholding is None):
        raise ValueError(
            "Ancillary data must agree with the explicit VAT and withholding scope."
        )
    if (case.vat is not None and not isinstance(case.vat, UKVAT)) or (
        case.withholding is not None and not isinstance(case.withholding, UKWithholding)
    ):
        raise ValueError("UK tax requires UK VAT and withholding inputs.")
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
    unlevered: list[TaxPeriodResult] = []
    actual: list[TaxPeriodResult] = []
    for period in case.periods:
        _valid_period(period, expected)
        _unique(period_ids, period.period_id, "tax period ID")
        sales = _check_activity(period, sources, registry)
        operating, debit = _accrual_totals(period)
        interest = _interest_row(debit, restricted, period.interest_determination)
        restricted = interest.closing_minor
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
            case,
            period,
            "unlevered",
            operating,
            TaxInterestRow(0, 0, 0, 0),
            pools,
            unlevered_losses,
            unlevered[-1].taxable_minor if unlevered else None,
        )
        a, actual_losses = _period_result(
            case,
            period,
            "actual",
            operating,
            interest,
            pools,
            actual_losses,
            actual[-1].taxable_minor if actual else None,
        )
        all_pools.append(pools)
        unlevered.append(u)
        actual.append(a)
        balances = (pools[0].closing_minor, pools[1].closing_minor)
        expected = period.end + _ONE_DAY
    vat, withholding, adjustments = _ancillary_cash(
        case.account,
        case.case_id,
        tuple((period.start, period.end) for period in case.periods),
        case.vat,
        case.withholding,
    )
    return TaxSchedule(
        case,
        tuple(all_pools),
        tuple(unlevered),
        tuple(actual),
        vat,
        withholding,
        adjustments,
    )
