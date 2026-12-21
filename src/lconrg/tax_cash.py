"""Cash timing for evidenced UK VAT invoices and yearly interest withholding."""

from calendar import monthrange
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Literal

from .cash import CashAccount, CashPosting, _minor_units, _require_id
from .dated import _require_date

_DAY = timedelta(days=1)
_WITHHOLDING_START = date(2025, 4, 6)
_WITHHOLDING_END = date(2027, 3, 31)


def _month_start(day: date, offset: int) -> date:
    month = day.month - 1 + offset
    return date(day.year + month // 12, month % 12 + 1, 1)


def _quarter_end(on: date) -> date:
    return _month_start(on, 3 - (on.month - 1) % 3) - _DAY


@dataclass(frozen=True, slots=True)
class VATPurchaseTerms:
    """Evidence for a single, undisputed purchase settled in full.

    The dates distinguish physical supply, issue of a VAT invoice and the
    evidenced date on which the full consideration became payable.
    """

    supplied_on: date
    invoiced_on: date
    payable_on: date
    evidence: str

    def __post_init__(self) -> None:
        """Validate the supported ordinary purchase chronology."""
        for day in (self.supplied_on, self.invoiced_on, self.payable_on):
            _require_date(day, "VAT purchase terms date")
        _require_id(
            self.evidence, "Undisputed full purchase and payment terms evidence"
        )
        if self.invoiced_on < self.supplied_on:
            raise ValueError("Advance purchase invoices are outside this VAT profile.")

    @property
    def tax_point(self) -> date:
        """Apply the ordinary invoice rule in VATA 1994 section 6."""
        if (self.invoiced_on - self.supplied_on).days <= 14:
            return self.invoiced_on
        return self.supplied_on

    @property
    def repayment_on(self) -> date:
        """Return the six-calendar-month anniversary of the s26A relevant date."""
        relevant = max(self.tax_point, self.payable_on)
        month = _month_start(relevant, 6)
        return month.replace(
            day=min(relevant.day, monthrange(month.year, month.month)[1])
        )


@dataclass(frozen=True, slots=True)
class VATInvoice:
    """Evidenced standard-rated invoice linked to an original net cash posting.

    Use positive amounts for sales and negative amounts for fully recoverable
    purchases. The caller determines the tax point and confirms entitlement.
    """

    source_id: str
    tax_point: date
    evidenced_on: date
    cash_on: date
    net_minor: int
    vat_minor: int
    evidence: str
    purchase_terms: VATPurchaseTerms | None = None

    def __post_init__(self) -> None:
        """Validate the supported invoice amounts and dates."""
        _require_id(self.source_id, "VAT net cash source ID")
        _require_id(self.evidence, "VAT entitlement and invoice evidence")
        for day in (self.tax_point, self.evidenced_on, self.cash_on):
            _require_date(day, "VAT invoice date")
        net = _minor_units(self.net_minor, "VAT net cash")
        vat = _minor_units(self.vat_minor, "Invoice VAT")
        if not net or net != 5 * vat:
            raise ValueError("Invoice VAT must match 20% in exact pence.")
        if not self.tax_point <= self.evidenced_on <= _quarter_end(self.tax_point):
            raise ValueError("VAT evidence must be available in the tax-point quarter.")
        if self.cash_on < self.tax_point:
            raise ValueError(
                "VAT cash before the supplied tax point is outside this profile."
            )
        self._validate_purchase_terms(net)
        object.__setattr__(self, "net_minor", net)
        object.__setattr__(self, "vat_minor", vat)

    def _validate_purchase_terms(self, net: int) -> None:
        terms = self.purchase_terms
        if net > 0:
            if terms is not None:
                raise ValueError("Purchase terms apply only to input VAT.")
            return
        if not isinstance(terms, VATPurchaseTerms):
            raise ValueError(
                "Input VAT requires evidenced supply, invoice and payment due dates."
            )
        if self.tax_point != terms.tax_point or self.evidenced_on < terms.invoiced_on:
            raise ValueError(
                "Purchase tax point and invoice evidence must match the terms."
            )
        if self.cash_on < terms.invoiced_on:
            raise ValueError(
                "Purchase settlement before invoicing is outside this profile."
            )


@dataclass(frozen=True, slots=True)
class InterestWithholding:
    """Gross local-currency yearly interest and its confirmed legal treatment."""

    source_id: str
    on: date
    gross_minor: int
    treatment: Literal["deduct", "uk_corporate_exception"]
    evidence: str

    def __post_init__(self) -> None:
        """Validate a supported interest cash classification."""
        _require_id(self.source_id, "Gross interest cash source ID")
        _require_id(self.evidence, "Withholding treatment evidence")
        _require_date(self.on, "Interest payment date")
        if not _WITHHOLDING_START <= self.on <= _WITHHOLDING_END:
            raise ValueError(
                "Interest payment is outside the dated withholding profile."
            )
        gross = _minor_units(self.gross_minor, "Gross interest")
        if gross <= 0:
            raise ValueError("Gross interest must be a positive amount.")
        if self.treatment == "deduct":
            if gross % 5:
                raise ValueError("Withholding must be exactly representable in pence.")
        elif self.treatment != "uk_corporate_exception":
            raise ValueError("Unsupported interest withholding treatment.")
        object.__setattr__(self, "gross_minor", gross)

    @property
    def withheld_minor(self) -> int:
        """Return deduction at the dated 20% savings basic rate where applicable."""
        return self.gross_minor // 5 if self.treatment == "deduct" else 0


@dataclass(frozen=True, slots=True)
class TaxRemittance:
    """Projected bank date for a tax return, including evidenced refund timing."""

    period_end: date
    on: date
    evidence: str
    filed_on: date | None = None

    def __post_init__(self) -> None:
        """Validate remittance dates and provenance."""
        _require_date(self.period_end, "Tax return end")
        _require_date(self.on, "Projected tax bank date")
        _require_id(self.evidence, "Projected remittance evidence")
        if self.filed_on is not None:
            _require_date(self.filed_on, "VAT return filing date")
            if self.filed_on <= self.period_end:
                raise ValueError("VAT return filing must follow the return close.")
        if self.on <= self.period_end:
            raise ValueError(
                "VAT and withholding remittances must follow the return close."
            )


@dataclass(frozen=True, slots=True)
class UKVAT:
    """Domestic standard-rated invoice basis with full recovery and ordinary quarters.

    Evidence confirms scope and complete classification of the VAT cash inputs.
    """

    evidence: str
    invoices: tuple[VATInvoice, ...]
    remittances: tuple[TaxRemittance, ...]

    def __post_init__(self) -> None:
        """Freeze invoices and bank dates."""
        _require_id(self.evidence, "VAT scope evidence")
        object.__setattr__(self, "invoices", tuple(self.invoices))
        object.__setattr__(self, "remittances", tuple(self.remittances))


@dataclass(frozen=True, slots=True)
class UKWithholding:
    """Complete evidenced inventory of UK-source yearly interest payments.

    For any UK corporate exception the payer confirms the beneficial-owner
    test, reasonable belief and absence of an applicable contrary direction.
    """

    evidence: str
    interest: tuple[InterestWithholding, ...]
    remittances: tuple[TaxRemittance, ...]

    def __post_init__(self) -> None:
        """Freeze interest payments and bank dates."""
        _require_id(self.evidence, "Withholding scope evidence")
        object.__setattr__(self, "interest", tuple(self.interest))
        object.__setattr__(self, "remittances", tuple(self.remittances))


@dataclass(frozen=True, slots=True)
class TaxReturnCash:
    """Liability or credit and its linked projected bank settlement."""

    period_end: date
    due_on: date | None
    balance_minor: int
    posting: CashPosting | None
    output_vat_minor: int = 0
    recoverable_vat_minor: int = 0
    withheld_by_tax_year: tuple[tuple[date, int], ...] = ()
    vat_clawback_minor: int = 0
    vat_restored_minor: int = 0


@dataclass(frozen=True, slots=True)
class TaxCashAdjustment:
    """Adjustment or replacement of a single original cash posting."""

    source_id: str
    on: date
    expected_minor: int
    adjustment_id: str
    amount_minor: int
    replaces_source: bool


def _remittance_index(entries: tuple[TaxRemittance, ...]) -> dict[date, TaxRemittance]:
    result = {item.period_end: item for item in entries}
    if len(result) != len(entries):
        raise ValueError("Duplicate remittance for one tax return.")
    return result


def _return_posting(
    account: CashAccount,
    key: str,
    balance: int,
    due: date | None,
    projected: TaxRemittance | None,
) -> CashPosting | None:
    if balance == 0:
        if projected is not None:
            raise ValueError("Zero-balance tax returns have no remittance.")
        return None
    if projected is None or (due is not None and projected.on > due):
        raise ValueError(
            "Provide an evidenced bank date meeting the tax return deadline."
        )
    return CashPosting(key, account, projected.on, -balance, accrual_id=key)


def _vat_quarter(on: date, start: date, end: date) -> date:
    close = _quarter_end(on)
    if _month_start(close, -2) < start or close > end:
        raise ValueError("VAT requires the complete return quarter within the case.")
    return close


def _record_late_vat(
    item: VATInvoice,
    window: tuple[date, date],
    projected: dict[date, TaxRemittance],
    clawbacks: dict[date, int],
    restorations: dict[date, int],
) -> None:
    terms = item.purchase_terms
    if terms is None or item.cash_on <= terms.repayment_on:
        return
    clawback = _vat_quarter(terms.repayment_on, *window)
    restoration = _vat_quarter(item.cash_on, *window)
    repayment = projected.get(clawback)
    # Regulation 172I requires a submitted clawback return and payment of
    # its VAT liability. Limit the profile to evidenced prior settlement.
    if (
        repayment is None
        or repayment.filed_on is None
        or max(repayment.on, repayment.filed_on) >= item.cash_on
    ):
        raise ValueError(
            "Late VAT purchase requires prior clawback filing and settlement evidence."
        )
    clawbacks[clawback] -= item.vat_minor
    restorations[restoration] -= item.vat_minor


def _vat_cash(
    account: CashAccount,
    prefix: str,
    start: date,
    end: date,
    schedule: UKVAT,
) -> tuple[tuple[TaxReturnCash, ...], tuple[TaxCashAdjustment, ...]]:
    quarterly: dict[date, list[int]] = defaultdict(list)
    clawbacks: dict[date, int] = defaultdict(int)
    restorations: dict[date, int] = defaultdict(int)
    projected = _remittance_index(schedule.remittances)
    adjustments = []
    for item in schedule.invoices:
        if not isinstance(item, VATInvoice):
            raise ValueError("UK VAT requires UK invoice inputs.")
        close = _vat_quarter(item.tax_point, start, end)
        quarterly[close].append(item.vat_minor)
        _record_late_vat(item, (start, end), projected, clawbacks, restorations)
        adjustments.append(
            TaxCashAdjustment(
                item.source_id,
                item.cash_on,
                item.net_minor,
                f"{prefix}:invoice:{item.source_id!r}",
                item.vat_minor,
                False,
            )
        )
    rows = []
    for close in sorted(quarterly.keys() | clawbacks.keys() | restorations.keys()):
        values = quarterly.get(close, ())
        output = sum(v for v in values if v > 0)
        repayment = clawbacks.get(close, 0)
        restored = restorations.get(close, 0)
        recoverable = restored - repayment - sum(v for v in values if v < 0)
        balance = output - recoverable
        deadline = _month_start(close, 2) + timedelta(days=6)
        due = deadline if balance > 0 else None
        remittance = projected.pop(close, None)
        if remittance and remittance.filed_on:
            if remittance.filed_on > deadline:
                raise ValueError("VAT filing must meet the ordinary return deadline.")
            if balance < 0 and remittance.on < remittance.filed_on:
                raise ValueError(
                    "VAT refund cannot precede the evidenced return filing."
                )
        posting = _return_posting(
            account, f"{prefix}:return:{close}", balance, due, remittance
        )
        rows.append(
            TaxReturnCash(
                close,
                due,
                balance,
                posting,
                output,
                recoverable,
                vat_clawback_minor=repayment,
                vat_restored_minor=restored,
            )
        )
    if projected:
        raise ValueError("VAT remittance has no matching return.")
    return tuple(rows), tuple(adjustments)


def _withholding_cash(
    account: CashAccount,
    prefix: str,
    periods: tuple[tuple[date, date], ...],
    schedule: UKWithholding,
) -> tuple[tuple[TaxReturnCash, ...], tuple[TaxCashAdjustment, ...]]:
    returns: dict[date, dict[date, int]] = defaultdict(lambda: defaultdict(int))
    projected = _remittance_index(schedule.remittances)
    adjustments = []
    for item in schedule.interest:
        if not isinstance(item, InterestWithholding):
            raise ValueError("UK withholding requires UK yearly interest inputs.")
        period_end = next(
            (end for start, end in periods if start <= item.on <= end), None
        )
        if period_end is None:
            raise ValueError(
                "Interest payment is outside the dated withholding profile."
            )
        withheld = item.withheld_minor
        # Even exempt items must match the evidenced gross cash posting.
        adjustments.append(
            TaxCashAdjustment(
                item.source_id,
                item.on,
                -item.gross_minor,
                f"{prefix}:net:{item.source_id!r}",
                -(item.gross_minor - withheld),
                True,
            )
        )
        if withheld:
            close = min(_quarter_end(item.on), period_end)
            april = date(item.on.year, 4, 6)
            tax_year = april if item.on >= april else april.replace(year=april.year - 1)
            returns[close][tax_year] += withheld
    rows = []
    for close, amounts in sorted(returns.items()):
        balance = sum(amounts.values())
        due = close + timedelta(days=14)
        posting = _return_posting(
            account,
            f"{prefix}:return:{close}",
            balance,
            due,
            projected.pop(close, None),
        )
        rows.append(
            TaxReturnCash(
                close,
                due,
                balance,
                posting,
                withheld_by_tax_year=tuple(sorted(amounts.items())),
            )
        )
    if projected:
        raise ValueError("Withholding remittance has no matching return.")
    return tuple(rows), tuple(adjustments)


def _ancillary_cash(
    account: CashAccount,
    case_id: str,
    periods: tuple[tuple[date, date], ...],
    vat: UKVAT | None,
    withholding: UKWithholding | None,
) -> tuple[
    tuple[TaxReturnCash, ...], tuple[TaxReturnCash, ...], tuple[TaxCashAdjustment, ...]
]:
    prefix = f"{account.entity_id!r}:{case_id!r}"
    vat_rows, vat_adjustments = (
        _vat_cash(account, f"vat:{prefix}", periods[0][0], periods[-1][1], vat)
        if vat is not None
        else ((), ())
    )
    wht_rows, wht_adjustments = (
        _withholding_cash(account, f"wht:{prefix}", periods, withholding)
        if withholding is not None
        else ((), ())
    )
    adjustments = (*vat_adjustments, *wht_adjustments)
    sources = {row.source_id for row in adjustments}
    if len(sources) != len(adjustments):
        raise ValueError("A source cash posting can only receive one tax adjustment.")
    return vat_rows, wht_rows, adjustments
