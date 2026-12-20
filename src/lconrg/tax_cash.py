"""Cash timing for evidenced UK VAT invoices and yearly interest withholding."""

from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Literal

from .cash import CashAccount, CashPosting, _minor_units, _require_id
from .dated import _require_date

_DAY = timedelta(days=1)
_TAX_YEAR_START = date(2025, 4, 6)


def _month_start(day: date, offset: int) -> date:
    month = day.month - 1 + offset
    return date(day.year + month // 12, month % 12 + 1, 1)


def _quarter_end(on: date) -> date:
    return _month_start(on, 3 - (on.month - 1) % 3) - _DAY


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
        object.__setattr__(self, "net_minor", net)
        object.__setattr__(self, "vat_minor", vat)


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
    """Projected bank date for an HMRC return, including evidenced refund timing."""

    period_end: date
    on: date
    evidence: str

    def __post_init__(self) -> None:
        """Validate remittance dates and provenance."""
        _require_date(self.period_end, "Tax return end")
        _require_date(self.on, "Projected HMRC bank date")
        _require_id(self.evidence, "Projected remittance evidence")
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


def _vat_cash(
    account: CashAccount,
    prefix: str,
    start: date,
    end: date,
    schedule: UKVAT,
) -> tuple[tuple[TaxReturnCash, ...], tuple[TaxCashAdjustment, ...]]:
    quarterly: dict[date, list[int]] = defaultdict(list)
    projected = _remittance_index(schedule.remittances)
    adjustments = []
    for item in schedule.invoices:
        if not start <= item.tax_point <= end:
            raise ValueError("VAT tax point must fall within the UK tax case.")
        close = _quarter_end(item.tax_point)
        if _month_start(close, -2) < start or close > end:
            raise ValueError(
                "VAT requires the complete return quarter within the case."
            )
        quarterly[close].append(item.vat_minor)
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
    for close, values in sorted(quarterly.items()):
        output, recoverable = (
            sum(v for v in values if v > 0),
            -sum(v for v in values if v < 0),
        )
        balance = output - recoverable
        # Ordinary online deadline is month end of the following month plus 7 days.
        due = _month_start(close, 2) + timedelta(days=6) if balance > 0 else None
        posting = _return_posting(
            account,
            f"{prefix}:return:{close}",
            balance,
            due,
            projected.pop(close, None),
        )
        rows.append(TaxReturnCash(close, due, balance, posting, output, recoverable))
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
        period_end = next(
            (end for start, end in periods if start <= item.on <= end), None
        )
        if period_end is None or item.on < _TAX_YEAR_START:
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
