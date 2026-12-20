"""Cash adjustments for the dated Irish invoice VAT and yearly interest profile."""

from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta

from .cash import CashAccount, _minor_units, _require_id
from .dated import _require_date
from .tax_cash import (
    TaxCashAdjustment,
    TaxRemittance,
    TaxReturnCash,
    _month_start,
    _remittance_index,
    _return_posting,
)

IE_TAX_START = date(2025, 1, 1)
IE_TAX_END = date(2026, 12, 31)
_ONE_DAY = timedelta(days=1)


def _vat_end(on: date) -> date:
    return _month_start(on, 2 - (on.month - 1) % 2) - _ONE_DAY


@dataclass(frozen=True, slots=True)
class IrishVATInvoice:
    """Evidenced 23% domestic invoice linked to a signed net EUR cash movement."""

    source_id: str
    tax_point: date
    evidenced_on: date
    cash_on: date
    net_minor: int
    vat_minor: int
    evidence: str

    def __post_init__(self) -> None:
        """Require contemporaneous evidence and full payment in the VAT period."""
        _require_id(self.source_id, "VAT net cash source ID")
        _require_id(self.evidence, "VAT tax point, settlement and entitlement evidence")
        for day in (self.tax_point, self.evidenced_on, self.cash_on):
            _require_date(day, "Irish VAT invoice date")
        if not IE_TAX_START <= self.tax_point <= IE_TAX_END:
            raise ValueError("Invoice is outside the dated Irish VAT profile.")
        end = _vat_end(self.tax_point)
        if not (
            self.tax_point <= self.evidenced_on <= end
            and self.tax_point <= self.cash_on <= end
        ):
            raise ValueError(
                "Irish VAT evidence and full cash must be in the tax-point period."
            )
        net = _minor_units(self.net_minor, "VAT net cash")
        vat = _minor_units(self.vat_minor, "Invoice VAT")
        if not net or 23 * net != 100 * vat:
            raise ValueError("Irish invoice VAT must equal 23% in exact cents.")
        object.__setattr__(self, "net_minor", net)
        object.__setattr__(self, "vat_minor", vat)


@dataclass(frozen=True, slots=True)
class IrishVAT:
    """Complete domestic invoice-basis VAT and online return cash coverage."""

    evidence: str
    invoices: tuple[IrishVATInvoice, ...]
    remittances: tuple[TaxRemittance, ...]

    def __post_init__(self) -> None:
        """Freeze the evidenced VAT inputs."""
        _require_id(self.evidence, "Complete Irish VAT coverage evidence")
        object.__setattr__(self, "invoices", tuple(self.invoices))
        object.__setattr__(self, "remittances", tuple(self.remittances))


@dataclass(frozen=True, slots=True)
class IrishInterestWithholding:
    """Yearly interest cash for which deduction under TCA s246 is established."""

    source_id: str
    on: date
    gross_minor: int
    evidence: str

    def __post_init__(self) -> None:
        """Require a dated gross cash amount with exact standard-rate withholding."""
        _require_id(self.source_id, "Gross interest cash source ID")
        _require_id(self.evidence, "Irish yearly interest withholding evidence")
        _require_date(self.on, "Interest payment date")
        gross = _minor_units(self.gross_minor, "Gross interest")
        if not IE_TAX_START <= self.on <= IE_TAX_END or gross <= 0 or gross % 5:
            raise ValueError(
                "Irish withholding requires dated cash and exact 20% deduction."
            )
        object.__setattr__(self, "gross_minor", gross)

    @property
    def withheld_minor(self) -> int:
        """Return the standard-rate withholding in EUR cents."""
        return self.gross_minor // 5


@dataclass(frozen=True, slots=True)
class IrishWithholding:
    """Complete non-exempt yearly interest with s239 cash on actual CT dates."""

    evidence: str
    payments: tuple[IrishInterestWithholding, ...]

    def __post_init__(self) -> None:
        """Freeze the evidenced interest payments."""
        _require_id(
            self.evidence, "Complete Irish interest withholding coverage evidence"
        )
        object.__setattr__(self, "payments", tuple(self.payments))


def _irish_vat_cash(
    account: CashAccount, prefix: str, start: date, end: date, vat: IrishVAT
) -> tuple[tuple[TaxReturnCash, ...], tuple[TaxCashAdjustment, ...]]:
    invoices: dict[date, list[IrishVATInvoice]] = defaultdict(list)
    adjustments = []
    for invoice in vat.invoices:
        if not isinstance(invoice, IrishVATInvoice):
            raise ValueError("Irish VAT requires Irish invoice inputs.")
        if not start <= invoice.tax_point <= end:
            raise ValueError("Irish VAT tax point must fall within the case.")
        invoices[_vat_end(invoice.tax_point)].append(invoice)
        adjustments.append(
            TaxCashAdjustment(
                invoice.source_id,
                invoice.cash_on,
                invoice.net_minor,
                f"ie-vat-invoice:{prefix}:{invoice.source_id!r}",
                invoice.vat_minor,
                False,
            )
        )
    if any(not isinstance(item, TaxRemittance) for item in vat.remittances):
        raise ValueError("Irish VAT requires dated tax remittances.")
    remittances = _remittance_index(vat.remittances)
    rows = []
    while start <= end:
        close = _vat_end(start)
        output = sum(max(0, invoice.vat_minor) for invoice in invoices[close])
        recoverable = sum(max(0, -invoice.vat_minor) for invoice in invoices[close])
        balance = output - recoverable
        deadline = (close + _ONE_DAY).replace(day=23)
        due = deadline if balance > 0 else None
        projected = remittances.pop(close, None)
        if balance < 0 and (projected is None or projected.filed_on is None):
            raise ValueError(
                "Irish VAT credits require evidenced filing and refund dates."
            )
        if projected is not None and projected.filed_on is not None:
            if projected.filed_on > min(projected.on, deadline):
                raise ValueError(
                    "Irish VAT return must be filed by settlement and any deadline."
                )
        posting = _return_posting(
            account, f"ie-vat:{prefix}:{close}", balance, due, projected
        )
        rows.append(TaxReturnCash(close, due, balance, posting, output, recoverable))
        start = close + _ONE_DAY
    if remittances:
        raise ValueError(
            "Irish VAT remittance does not match a covered two-month return."
        )
    return tuple(rows), tuple(adjustments)
