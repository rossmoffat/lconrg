"""Date and total validation shared by dated contract settlements."""

from collections.abc import Iterable
from datetime import date
from math import fsum

from .dated import _finite, _require_date


def _payment_date(payment: date, accrual: date) -> None:
    _require_date(payment, "Payment date")
    if payment < accrual:
        raise ValueError("Payment date cannot precede the local accrual date.")


def _total(values: Iterable[float]) -> float:
    try:
        return _finite(fsum(values), "Settlement total")
    except OverflowError as exc:
        raise ValueError("Settlement total exceeds numeric range.") from exc
