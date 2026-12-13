"""Share monetary-comparison conventions across Studio views."""

from .evaluation import ValidCase


def price_basis(case: ValidCase) -> str | None:
    """Return the confirmed engine output basis, not the source input basis."""
    if case.effective_inputs.financial.inflation_rate is not None:
        return "Flat nominal GBP per net MWh"
    return None


def nominal_rate(case: ValidCase) -> float:
    """Return the nominal rate where the engine performs basis conversion."""
    finance = case.effective_inputs.financial
    if finance.discount_rate_basis == "real" and finance.inflation_rate is not None:
        return (1 + finance.discount_rate) * (1 + finance.inflation_rate) - 1
    return finance.discount_rate


def comparable(first: ValidCase, second: ValidCase) -> bool:
    """Do not compute a delta for unconfirmed monetary conventions."""
    date_a = first.effective_inputs.financial
    date_b = second.effective_inputs.financial
    return (
        (basis := price_basis(first)) is not None
        and basis == price_basis(second)
        and date_a.base_year == date_b.base_year
        and date_a.price_base_year == date_b.price_base_year
    )
