"""Share monetary-comparison conventions across Studio views."""

from lconrg import MAX_YEAR, MIN_YEAR, FinancialAssumptions

from .evaluation import ValidCase


def constant_money_year(finance: FinancialAssumptions) -> int | None:
    """Confirm a declared real-money case with no omitted basis conversions."""
    if (
        finance.inflation_rate is None
        and type(finance.price_base_year) is int
        and MIN_YEAR <= finance.price_base_year <= MAX_YEAR
        and finance.price_basis == finance.discount_rate_basis == "real"
        and all(basis == "real" for basis in finance.price_basis_overrides.values())
    ):
        return finance.price_base_year
    return None


def price_basis(case: ValidCase) -> str | None:
    """Return the confirmed model output basis, if declared coherently."""
    finance = case.effective_inputs.financial
    if finance.inflation_rate is not None:
        return "Flat nominal GBP per net MWh"
    if (metadata := case.result.pricing_metadata) is not None:
        if metadata.tariff_basis == "flat nominal":
            return "Flat nominal GBP per net MWh"
        ref = metadata.reporting_price_date or metadata.reporting_price_base_year
        return f"Real {ref} GBP per net MWh"
    if (year := constant_money_year(finance)) is not None:
        return f"Real {year} GBP per net MWh"
    return None


def nominal_rate(case: ValidCase) -> float:
    """Return the nominal rate where the engine performs basis conversion."""
    if (metadata := case.result.pricing_metadata) is not None:
        return metadata.applied_discount_rate
    inputs = case.effective_inputs
    finance = inputs.financial
    if inputs.plant.discount_rate is not None and not finance.use_common_discount_rate:
        rate = inputs.plant.discount_rate
        if (
            inputs.plant.discount_rate_basis == "real"
            and finance.inflation_rate is not None
        ):
            return (1 + rate) * (1 + finance.inflation_rate) - 1
        return rate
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
        and _valuation(date_a) == _valuation(date_b)
        and (
            date_a.dated is not None
            or date_b.dated is not None
            or date_a.reporting_price_base_year is not None
            or date_b.reporting_price_base_year is not None
            or date_a.price_base_year == date_b.price_base_year
        )
    )


def _valuation(finance: FinancialAssumptions) -> str:
    if finance.dated is not None:
        return str(finance.dated["valuation_date"])
    return f"{finance.base_year:04d}-01-01"
