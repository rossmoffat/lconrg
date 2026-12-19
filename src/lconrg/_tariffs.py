"""Solve break-even tariffs from discounted ledger weights."""

import numpy as np
import pandas as pd

from ._pricing import _price_factors
from .scenario import BreakEvenTariffs, FinancialAssumptions


def _break_even_tariffs(
    ledger: pd.DataFrame, finance: FinancialAssumptions, flat_price: float
) -> BreakEvenTariffs | None:
    if finance.reporting_price_base_year is None:
        # Preserve the annual legacy result and its exact output schema.
        return None
    if "index_multiplier" in ledger:
        assert finance.dated is not None  # noqa: S101
        reporting_date = str(finance.dated["reporting_price_date"])
        multipliers = ledger.index_multiplier.to_numpy(dtype=float)
    elif finance.inflation_rate is not None:
        reporting_date = str(finance.reporting_price_base_year)
        multipliers = _price_factors(
            ledger, finance.inflation_rate, finance.reporting_price_base_year
        )
    else:
        return None
    flat_weight = float(ledger.discounted_generation_mwh.sum())
    indexed_weight = float((ledger.discounted_generation_mwh * multipliers).sum())
    if not np.isfinite(indexed_weight) or indexed_weight <= 0:
        raise ValueError("Discounted indexed generation must be positive and finite.")
    cost = float(ledger.discounted_cost_gbp.sum())
    price = cost / indexed_weight
    if not np.isfinite(price):
        raise ValueError("The indexed tariff is outside the supported numeric range.")
    return BreakEvenTariffs(
        flat_price, price, reporting_date, cost, flat_weight, indexed_weight
    )
