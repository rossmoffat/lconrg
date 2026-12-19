"""Calculate annual operating revenue in the currency of the supplied inputs."""

from math import fsum

import numpy as np
import pandas as pd

from ._ledger import _dated_values, _fraction, _profile
from .fx import _require_currency
from .scenario import Profile, YearMapping


def calculate_annual_revenue(
    generation_mwh: YearMapping | pd.Series,
    *,
    currency: str,
    achieved_power_price_per_mwh: Profile = 0.0,
    contracted_capacity_mw: Profile = 0.0,
    capacity_derating_fraction: Profile = 1.0,
    capacity_price_per_kw_year: Profile = 0.0,
    ancillary_income: Profile = 0.0,
    other_income: Profile = 0.0,
    availability_payments: Profile = 0.0,
    volume_tariff_per_mwh: Profile = 0.0,
    tariff_volume_mwh: Profile | None = None,
) -> pd.DataFrame:
    """Return one row of undiscounted revenue per supplied operating year.

    The year mapping or Series of net generation in MWh defines the years,
    including years with zero dispatch. Pass scalar prices, quantities and
    amounts to repeat them every year, or annual profiles with exactly those
    years. The optional billable volume in MWh defaults to net generation.

    Pass GBP, EUR or USD as `currency`. All money inputs and output columns
    use major units in that currency. Achieved prices and volume tariffs
    are per MWh. Capacity price is per kW per year and applies to contracted
    MW times the de-rating fraction, independently of dispatch. Ancillary,
    other and availability amounts are signed annual payments. Prices may be
    signed, volumes and capacity must be nonnegative, and the de-rating
    fraction must be between zero and one inclusive.

    The result is sorted by year and reports the de-rated capacity, each
    revenue component and the total. Pass amounts and rates on the same price
    basis within each year, including any contractual proration.
    """
    _require_currency(currency)
    generation = _dated_values(generation_mwh, "Net generation in MWh")
    if not generation:
        raise ValueError("Net generation must define at least one operating year.")

    years = pd.Index(sorted(generation), name="year")
    net_mwh = pd.Series(generation, dtype=float).reindex(years)
    capacity_mw = _profile(contracted_capacity_mw, years, "Contracted capacity in MW")
    billable_mwh = (
        net_mwh
        if tariff_volume_mwh is None
        else _profile(tariff_volume_mwh, years, "Billable volume in MWh")
    )
    for values, label in (
        (net_mwh, "Net generation"),
        (capacity_mw, "Contracted capacity"),
        (billable_mwh, "Billable volume"),
    ):
        if (values < 0).any():
            raise ValueError(f"{label} must be nonnegative.")

    derating = _fraction(
        _profile(capacity_derating_fraction, years, "Capacity de-rating"),
        "Capacity de-rating",
    )
    eligible_mw = capacity_mw * derating
    power_price = _profile(achieved_power_price_per_mwh, years, "Achieved power price")
    capacity_price = _profile(capacity_price_per_kw_year, years, "Capacity price")
    volume_tariff = _profile(volume_tariff_per_mwh, years, "Volume tariff")

    with np.errstate(over="ignore", invalid="ignore"):
        amounts = pd.DataFrame(
            {
                "power_revenue": net_mwh * power_price,
                "capacity_revenue": eligible_mw * capacity_price * 1000,
                "ancillary_income": _profile(
                    ancillary_income, years, "Ancillary income"
                ),
                "other_income": _profile(other_income, years, "Other income"),
                "availability_payments": _profile(
                    availability_payments, years, "Availability payments"
                ),
                "volume_revenue": billable_mwh * volume_tariff,
            },
            index=years,
        )
    components = amounts.to_numpy()
    range_error = "The inputs produce revenue outside the supported numeric range."
    if not np.isfinite(components).all():
        raise ValueError(range_error)
    try:
        amounts["total_revenue"] = [fsum(row) for row in components]
    except OverflowError as exc:
        raise ValueError(range_error) from exc

    amounts.insert(0, "derated_capacity_mw", eligible_mw)
    amounts.insert(0, "currency", currency)
    return amounts
