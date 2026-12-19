"""Resolve and normalize the annual costs shared by LCOE and project DCF."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from numbers import Integral, Real

import numpy as np
import pandas as pd

from ._ledger import _cost_columns, _dated_values, _resolve_annual_ledger
from ._pricing import ResolvedPricing
from .case import _PLANT_YEAR_FIELDS, _SCENARIO_YEAR_FIELDS, Case
from .dcf import _DCF_COSTS, DCFProject
from .fx import _require_currency
from .scenario import _LEDGER_MONETARY_INPUTS, YearMapping


@dataclass(frozen=True, kw_only=True)
class SharedAnnualCosts:
    """Use one undiscounted annual plant cost schedule for LCOE and DCF.

    Attach this to a ``PortfolioEntry`` with a plant case and DCF project.
    Keep revenue separate and leave the DCF's independent capex, O&M and
    lifecycle schedules empty. The portfolio resolves costs once, then
    values them under each measure's own assumptions.

    Use integer years and an explicit LCOE reporting price basis compatible
    with the DCF. Set ``financial.reporting_price_base_year`` and omit dated
    LCOE settings.

    Parameters
    ----------
    development_cost_gbp : mapping, optional
        Nonnegative development cash outlays by integer payment year, in GBP.
        Defaults to an empty schedule. Values use the financial section's
        default price basis and reference year.
    dcf_real_price_base_year : int or None, optional
        Purchasing-power year of the real DCF, for example 2026 for costs
        and revenues in real 2026 GBP. Required for a real project; omit for
        a nominal project. It is independent of the discount valuation year.
    dcf_currency_per_gbp : mapping, optional
        DCF currency units per GBP, by integer year. Required for each year
        with non-zero costs when DCF currency is not GBP. Rates must be
        positive and consistent with the project cash-flow basis and reference
        year. Omit for a GBP project. LCOE still uses GBP.
    fx_source : str or None, optional
        Nonblank source label for the supplied conversion factors when the
        DCF is not GBP. Omit for a GBP project.

    See Also
    --------
    calculate_portfolio : Run a shared-cost case, with a working example.
    """

    development_cost_gbp: YearMapping = field(default_factory=dict)
    dcf_real_price_base_year: int | None = None
    dcf_currency_per_gbp: YearMapping = field(default_factory=dict)
    fx_source: str | None = None


def _validate_annual_keys(profile: object, label: str) -> None:
    if isinstance(profile, (Mapping, pd.Series)) and any(
        not _integer_year(year) for year, _ in profile.items()
    ):
        raise ValueError(f"{label} requires integer cash-flow years with shared costs.")


def _integer_year(value: object) -> bool:
    return isinstance(value, Integral) and not isinstance(value, bool)


def _validate_shared_inputs(
    case: Case, project: DCFProject, inputs: SharedAnnualCosts, pricing: ResolvedPricing
) -> None:
    project._validate_basis()
    _require_currency(project.currency)
    if project.cash_flow_basis is None:
        raise ValueError("Shared annual costs require a declared DCF cash-flow basis.")
    if pricing.timeline is not None:
        raise ValueError("Annual DCF cannot preserve dated LCOE payment timing.")
    if pricing.financial.reporting_price_base_year is None:
        raise ValueError(
            "Shared annual costs require financial.reporting_price_base_year."
        )
    for name in _DCF_COSTS.keys() - {"development"}:
        if _dated_values(getattr(project, name), name):
            raise ValueError(f"dcf.{name} conflicts with shared annual costs.")

    _validate_case_schedules(case)
    _validate_annual_keys(project.revenue, "dcf.revenue")
    _validate_annual_keys(inputs.development_cost_gbp, "development_cost_gbp")
    _validate_annual_keys(inputs.dcf_currency_per_gbp, "dcf_currency_per_gbp")
    for label, year in (
        ("plant.start_year", case.plant.start_year),
        ("financial.base_year", case.financial.base_year),
        ("dcf.base_year", project.base_year),
    ):
        if not _integer_year(year):
            raise ValueError(f"{label} requires an integer year with shared costs.")
    _validate_price_year(project, inputs)


def _validate_case_schedules(case: Case) -> None:
    plant = case.plant
    hourly = plant.variable_opex_gbp_per_hour
    default_hourly = (
        isinstance(hourly, Real) and not isinstance(hourly, bool) and hourly == 0
    )
    if plant.variable_opex_gbp_per_mwh is not None and not default_hourly:
        raise ValueError("Choose one variable O&M unit with shared annual costs.")
    for overrides in (
        plant.price_basis_overrides,
        plant.price_base_year_overrides,
        case.financial.price_basis_overrides,
        case.financial.price_base_year_overrides,
    ):
        if not isinstance(overrides, Mapping):
            raise ValueError("Variable O&M price overrides must be mappings.")
        if {
            "variable_opex_gbp_per_hour",
            "variable_opex_gbp_per_mwh",
        } <= overrides.keys():
            raise ValueError(
                "Choose one set of variable O&M price overrides with shared costs."
            )
    for owner, names in (
        (plant, _PLANT_YEAR_FIELDS),
        (case.scenario, _SCENARIO_YEAR_FIELDS),
    ):
        for name in names:
            _validate_annual_keys(getattr(owner, name), name)


def _validate_price_year(project: DCFProject, inputs: SharedAnnualCosts) -> None:
    real_base = inputs.dcf_real_price_base_year
    if project.cash_flow_basis == "real":
        if (
            not isinstance(real_base, Integral)
            or isinstance(real_base, bool)
            or not 1 <= real_base <= 9999
        ):
            raise ValueError("A real shared DCF requires dcf_real_price_base_year.")
    elif real_base is not None:
        raise ValueError(
            "A nominal shared DCF cannot declare dcf_real_price_base_year."
        )


def _resolve_shared_costs(
    case: Case,
    project: DCFProject,
    inputs: SharedAnnualCosts,
    pricing: ResolvedPricing,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    _validate_shared_inputs(case, project, inputs, pricing)
    development = _dated_values(inputs.development_cost_gbp, "development_cost_gbp")
    annual = _resolve_annual_ledger(
        case.plant, case.scenario, pricing, development=development
    )
    if not np.isfinite(annual.to_numpy()).all():
        raise ValueError("Shared annual costs and generation must be finite.")
    columns = _cost_columns(annual)
    active = annual[columns].ne(0)
    prices = pricing.active(annual)
    for column in active.columns[active.any()]:
        name = _LEDGER_MONETARY_INPUTS[column]
        price = prices[name]
        if (
            price.basis != project.cash_flow_basis
            or price.base_year != inputs.dcf_real_price_base_year
        ):
            raise ValueError(
                f"{name} does not match the shared DCF basis and price base year. "
                "Supply inputs on the declared basis before using shared costs."
            )

    normalized = _normalize_currency(annual, active, project, inputs)
    dcf_ledger = normalized[[*columns, "generation_mwh"]].rename(
        columns=lambda name: name.removesuffix("_gbp")
    )
    return annual, dcf_ledger


def _normalize_currency(
    annual: pd.DataFrame,
    active: pd.DataFrame,
    project: DCFProject,
    inputs: SharedAnnualCosts,
) -> pd.DataFrame:
    rates = _dated_values(inputs.dcf_currency_per_gbp, "dcf_currency_per_gbp")
    if project.currency == "GBP":
        if rates or inputs.fx_source is not None:
            raise ValueError("A GBP DCF must omit shared FX rates and source.")
        return annual

    if not isinstance(inputs.fx_source, str) or not inputs.fx_source.strip():
        raise ValueError("Cross-currency shared costs require an FX source.")
    if any(rate <= 0 for rate in rates.values()):
        raise ValueError("Shared FX rates must be positive.")
    required = set(annual.index[active.any(axis=1)])
    if missing := required - rates.keys():
        raise ValueError(
            f"Missing shared FX rates for cash-flow years {sorted(missing)}."
        )
    if extra := rates.keys() - set(annual.index):
        raise ValueError(
            f"Shared FX rates are outside the cost ledger: {sorted(extra)}."
        )
    factors = pd.Series(rates, dtype=float).reindex(annual.index, fill_value=1.0)
    normalized = annual.copy()
    columns = list(active.columns)
    normalized[columns] = annual[columns].multiply(factors, axis=0)
    if not np.isfinite(normalized[columns].to_numpy()).all() or (
        active & normalized[columns].eq(0)
    ).any(axis=None):
        raise ValueError(
            "Shared FX produces costs outside the supported numeric range."
        )
    return normalized
