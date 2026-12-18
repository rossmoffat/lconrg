# src/lconrg/__init__.py
"""Levelised Cost of Energy calculator."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("lconrg-uk")
except PackageNotFoundError:  # pragma: no cover
    __version__ = "unknown"

from .case import Case, load_case, load_json_without_duplicates, parse_case
from .dated import InflationAuditRow
from .market import MarketProfile, load_market_profile
from .scenario import (
    COST_LABELS,
    LIFECYCLE_COSTS,
    MAX_YEAR,
    MIN_YEAR,
    MONETARY_INPUTS,
    BreakEvenTariffs,
    FinancialAssumptions,
    LCOEResult,
    PlantSpec,
    PricingMetadata,
    Profile,
    Scenario,
    YearMapping,
    calculate_lcoe,
    calendar_year,
)

__all__ = [
    "COST_LABELS",
    "LIFECYCLE_COSTS",
    "MAX_YEAR",
    "MIN_YEAR",
    "MONETARY_INPUTS",
    "Profile",
    "YearMapping",
    "calendar_year",
    "load_json_without_duplicates",
    "parse_case",
    "Case",
    "BreakEvenTariffs",
    "FinancialAssumptions",
    "InflationAuditRow",
    "LCOEResult",
    "MarketProfile",
    "PlantSpec",
    "PricingMetadata",
    "Scenario",
    "calculate_lcoe",
    "load_case",
    "load_market_profile",
]
