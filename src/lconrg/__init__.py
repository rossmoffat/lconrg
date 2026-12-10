# src/lconrg/__init__.py
"""Levelised Cost of Energy calculator."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("lconrg-uk")
except PackageNotFoundError:  # pragma: no cover
    __version__ = "unknown"

from .case import Case, load_case
from .market import MarketProfile, load_market_profile
from .scenario import (
    FinancialAssumptions,
    LCOEResult,
    PlantSpec,
    Scenario,
    calculate_lcoe,
)

__all__ = [
    "Case",
    "FinancialAssumptions",
    "LCOEResult",
    "MarketProfile",
    "PlantSpec",
    "Scenario",
    "calculate_lcoe",
    "load_case",
    "load_market_profile",
]
