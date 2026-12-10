# src/lconrg/__init__.py
"""Levelised Cost of Energy calculator."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("lconrg-uk")
except PackageNotFoundError:  # pragma: no cover
    __version__ = "unknown"

from .scenario import (
    FinancialAssumptions,
    LCOEResult,
    PlantSpec,
    Scenario,
    calculate_lcoe,
)

__all__ = [
    "FinancialAssumptions",
    "LCOEResult",
    "PlantSpec",
    "Scenario",
    "calculate_lcoe",
]
