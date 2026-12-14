"""Explicit loaded cases, independent of any user interface."""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, fields, replace
from typing import Any, NewType, TypeVar

import pandas as pd

from lconrg import Case, FinancialAssumptions, PlantSpec, Scenario

TechnologyId = NewType("TechnologyId", str)
ScenarioId = NewType("ScenarioId", str)
_InputSection = TypeVar("_InputSection", PlantSpec, Scenario, FinancialAssumptions)


@dataclass(frozen=True)
class CaseKey:
    """Identify one technology/scenario pair without relying on display labels."""

    technology_id: TechnologyId
    scenario_id: ScenarioId


def _copy_section(section: _InputSection) -> _InputSection:
    # Field metadata guarantees the replacement keeps each field's type.
    changes: dict[str, Any] = {}
    for field in fields(section):
        value = getattr(section, field.name)
        if isinstance(value, Mapping):
            # Materialize read-only views and detach from their source mappings.
            changes[field.name] = deepcopy(dict(value))
        elif isinstance(value, pd.Series):
            copied = value.copy(deep=True)
            copied.index = value.index.copy(deep=True)
            changes[field.name] = copied
    return replace(section, **changes)


def copy_case(case: Case) -> Case:
    """Copy effective inputs without coercing years, units or numeric values."""
    return Case(
        _copy_section(case.plant),
        _copy_section(case.scenario),
        _copy_section(case.financial),
    )


class Portfolio:
    """Hold detached effective inputs for explicitly loaded pairs only."""

    def __init__(self, cases: Mapping[CaseKey, Case]) -> None:
        """Snapshot the input cases in the caller's supplied order."""
        self._cases = {key: copy_case(case) for key, case in cases.items()}

    def keys(self) -> tuple[CaseKey, ...]:
        """Return loaded pair keys, not a technology/scenario cross-product."""
        return tuple(self._cases)

    def case_for(self, key: CaseKey) -> Case | None:
        """Return a detached effective case, or None if the pair is not loaded."""
        case = self._cases.get(key)
        return None if case is None else copy_case(case)
