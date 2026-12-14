"""Evaluate a loaded case without inventing results for unavailable pairs."""

from dataclasses import dataclass
from typing import ClassVar, Literal

from lconrg import Case, LCOEResult, calculate_lcoe

from .portfolio import CaseKey, Portfolio, copy_case


@dataclass(frozen=True)
class ValidCase:
    """Keep one native engine result for all views of the evaluated case."""

    key: CaseKey
    result: LCOEResult
    _effective_inputs: Case
    status: ClassVar[Literal["valid"]] = "valid"

    @property
    def effective_inputs(self) -> Case:
        """Return the inputs used for the calculation as a detached copy."""
        return copy_case(self._effective_inputs)


@dataclass(frozen=True)
class MissingCase:
    """Represent a pair that was not loaded, without a numeric result."""

    key: CaseKey
    status: ClassVar[Literal["missing"]] = "missing"


@dataclass(frozen=True)
class InvalidCase:
    """Carry the engine's validation message without a numeric result."""

    key: CaseKey
    error: str
    status: ClassVar[Literal["invalid"]] = "invalid"


CaseEvaluation = ValidCase | MissingCase | InvalidCase


def evaluate_case(portfolio: Portfolio, key: CaseKey) -> CaseEvaluation:
    """Calculate once with the existing engine, or preserve the absent state."""
    case = portfolio.case_for(key)
    if case is None:
        return MissingCase(key)
    try:
        result = calculate_lcoe(case.plant, case.scenario, case.financial)
    except ValueError as exc:
        return InvalidCase(key, str(exc))
    return ValidCase(key, result, case)
