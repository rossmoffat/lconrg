"""Transactional, session-local revisions of a loaded LCOE portfolio."""

from collections import OrderedDict, deque
from collections.abc import Mapping, Set
from copy import deepcopy
from dataclasses import dataclass, fields, replace
from hashlib import sha256
from importlib.metadata import version
from math import isfinite
from numbers import Real
from threading import Lock
from typing import TypeAlias

import pandas as pd

from lconrg import Case

from .evaluation import CaseEvaluation, InvalidCase, ValidCase, evaluate_case
from .portfolio import CaseKey, Portfolio, ScenarioId, TechnologyId


@dataclass(frozen=True)
class GasEdit:
    """Set a scenario's shared multiplier relative to its loaded gas curve."""

    scenario_id: ScenarioId
    multiplier: float


@dataclass(frozen=True)
class LoadEdit:
    """Set a loaded case's load factor as a fraction of available hours."""

    key: CaseKey
    load_factor: float


Edit: TypeAlias = GasEdit | LoadEdit


@dataclass(frozen=True)
class Draft:
    """An uncommitted edit; an error never replaces the last valid revision."""

    token: int
    edit: Edit
    error: str | None = None


@dataclass(frozen=True)
class Revision:
    """One coherent publication of inputs, case results and gas edit provenance."""

    number: int
    cases: Mapping[CaseKey, CaseEvaluation]
    changed_keys: tuple[CaseKey, ...]
    gas_multipliers: Mapping[ScenarioId, float]


@dataclass(frozen=True)
class _State:
    inputs: dict[CaseKey, Case]
    revision: Revision


def _input_value(value: object) -> object:
    if isinstance(value, pd.Series):
        entries = tuple((_input_value(k), _input_value(v)) for k, v in value.items())
        return ("series", str(value.dtype), entries)
    if isinstance(value, Mapping):
        pairs = [(_input_value(k), _input_value(v)) for k, v in value.items()]
        return ("mapping", tuple(sorted(pairs, key=repr)))
    return (type(value).__qualname__, repr(value))


def _fingerprint(case: Case, engine_version: str) -> str:
    sections = tuple(
        tuple(
            (field.name, _input_value(getattr(section, field.name)))
            for field in fields(section)
        )
        for section in (case.plant, case.scenario, case.financial)
    )
    return sha256(repr((engine_version, sections)).encode("utf-8")).hexdigest()


class _ResultCache:
    def __init__(self, capacity: int) -> None:
        if capacity < 1:
            raise ValueError("Cache capacity must be at least one.")
        self._capacity = capacity
        self._version = version("lconrg-uk")
        self._entries: OrderedDict[str, ValidCase] = OrderedDict()
        self._lock = Lock()

    def evaluate(self, key: CaseKey, case: Case) -> CaseEvaluation:
        fingerprint = _fingerprint(case, self._version)
        with self._lock:
            if (cached := self._entries.get(fingerprint)) is not None:
                self._entries.move_to_end(fingerprint)
                return replace(cached, key=key)
        evaluated = evaluate_case(Portfolio({key: case}), key)
        if isinstance(evaluated, ValidCase):
            with self._lock:
                self._entries[fingerprint] = evaluated
                self._entries.move_to_end(fingerprint)
                if len(self._entries) > self._capacity:
                    self._entries.popitem(last=False)
        return evaluated

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)


def _scale_gas(case: Case, multiplier: float) -> Case:
    profile = case.scenario.fuel_price_gbp_per_mwh
    if multiplier == 1:
        return case
    if isinstance(profile, Mapping):
        return replace(
            case,
            scenario=replace(
                case.scenario,
                fuel_price_gbp_per_mwh={
                    year: value * multiplier for year, value in profile.items()
                },
            ),
        )
    return replace(
        case,
        scenario=replace(
            case.scenario,
            fuel_price_gbp_per_mwh=profile * multiplier,
        ),
    )


def _finite_number(value: object) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool) and isfinite(value)


def _load_changes(state: _State, edit: LoadEdit) -> dict[CaseKey, Case]:
    if not _finite_number(edit.load_factor) or not 0 <= edit.load_factor <= 1:
        raise ValueError("Load factor must be between 0 and 1.")
    if (case := state.inputs.get(edit.key)) is None:
        raise ValueError("The selected case is not loaded.")
    existing = case.scenario.load_factor
    if _finite_number(existing) and existing == edit.load_factor:
        return {}
    return {
        edit.key: replace(
            case,
            scenario=replace(
                case.scenario,
                load_factor=edit.load_factor,
            ),
        )
    }


class Workspace:
    """Own one session's pinned, working and draft state, without a renderer."""

    def __init__(
        self,
        portfolio: Portfolio,
        *,
        fuelled_technologies: Set[TechnologyId],
        cache_size: int = 128,
    ) -> None:
        """Snapshot explicitly loaded cases and use a bounded session-local cache."""
        self._cache = _ResultCache(cache_size)
        self._fuelled = frozenset(fuelled_technologies)
        self._lock = Lock()
        self._sequence = 0
        self._draft: Draft | None = None
        self._history: deque[_State] = deque(maxlen=32)
        inputs = {
            key: case
            for key in portfolio.keys()
            if (case := portfolio.case_for(key)) is not None
        }
        cells = {key: self._cache.evaluate(key, case) for key, case in inputs.items()}
        self._state = _State(inputs, Revision(0, cells, (), {}))
        self._pinned = self._state

    @property
    def current(self) -> Revision:
        """Return a detached copy of the latest published working revision."""
        with self._lock:
            state = self._state
        return deepcopy(state.revision)

    @property
    def pinned(self) -> Revision:
        """Return the detached loaded baseline, unaffected by edits and undo."""
        return deepcopy(self._pinned.revision)

    @property
    def draft(self) -> Draft | None:
        """Return the pending or failed edit, separate from the working result."""
        with self._lock:
            return self._draft

    @property
    def cache_entries(self) -> int:
        """Return the number of valid engine results held in this session's cache."""
        return len(self._cache)

    def begin(self, edit: Edit) -> int:
        """Stage an edit and supersede any earlier, unfinished draft."""
        with self._lock:
            self._sequence += 1
            self._draft = Draft(self._sequence, edit)
            return self._sequence

    def _gas_changes(self, state: _State, edit: GasEdit) -> dict[CaseKey, Case]:
        if not _finite_number(edit.multiplier) or edit.multiplier < 0:
            raise ValueError("Gas multiplier must be finite and non-negative.")
        keys = [
            key
            for key in state.inputs
            if key.scenario_id == edit.scenario_id
            and key.technology_id in self._fuelled
        ]
        if not keys:
            raise ValueError("No fuelled cases are loaded in the selected scenario.")
        if edit.multiplier == state.revision.gas_multipliers.get(edit.scenario_id, 1.0):
            return {}
        changes = {}
        for key in keys:
            base = self._pinned.inputs[key]
            current = state.inputs[key]
            source = replace(
                current,
                scenario=replace(
                    current.scenario,
                    fuel_price_gbp_per_mwh=base.scenario.fuel_price_gbp_per_mwh,
                ),
            )
            changes[key] = _scale_gas(source, edit.multiplier)
        return changes

    def _candidate(self, state: _State, edit: Edit) -> _State:
        gas = dict(state.revision.gas_multipliers)
        if isinstance(edit, GasEdit):
            changes = self._gas_changes(state, edit)
            if changes:
                gas[edit.scenario_id] = edit.multiplier
        else:
            changes = _load_changes(state, edit)
        if not changes:
            return state
        cells = dict(state.revision.cases)
        for key, case in changes.items():
            result = self._cache.evaluate(key, case)
            if isinstance(result, InvalidCase):
                raise ValueError(
                    f"{key.technology_id} / {key.scenario_id}: {result.error}"
                )
            cells[key] = result
        return _State(
            state.inputs | changes,
            Revision(state.revision.number + 1, cells, tuple(changes), gas),
        )

    def commit(self, token: int) -> bool:
        """Publish one complete candidate if its draft is still current and valid."""
        with self._lock:
            draft = self._draft
            prior = self._state
        if draft is None or draft.token != token:
            return False
        try:
            candidate = self._candidate(prior, draft.edit)
        except ValueError as exc:
            with self._lock:
                if self._draft is draft:
                    self._draft = replace(draft, error=str(exc))
            return False
        with self._lock:
            if self._draft is not draft:
                return False
            if candidate is not prior:
                self._history.append(prior)
                self._state = candidate
            self._draft = None
            return True

    def apply(self, edit: Edit) -> bool:
        """Stage and commit a single edit in a synchronous call."""
        return self.commit(self.begin(edit))

    def undo(self) -> bool:
        """Cancel any draft and publish the immediately preceding working inputs."""
        with self._lock:
            self._draft = None
            if not self._history:
                return False
            previous = self._history.pop()
            current = self._state
            revision = replace(
                previous.revision,
                number=current.revision.number + 1,
                changed_keys=tuple(
                    key
                    for key in previous.inputs
                    if previous.inputs[key] is not current.inputs[key]
                ),
            )
            self._state = replace(previous, revision=revision)
            return True
