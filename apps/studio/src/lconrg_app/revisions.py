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
from typing import Literal, Self, TypeAlias

import pandas as pd

from lconrg import Case, Profile, calendar_year

from .evaluation import CaseEvaluation, InvalidCase, ValidCase, evaluate_case
from .portfolio import CaseKey, Portfolio, ScenarioId, TechnologyId
from .studio_finance import constant_money_year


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


PriceDriver: TypeAlias = Literal["gas", "carbon"]


@dataclass(frozen=True)
class PriceShift:
    """Replace every year using a share of the locked pricing baseline."""

    scenario_id: ScenarioId
    driver: PriceDriver
    multiplier: float


@dataclass(frozen=True)
class PriceYearEdit:
    """Set one exact year for the eligible fuelled cases in this scenario."""

    scenario_id: ScenarioId
    driver: PriceDriver
    year: int
    value: float


@dataclass(frozen=True)
class LoadYearEdit:
    """Change one year's share of available hours for a single case."""

    key: CaseKey
    year: int
    load_factor: float


@dataclass(frozen=True)
class LoadShift:
    """Scale every annual load factor in the locked pricing baseline."""

    key: CaseKey
    multiplier: float


@dataclass(frozen=True)
class PriceProfileEdit:
    """Set exact prices in multiple years for one scenario atomically."""

    scenario_id: ScenarioId
    driver: PriceDriver
    values: tuple[tuple[int, float], ...]


@dataclass(frozen=True)
class LoadProfileEdit:
    """Set exact load factors in multiple years of one case atomically."""

    key: CaseKey
    values: tuple[tuple[int, float], ...]


@dataclass(frozen=True)
class PriceRangeShift:
    """Scale the locked prices within an inclusive year range."""

    scenario_id: ScenarioId
    driver: PriceDriver
    first_year: int
    last_year: int
    multiplier: float


@dataclass(frozen=True)
class LoadRangeShift:
    """Scale the locked load factors within an inclusive year range."""

    key: CaseKey
    first_year: int
    last_year: int
    multiplier: float


Edit: TypeAlias = (
    GasEdit
    | LoadEdit
    | PriceShift
    | PriceYearEdit
    | LoadYearEdit
    | LoadShift
    | PriceProfileEdit
    | LoadProfileEdit
    | PriceRangeShift
    | LoadRangeShift
)
_PRICE_FIELDS = {
    "gas": "fuel_price_gbp_per_mwh",
    "carbon": "carbon_price_gbp_per_tonne",
}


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


def annual_values(case: Case, profile: Profile) -> dict[int, float]:
    """Expand a validated scalar or dated input over operating years."""
    if isinstance(profile, (Mapping, pd.Series)):
        return {calendar_year(year): float(value) for year, value in profile.items()}
    start = case.plant.start_year
    return dict.fromkeys(
        range(start, start + case.plant.lifetime_years), float(profile)
    )


def driver_values(
    case: Case,
    driver: Literal["gas", "carbon", "load"],
) -> dict[int, float]:
    """Read one driver in its existing input units, before engine inflation."""
    field = "load_factor" if driver == "load" else _PRICE_FIELDS[driver]
    return annual_values(case, getattr(case.scenario, field))


def _with_profile(case: Case, field: str, profile: Profile) -> Case:
    return replace(case, scenario=replace(case.scenario, **{field: profile}))


def _finite_number(value: float) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool) and isfinite(value)


def _load_changes(state: _State, edit: LoadEdit | LoadYearEdit) -> dict[CaseKey, Case]:
    if not _finite_number(edit.load_factor) or not 0 <= edit.load_factor <= 1:
        raise ValueError("Load factor must be between 0 and 1.")
    if (case := state.inputs.get(edit.key)) is None:
        raise ValueError("The selected case is not loaded.")
    annual = driver_values(case, "load")
    if isinstance(edit, LoadYearEdit):
        if edit.year not in annual:
            raise ValueError("That year is outside the selected operating life.")
        if annual[edit.year] == edit.load_factor:
            return {}
        return {
            edit.key: _with_profile(
                case, "load_factor", annual | {edit.year: edit.load_factor}
            )
        }
    if all(value == edit.load_factor for value in annual.values()):
        return {}
    return {edit.key: _with_profile(case, "load_factor", edit.load_factor)}


def _shift_load(state: _State, pricing: _State, edit: LoadShift) -> dict[CaseKey, Case]:
    if not _finite_number(edit.multiplier) or edit.multiplier < 0:
        raise ValueError("Load shift must be finite and at least −100%.")
    if (case := state.inputs.get(edit.key)) is None:
        raise ValueError("The selected case is not loaded.")
    annual = {
        year: factor * edit.multiplier
        for year, factor in driver_values(pricing.inputs[edit.key], "load").items()
    }
    if invalid := next((year for year, factor in annual.items() if factor > 1), None):
        raise ValueError(f"Load factor exceeds 100% in {invalid}.")
    return (
        {}
        if annual == driver_values(case, "load")
        else {edit.key: _with_profile(case, "load_factor", annual)}
    )


def input_terms(case: Case, field: str) -> tuple[str, int | str | None]:
    """Return confirmed input terms for a shared exact nominal/real price."""
    finance = case.financial
    if finance.dated is not None:
        mode = finance.price_basis_overrides.get(field, finance.price_basis)
        if mode == "nominal":
            return mode, None
        base = finance.price_base_date_overrides.get(field)
        year = finance.price_base_year_overrides.get(field, finance.price_base_year)
        if base is not None or year is not None:
            return mode, base or f"{year}-12"
        return "unconfirmed", None
    if finance.reporting_price_base_year is not None:
        mode = finance.price_basis_overrides.get(field, finance.price_basis)
        if mode == "nominal":
            return "nominal", None
        year = finance.price_base_year_overrides.get(field, finance.price_base_year)
        return (
            ("real", year)
            if mode == "real" and year is not None
            else ("unconfirmed", None)
        )
    if finance.inflation_rate is None:
        year = constant_money_year(finance)
        return ("real", year) if year is not None else ("unconfirmed", None)
    mode = finance.price_basis_overrides.get(field, finance.price_basis)
    return mode, finance.price_base_year if mode == "real" else None


def _edits_by_year(values: tuple[tuple[int, float], ...]) -> dict[int, float]:
    edits = dict(values)
    if not edits or len(edits) != len(values):
        raise ValueError("Enter at least one edit per distinct operating year.")
    if not all(type(year) is int for year in edits):
        raise ValueError("Enter whole operating years.")
    if not all(_finite_number(value) for value in edits.values()):
        raise ValueError("Enter a finite value for each selected year.")
    return edits


def _replace_price_years(
    cases: Mapping[CaseKey, Case],
    edit: PriceProfileEdit,
) -> dict[CaseKey, Case]:
    edits = _edits_by_year(edit.values)
    field = _PRICE_FIELDS[edit.driver]
    profiles = {key: driver_values(case, edit.driver) for key, case in cases.items()}
    for year in edits:
        eligible = [key for key, profile in profiles.items() if year in profile]
        if not eligible:
            raise ValueError(f"{year} is outside the eligible operating lives.")
        terms = {input_terms(cases[key], field) for key in eligible}
        if len(eligible) > 1 and (len(terms) != 1 or ("unconfirmed", None) in terms):
            raise ValueError(
                "Exact annual prices require matching confirmed input terms."
            )
    changes = {}
    for key, current in profiles.items():
        profile = current | {
            year: value for year, value in edits.items() if year in current
        }
        if profile != current:
            changes[key] = _with_profile(cases[key], field, profile)
    return changes


def _apply_load_profile(
    state: _State,
    key: CaseKey,
    profile: Mapping[int, float],
) -> dict[CaseKey, Case]:
    if (case := state.inputs.get(key)) is None:
        raise ValueError("The selected case is not loaded.")
    annual = driver_values(case, "load")
    for year, factor in profile.items():
        if year not in annual:
            raise ValueError(f"{year} is outside the selected operating life.")
        if not _finite_number(factor) or not 0 <= factor <= 1:
            raise ValueError(f"Load factor must be between 0% and 100% in {year}.")
    changed = annual | dict(profile)
    return (
        {key: _with_profile(case, "load_factor", changed)} if changed != annual else {}
    )


def _validate_range(first: int, last: int, multiplier: float) -> None:
    if type(first) is not int or type(last) is not int or first > last:
        raise ValueError("Choose an ordered range of operating years.")
    if not _finite_number(multiplier) or multiplier < 0:
        raise ValueError("A shift must be finite and at least −100%.")


def _scaled_price_range(
    cases: Mapping[CaseKey, Case],
    pricing: _State,
    edit: PriceRangeShift,
) -> dict[CaseKey, Case]:
    _validate_range(edit.first_year, edit.last_year, edit.multiplier)
    changes = {}
    covered: set[int] = set()
    for key, case in cases.items():
        source = driver_values(pricing.inputs[key], edit.driver)
        current = driver_values(case, edit.driver)
        selected = {
            year: value * edit.multiplier
            for year, value in source.items()
            if edit.first_year <= year <= edit.last_year
        }
        covered.update(selected)
        if (profile := current | selected) != current:
            changes[key] = _with_profile(case, _PRICE_FIELDS[edit.driver], profile)
    if len(covered) != edit.last_year - edit.first_year + 1:
        raise ValueError(
            "Year range includes years outside the eligible operating lives."
        )
    return changes


def _scaled_load_range(
    state: _State,
    pricing: _State,
    edit: LoadRangeShift,
) -> dict[CaseKey, Case]:
    _validate_range(edit.first_year, edit.last_year, edit.multiplier)
    if (base := pricing.inputs.get(edit.key)) is None:
        raise ValueError("The selected case is not loaded.")
    annual = driver_values(base, "load")
    selected = {
        year: factor * edit.multiplier
        for year, factor in annual.items()
        if edit.first_year <= year <= edit.last_year
    }
    if len(selected) != edit.last_year - edit.first_year + 1:
        raise ValueError(
            "Year range includes years outside the selected operating life."
        )
    return _apply_load_profile(state, edit.key, selected)


def _shift_prices(
    cases: Mapping[CaseKey, Case],
    pricing: _State,
    edit: PriceShift,
) -> dict[CaseKey, Case]:
    if not _finite_number(edit.multiplier) or edit.multiplier < 0:
        raise ValueError("Price multiplier must be finite and non-negative.")
    result = {}
    for key, case in cases.items():
        base = pricing.inputs[key]
        baseline = driver_values(base, edit.driver)
        if edit.multiplier == 1:
            field = _PRICE_FIELDS[edit.driver]
            profile = getattr(base.scenario, field)
        else:
            profile = {
                year: value * edit.multiplier for year, value in baseline.items()
            }
        expected = {year: value * edit.multiplier for year, value in baseline.items()}
        if expected != driver_values(case, edit.driver):
            result[key] = _with_profile(case, _PRICE_FIELDS[edit.driver], profile)
    return result


class Workspace:
    """Own one session's pinned, working and draft state, without a renderer."""

    def __init__(
        self,
        portfolio: Portfolio,
        *,
        fuelled_technologies: Set[TechnologyId],
        cache_size: int = 128,
        restored_pricing: Portfolio | None = None,
        restored_working: Portfolio | None = None,
    ) -> None:
        """Snapshot explicitly loaded cases and use a bounded session-local cache."""
        self._cache = _ResultCache(cache_size)
        self._fuelled = frozenset(fuelled_technologies)
        self._lock = Lock()
        self._sequence = 0
        self._draft: Draft | None = None
        self._history: deque[tuple[_State, _State]] = deque(maxlen=32)
        self._state = self._loaded_state(portfolio, 0)
        self._pinned = self._state
        self._pricing = self._state
        if (restored_pricing is None) != (restored_working is None):
            raise ValueError("Recovery requires both pricing and working portfolios.")
        if restored_pricing is not None and restored_working is not None:
            if (
                portfolio.keys() != restored_pricing.keys()
                or portfolio.keys() != restored_working.keys()
            ):
                raise ValueError(
                    "Recovery must preserve the complete loaded portfolio order."
                )
            self._pricing = self._loaded_state(restored_pricing, 1)
            self._state = self._loaded_state(restored_working, 2)

    def _loaded_state(self, portfolio: Portfolio, number: int) -> _State:
        inputs = {
            key: case
            for key in portfolio.keys()
            if (case := portfolio.case_for(key)) is not None
        }
        cells = {key: self._cache.evaluate(key, case) for key, case in inputs.items()}
        return _State(inputs, Revision(number, cells, (), {}))

    def recovery_portfolios(self) -> tuple[Portfolio, Portfolio, Portfolio]:
        """Detach opening, pricing and working inputs for a user-held draft."""
        with self._lock:
            opening, pricing, working = (
                Portfolio(stage.inputs)
                for stage in (
                    self._pinned,
                    self._pricing,
                    self._state,
                )
            )
        return opening, pricing, working

    @property
    def fuelled_technologies(self) -> frozenset[TechnologyId]:
        """Return the immutable set eligible for shared price edits."""
        return self._fuelled

    @property
    def revision_number(self) -> int:
        """Return the current revision number without cloning the ledger."""
        with self._lock:
            return self._state.revision.number

    @property
    def pricing_revision_number(self) -> int:
        """Read the pricing revision identity without copying any case ledgers."""
        with self._lock:
            return self._pricing.revision.number

    def fork_for_refresh(self) -> Self:
        """Take a private, fast copy with exact working, pricing and Undo state.

        Stored states are replacement-only. Public accessors always detach them;
        the fork shares those immutable-by-contract states, never mutable session
        locks, caches, history deques, or uncommitted input drafts.
        """
        with self._lock:
            fork = object.__new__(type(self))
            fork._cache = _ResultCache(128)
            fork._fuelled = self._fuelled
            fork._lock = Lock()
            fork._sequence = 0
            fork._draft = None
            fork._history = self._history.copy()
            fork._state = self._state
            fork._pinned = self._pinned
            fork._pricing = self._pricing
        return fork

    def refresh_weight(self) -> int:
        """Conservatively account for retained inputs and ledger cells."""
        with self._lock:
            states = (
                self._state,
                self._pricing,
                self._pinned,
                *(state for pair in self._history for state in pair),
            )
        unique_states = {id(state): state for state in states}
        unique_inputs = {
            id(case): case
            for state in unique_states.values()
            for case in state.inputs.values()
        }
        cells = {
            id(cell.result): cell.result
            for state in unique_states.values()
            for cell in state.revision.cases.values()
            if isinstance(cell, ValidCase)
        }
        # Charge a conservative table budget, including Python entries.
        ledger = sum(result.annual_cashflows.size * 128 for result in cells.values())
        return (
            8192
            + sum(len(state.inputs) * 1024 for state in unique_states.values())
            + len(unique_inputs) * 32768
            + ledger
        )

    def append(
        self,
        new_cases: Portfolio,
        *,
        fuelled_technologies: Set[TechnologyId],
    ) -> None:
        """Extend the opening, pricing, working and Undo states without replaying edits.

        New pairs start at their uploaded values. Historical edits retain the scope
        they had when applied, and Undo affects those edits, not subsequently
        appended cases. Existing technology fuel scope cannot change on append.
        """
        additions = {
            key: case
            for key in new_cases.keys()
            if (case := new_cases.case_for(key)) is not None
        }
        if not additions:
            raise ValueError("Select at least one new case to append.")
        with self._lock:
            if self._draft is not None and self._draft.error is None:
                raise ValueError("Finish the pending edit before appending cases.")
            if additions.keys() & self._state.inputs.keys():
                raise ValueError("A case pair already exists. Nothing was appended.")
            existing_techs = {key.technology_id for key in self._state.inputs}
            if fuelled_technologies & existing_techs != self._fuelled:
                raise ValueError(
                    "Append cannot change the fuel scope of loaded technologies."
                )
            evaluated = self._evaluate_additions(additions)
            extended: dict[int, _State] = {}

            def add(state: _State) -> _State:
                if id(state) not in extended:
                    extended[id(state)] = _State(
                        state.inputs | additions,
                        replace(
                            state.revision, cases=dict(state.revision.cases) | evaluated
                        ),
                    )
                return extended[id(state)]

            history = deque(
                ((add(work), add(price)) for work, price in self._history),
                maxlen=self._history.maxlen,
            )
            self._pinned, self._pricing, self._state = (
                add(self._pinned),
                add(self._pricing),
                add(self._state),
            )
            self._history = history
            self._fuelled = frozenset(fuelled_technologies) & {
                key.technology_id for key in self._state.inputs
            }

    def _evaluate_additions(
        self, additions: dict[CaseKey, Case]
    ) -> dict[CaseKey, CaseEvaluation]:
        result: dict[CaseKey, CaseEvaluation] = {}
        for key, case in additions.items():
            evaluated = self._cache.evaluate(key, case)
            if isinstance(evaluated, InvalidCase):
                raise ValueError(
                    f"{key.technology_id} / {key.scenario_id}: {evaluated.error}"
                )
            result[key] = evaluated
        return result

    @property
    def pricing_baseline(self) -> Revision:
        """Return the locked pricing anchor; independent of the peer comparator."""
        with self._lock:
            return deepcopy(self._pricing.revision)

    @property
    def can_undo(self) -> bool:
        """Return whether an edit or uncommitted draft can be undone."""
        with self._lock:
            return bool(self._history) or self._draft is not None

    def rebase(self) -> None:
        """Make the working curves the new portfolio-wide pricing baseline."""
        with self._lock:
            before = self._state
            self._history.append((before, self._pricing))
            self._draft = None
            revision = Revision(
                before.revision.number + 1, before.revision.cases, (), {}
            )
            self._state = replace(before, revision=revision)
            self._pricing = self._state

    def reset(self) -> None:
        """Restore the opening case and pricing baseline as an undoable action."""
        with self._lock:
            before = self._state
            self._history.append((before, self._pricing))
            self._draft = None
            self._state = self._restored(self._pinned, before)
            self._pricing = self._pinned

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

    def _price_cases(
        self, state: _State, scenario_id: ScenarioId
    ) -> dict[CaseKey, Case]:
        cases = {
            key: case
            for key, case in state.inputs.items()
            if key.scenario_id == scenario_id and key.technology_id in self._fuelled
        }
        if not cases:
            raise ValueError("No fuelled cases are loaded in the selected scenario.")
        return cases

    def _price_changes(
        self,
        state: _State,
        pricing: _State,
        edit: GasEdit | PriceShift | PriceYearEdit | PriceProfileEdit | PriceRangeShift,
        gas: dict[ScenarioId, float],
    ) -> dict[CaseKey, Case]:
        if isinstance(edit, GasEdit):
            edit = PriceShift(edit.scenario_id, "gas", edit.multiplier)
        cases = self._price_cases(state, edit.scenario_id)
        if isinstance(edit, PriceShift):
            changes = _shift_prices(cases, pricing, edit)
            if edit.driver == "gas" and changes:
                gas[edit.scenario_id] = edit.multiplier
            return changes
        if isinstance(edit, PriceYearEdit):
            edit = PriceProfileEdit(
                edit.scenario_id, edit.driver, ((edit.year, edit.value),)
            )
        if isinstance(edit, PriceProfileEdit):
            changes = _replace_price_years(cases, edit)
        else:
            changes = _scaled_price_range(cases, pricing, edit)
        if edit.driver == "gas" and changes:
            gas.pop(edit.scenario_id, None)
        return changes

    def _candidate(self, state: _State, pricing: _State, edit: Edit) -> _State:
        gas = dict(state.revision.gas_multipliers)
        if isinstance(edit, (LoadEdit, LoadYearEdit)):
            changes = _load_changes(state, edit)
        elif isinstance(edit, LoadShift):
            changes = _shift_load(state, pricing, edit)
        elif isinstance(edit, LoadProfileEdit):
            changes = _apply_load_profile(state, edit.key, _edits_by_year(edit.values))
        elif isinstance(edit, LoadRangeShift):
            changes = _scaled_load_range(state, pricing, edit)
        else:
            changes = self._price_changes(state, pricing, edit, gas)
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
            prior, pricing = self._state, self._pricing
        if draft is None or draft.token != token:
            return False
        try:
            candidate = self._candidate(prior, pricing, draft.edit)
        except ValueError as exc:
            with self._lock:
                if self._draft is draft:
                    self._draft = replace(draft, error=str(exc))
            return False
        with self._lock:
            if self._draft is not draft:
                return False
            if candidate is not prior:
                self._history.append((prior, pricing))
                self._state = candidate
            self._draft = None
            return True

    def apply(self, edit: Edit) -> bool:
        """Stage and commit a single edit in a synchronous call."""
        return self.commit(self.begin(edit))

    @staticmethod
    def _restored(previous: _State, current: _State) -> _State:
        revision = replace(
            previous.revision,
            number=current.revision.number + 1,
            changed_keys=tuple(
                key
                for key in previous.inputs
                if previous.inputs[key] is not current.inputs[key]
            ),
        )
        return replace(previous, revision=revision)

    def undo(self) -> bool:
        """Cancel a rejected draft first, or undo the last committed action."""
        with self._lock:
            if self._draft is not None:
                self._draft = None
                return False
            if not self._history:
                return False
            previous, self._pricing = self._history.pop()
            self._state = self._restored(previous, self._state)
            return True
