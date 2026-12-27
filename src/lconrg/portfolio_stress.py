"""Replay joint project cash draws against ring-fenced financing and FX forwards."""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date
from decimal import Decimal
from fractions import Fraction
from types import MappingProxyType
from typing import Literal

from .asset_risk import _check_path_calendar
from .cash import _require_id
from .debt import _positive_minor, _round_minor
from .financing_stress import (
    FinancingCashPeriod,
    FinancingStressResult,
    FrozenFinancing,
    replay_financing,
)
from .fx import FxQuote, FxRates, _require_currency
from .market_paths import MarketPath, MarketPathSet, _fx_pair
from .simulation import SimulationCash


@dataclass(frozen=True, slots=True)
class PortfolioFxForward:
    """Sell operating currency for debt currency at the stated close and strike."""

    strike: FxQuote
    sold_minor: int

    def __post_init__(self) -> None:
        """Validate the contractual strike and operating currency notional."""
        if not isinstance(self.strike, FxQuote):
            raise ValueError("An FX forward requires a dated strike quote.")
        _positive_minor(self.sold_minor, "Forward operating currency notional")


@dataclass(frozen=True, slots=True)
class PortfolioProject:
    """One legal borrower with its own frozen external facility and forwards."""

    financing: FrozenFinancing
    forwards: tuple[PortfolioFxForward, ...] = ()

    def __post_init__(self) -> None:
        """Snapshot forward contracts and verify their currency and settlement dates."""
        if not isinstance(self.financing, FrozenFinancing):
            raise ValueError("A portfolio project requires frozen financing.")
        terms = self.financing
        dates = {period.end for period in terms.periods}
        forwards = tuple(self.forwards)
        for forward in forwards:
            if not isinstance(forward, PortfolioFxForward):
                raise ValueError("Portfolio forwards require PortfolioFxForward.")
            quote = forward.strike
            if (
                quote.on not in dates
                or quote.source != terms.operating_currency
                or quote.target != terms.account.currency
            ):
                raise ValueError(
                    "Use forwards from operating to debt currency at a close."
                )
        object.__setattr__(self, "forwards", forwards)


@dataclass(frozen=True, slots=True)
class PortfolioScenario:
    """Joint cash inputs for a weighted draw or unweighted stress on one market path."""

    path_id: str
    draw_id: str
    weight: Fraction | None
    cash: Mapping[str, SimulationCash]

    def __post_init__(self) -> None:
        """Validate the draw key, exact conditional weight and entity cash inputs."""
        _require_id(self.path_id, "Portfolio market path ID")
        _require_id(self.draw_id, "Portfolio draw ID")
        if self.weight is not None and (
            not isinstance(self.weight, Fraction) or not 0 <= self.weight <= 1
        ):
            raise ValueError("Conditional weight must be a Fraction from zero to one.")
        if not isinstance(self.cash, Mapping):
            raise ValueError("Portfolio scenario cash requires an entity mapping.")
        cash = {}
        for entity, row in self.cash.items():
            _require_id(entity, "Portfolio entity ID")
            if not isinstance(row, SimulationCash):
                raise ValueError("Supply SimulationCash for each entity.")
            fixings = row.rate_fixings_bps
            if fixings is not None and not isinstance(fixings, Mapping):
                raise ValueError(
                    "Rate fixings require a mapping from dates to basis points."
                )
            cash[entity] = SimulationCash(
                tuple(row.periods),
                None if fixings is None else MappingProxyType(dict(fixings)),
            )
        object.__setattr__(self, "cash", MappingProxyType(cash))


@dataclass(frozen=True, slots=True)
class PortfolioProjectStress:
    """Native debt and cash audit, with the forward settlements included in CFADS."""

    financing: FinancingStressResult
    hedge_settlements_minor: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class PortfolioStressPeriod:
    """Consolidated external amounts at one close in reporting minor units."""

    end: date
    cfads_minor: Fraction
    scheduled_service_minor: Fraction
    closing_arrears_minor: Fraction
    retained_cash_minor: Fraction
    restricted_cash_minor: Fraction
    distributions_minor: Fraction
    sponsor_cures_minor: Fraction

    @property
    def dscr(self) -> Fraction | None:
        """Divide aggregate CFADS by scheduled service, when service is due."""
        if self.scheduled_service_minor:
            return self.cfads_minor / self.scheduled_service_minor
        return None


@dataclass(frozen=True, slots=True)
class PortfolioStressDraw:
    """One complete integrated replay in a shared market and project-risk state."""

    path_id: str
    draw_id: str
    weight: Fraction | None
    projects: tuple[PortfolioProjectStress, ...]
    periods: tuple[PortfolioStressPeriod, ...]
    group_default_on: date | None

    @property
    def minimum_dscr(self) -> Fraction | None:
        """Return the minimum closing group DSCR over serviced periods."""
        return min(
            (dscr for row in self.periods if (dscr := row.dscr) is not None),
            default=None,
        )

    @property
    def net_equity_cash_minor(self) -> Fraction:
        """Return cash distributions to equity less external equity cures."""
        return sum(
            (row.distributions_minor - row.sponsor_cures_minor for row in self.periods),
            start=Fraction(),
        )


@dataclass(frozen=True, slots=True)
class PortfolioStressResult:
    """Complete joint scenarios, with exact weighted events and quantiles."""

    reporting_currency: str
    draws: tuple[PortfolioStressDraw, ...]

    @property
    def group_default_weight(self) -> Fraction:
        """Return the probability of at least one contractually designated default."""
        return sum(
            (
                row.weight
                for row in self.draws
                if row.weight is not None and row.group_default_on is not None
            ),
            start=Fraction(),
        )

    @property
    def any_local_default_weight(self) -> Fraction:
        """Return the probability of any borrower default in the portfolio."""
        return sum(
            (
                row.weight
                for row in self.draws
                if row.weight is not None
                and any(
                    project.financing.default_on is not None for project in row.projects
                )
            ),
            start=Fraction(),
        )

    def quantile(
        self, metric: Literal["minimum_dscr", "net_equity_cash_minor"], level: Fraction
    ) -> Fraction | None:
        """Return the left inverse CDF over positive mass where the metric exists."""
        if metric not in ("minimum_dscr", "net_equity_cash_minor"):
            raise ValueError("Unknown joint portfolio metric.")
        if not isinstance(level, Fraction) or not 0 <= level <= 1:
            raise ValueError("Quantile level must be a Fraction from zero to one.")
        ordered = sorted(
            (Fraction(value), row.weight)
            for row in self.draws
            if row.weight and (value := getattr(row, metric)) is not None
        )
        target = level * sum((weight for _, weight in ordered), start=Fraction())
        cumulative = Fraction()
        for value, weight in ordered:
            cumulative += weight
            if cumulative >= target:
                return value
        return None


def _rounded(amount: Fraction) -> int:
    return -_round_minor(-amount) if amount < 0 else _round_minor(amount)


def _rates(market: MarketPathSet, path: MarketPath, dates: set[date]) -> FxRates:
    pairs = tuple(
        (key, _fx_pair(info.unit))
        for key, info in market.series.items()
        if info.kind == "fx"
    )
    if not dates.issubset(observation.on for observation in path.observations):
        raise ValueError(
            f"Market path {path.path_id!r} must cover every portfolio close."
        )
    quotes = []
    for observation in path.observations:
        if observation.on in dates:
            for key, (source, target) in pairs:
                if key not in observation.values:
                    raise ValueError(
                        f"Missing {key!r} at {observation.on} on {path.path_id!r}."
                    )
                quotes.append(
                    FxQuote(observation.on, source, target, observation.values[key])
                )
    return FxRates(quotes)


def _project_replay(
    project: PortfolioProject, cash: SimulationCash, rates: FxRates
) -> PortfolioProjectStress:
    terms = project.financing
    source, target = terms.operating_currency, terms.account.currency
    forwards = defaultdict(list)
    for forward in project.forwards:
        forwards[forward.strike.on].append(forward)
    path, settlements = [], []
    for row in cash.periods:
        if not isinstance(row, FinancingCashPeriod):
            raise ValueError("Portfolio cash requires FinancingCashPeriod rows.")
        if row.fx_quote is not None or row.hedge_settlement_minor:
            raise ValueError(
                "Portfolio cash must use shared market FX and frozen forwards."
            )
        spot = rates.rate(source, target, row.end)
        quote = None if source == target else FxQuote(row.end, source, target, spot)
        hedge = sum(
            _rounded(
                Fraction(forward.sold_minor)
                * (Fraction(str(forward.strike.rate)) - Fraction(str(spot)))
            )
            for forward in forwards[row.end]
        )
        settlements.append(hedge)
        path.append(replace(row, fx_quote=quote, hedge_settlement_minor=hedge))
    replay = replay_financing(
        terms, cash_path=path, rate_fixings_bps=cash.rate_fixings_bps
    )
    return PortfolioProjectStress(replay, tuple(settlements))


def _group_period(
    end: date,
    projects: tuple[PortfolioProjectStress, ...],
    index: int,
    rates: FxRates,
    currency: str,
) -> PortfolioStressPeriod:
    cfads = service = arrears = retained = restricted = distributions = cures = (
        Fraction()
    )
    for project in projects:
        financing = project.financing
        row = financing.periods[index].workout
        debt = row.facilities[0]
        rate = Fraction(
            str(rates.rate(financing.terms.account.currency, currency, end))
        )
        cfads += row.cfads_minor * rate
        service += (
            debt.scheduled_principal_minor + debt.scheduled_interest_minor
        ) * rate
        arrears += (
            debt.closing_principal_due_minor + debt.closing_interest_due_minor
        ) * rate
        retained += max(0, row.cash.closing_minor) * rate
        restricted += (
            sum(reserve.balance.closing_minor for reserve in row.reserves) * rate
        )
        distributions += row.distribution_paid_minor * rate
        cures += row.sponsor_cure_minor * rate
    return PortfolioStressPeriod(
        end, cfads, service, arrears, retained, restricted, distributions, cures
    )


def _market_paths(market: MarketPathSet) -> dict[str, MarketPath]:
    paths = (*market.weighted_paths, *market.stresses)
    by_id = {path.path_id: path for path in paths}
    if len(by_id) != len(paths) or not market.weighted_paths:
        raise ValueError(
            "Portfolio market paths require unique IDs and weighted paths."
        )
    weights = [path.weight for path in market.weighted_paths]
    if (
        any(
            not isinstance(weight, Decimal)
            or not weight.is_finite()
            or not 0 <= weight <= 1
            for weight in weights
        )
        or sum(Fraction(weight) for weight in weights if weight is not None) != 1
        or any(path.weight is not None for path in market.stresses)
    ):
        raise ValueError(
            "Market weights must sum to one and stresses must be unweighted."
        )
    return by_id


def _scenario_groups(
    by_id: Mapping[str, MarketPath],
    scenarios: Sequence[PortfolioScenario],
    entities: set[str],
) -> dict[str, list[PortfolioScenario]]:
    grouped: dict[str, list[PortfolioScenario]] = {path_id: [] for path_id in by_id}
    seen = set()
    for draw in scenarios:
        if not isinstance(draw, PortfolioScenario) or draw.path_id not in by_id:
            raise ValueError("Supply scenarios with known market path IDs.")
        key = draw.path_id, draw.draw_id
        if key in seen or draw.cash.keys() != entities:
            raise ValueError(
                "Draws need unique keys and cash for every project entity."
            )
        seen.add(key)
        grouped[draw.path_id].append(draw)
    for path_id, draws in grouped.items():
        weighted = by_id[path_id].weight is not None
        if not draws or any((row.weight is not None) != weighted for row in draws):
            raise ValueError(
                "Supply complete draws matching every market path's weight type."
            )
        if weighted and sum(row.weight for row in draws if row.weight is not None) != 1:
            raise ValueError(
                "Conditional draw weights must sum to one on each weighted path."
            )
        for entity in entities:
            first = dict(draws[0].cash[entity].rate_fixings_bps or {})
            if any(
                dict(draw.cash[entity].rate_fixings_bps or {}) != first
                for draw in draws
            ):
                raise ValueError(
                    "A borrower's rate fixings must agree within a market path."
                )
    return grouped


def stress_financed_portfolio(
    projects: Sequence[PortfolioProject],
    *,
    market: MarketPathSet,
    scenarios: Sequence[PortfolioScenario],
    reporting_currency: str,
    group_default_entities: Sequence[str],
) -> PortfolioStressResult:
    """Replay complete joint scenarios without pooling legal cash or re-sizing debt.

    Each project uses a distinct entity and the same financial close and reporting
    dates. External sponsor cures and equity distributions pass through each
    entity's supplied cap and local waterfall. The group default date is the first
    local default among explicitly designated borrowers. A scenario error raises
    before returning a report, so invalid draws cannot silently lose weight.
    """
    _require_currency(reporting_currency)
    if not isinstance(market, MarketPathSet):
        raise ValueError("A common market path set is required.")
    if not projects or any(
        not isinstance(project, PortfolioProject) for project in projects
    ):
        raise ValueError("Supply one or more financed portfolio projects.")
    ordered = sorted(projects, key=lambda project: project.financing.account.entity_id)
    entities = tuple(project.financing.account.entity_id for project in ordered)
    if isinstance(group_default_entities, (str, bytes)):
        raise ValueError("Designated borrowers require a sequence of entity IDs.")
    designated = tuple(group_default_entities)
    for entity in designated:
        _require_id(entity, "Designated default entity ID")
    if len(set(entities)) != len(entities) or len(set(designated)) != len(designated):
        raise ValueError("Portfolio entities and default designations must be unique.")
    if not designated or not set(designated).issubset(entities):
        raise ValueError("Designate one or more known borrowers for group default.")
    first = ordered[0].financing
    ends = tuple(period.end for period in first.periods)
    if any(
        project.financing.closes_on != first.closes_on
        or tuple(period.end for period in project.financing.periods) != ends
        for project in ordered
    ):
        raise ValueError("Projects require shared financial close and reporting dates.")
    paths = _market_paths(market)
    grouped = _scenario_groups(paths, scenarios, set(entities))
    output = []
    for path in sorted(paths.values(), key=lambda p: p.path_id):
        _check_path_calendar(market, path)
        rates = _rates(market, path, set(ends))
        for draw in sorted(grouped[path.path_id], key=lambda row: row.draw_id):
            replay = tuple(
                _project_replay(project, draw.cash[entity], rates)
                for entity, project in zip(entities, ordered, strict=True)
            )
            default = min(
                (
                    on
                    for entity, row in zip(entities, replay, strict=True)
                    if entity in designated
                    and (on := row.financing.default_on) is not None
                ),
                default=None,
            )
            periods = tuple(
                _group_period(end, replay, i, rates, reporting_currency)
                for i, end in enumerate(ends)
            )
            weight = (
                None
                if path.weight is None or draw.weight is None
                else Fraction(path.weight) * draw.weight
            )
            output.append(
                PortfolioStressDraw(
                    path.path_id, draw.draw_id, weight, replay, periods, default
                )
            )
    return PortfolioStressResult(reporting_currency, tuple(output))
