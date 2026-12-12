"""Stage bounded, explicitly bound uploads before changing the portfolio.

JSON uses the local case schema. In this adapter a market reference is a
plain CSV filename and the request supplies the uploaded asset ID to use.
The market parser, not the browser filename, determines fields and units.
Oversized batches are rejected before parsing; individual case errors
remain visible and require an explicit clean-subset selection.
"""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from io import BytesIO

from lconrg import Case, PlantSpec, calculate_lcoe
from lconrg.case import _parse_case_text
from lconrg.market import MarketProfile, load_market_profile
from lconrg.scenario import LIFECYCLE_COSTS, MAX_YEAR, MIN_YEAR

from .portfolio import CaseKey, Portfolio

MAX_CASES = 64
MAX_ASSETS = 128
MAX_ASSET_BYTES = 2 * 1024**2
MAX_BATCH_BYTES = 16 * 1024**2
MAX_OPERATING_YEARS = 100


@dataclass(frozen=True)
class UploadedAsset:
    """Represent an upload by an opaque ID, display name and bounded bytes."""

    asset_id: str
    name: str
    content: bytes


@dataclass(frozen=True)
class ImportRequest:
    """Bind a case JSON and, when referenced, one CSV to a specific pair."""

    key: CaseKey
    case_asset_id: str
    market_asset_id: str | None = None


@dataclass(frozen=True)
class Preview:
    """Report the pair, file and validation diagnostic, if any."""

    request: ImportRequest
    filename: str | None
    error: str | None = None


@dataclass(frozen=True)
class StagedImport:
    """Hold a preview and detached effective cases until an explicit commit."""

    previews: tuple[Preview, ...]
    asset_errors: tuple[str, ...]
    _portfolio: Portfolio = field(repr=False)


class _UploadBytes(BytesIO):
    def __init__(self, asset: UploadedAsset) -> None:
        super().__init__(asset.content)
        self.name = asset.name


def _plain_filename(name: str, suffix: str) -> bool:
    return (
        bool(name)
        and len(name) <= 255
        and not any(c in name for c in "/\\:")
        and not any(ord(c) < 32 or ord(c) == 127 for c in name)
        and name.casefold().endswith(suffix)
    )


def _bounded_uploads(
    assets: Sequence[UploadedAsset], requests: Sequence[ImportRequest]
) -> None:
    if len(assets) > MAX_ASSETS or len(requests) > MAX_CASES:
        raise ValueError(
            f"Import at most {MAX_ASSETS} files and {MAX_CASES} cases at once."
        )
    total = 0
    for asset in assets:
        if not isinstance(asset.content, bytes):
            raise ValueError(f"{asset.name}: upload content must be bytes.")
        size = len(asset.content)
        if size > MAX_ASSET_BYTES:
            raise ValueError(f"{asset.name}: maximum {MAX_ASSET_BYTES} bytes per file.")
        total += size
    if total > MAX_BATCH_BYTES:
        raise ValueError(f"Maximum {MAX_BATCH_BYTES} bytes across all uploaded files.")


def _year_in_range(year: object) -> bool:
    return type(year) is int and MIN_YEAR <= year <= MAX_YEAR


def _validate_window(plant: PlantSpec) -> None:
    first, lifetime = plant.start_year, plant.lifetime_years
    if not _year_in_range(first):
        raise ValueError(f"plant.start_year must be in {MIN_YEAR}–{MAX_YEAR}: {first}.")
    if (
        type(lifetime) is not int
        or not 1 <= lifetime <= MAX_OPERATING_YEARS
        or first + lifetime - 1 > MAX_YEAR
    ):
        raise ValueError(
            f"plant.lifetime_years must be 1–{MAX_OPERATING_YEARS}, "
            f"ending by {MAX_YEAR}: {lifetime} from {first}."
        )


def _validate_years(case: Case) -> None:
    _validate_window(case.plant)
    for field_name in ("capital_cost_gbp", *LIFECYCLE_COSTS):
        amounts = getattr(case.plant, field_name)
        if not isinstance(amounts, Mapping):
            raise ValueError(f"plant.{field_name} must map years to amounts.")
        for year in amounts:
            if not _year_in_range(year):
                raise ValueError(f"plant.{field_name} year {year} is out of range.")
    finance = case.financial
    if not _year_in_range(finance.base_year):
        raise ValueError(f"financial.base_year {finance.base_year} is out of range.")
    if finance.price_base_year is not None and not _year_in_range(
        finance.price_base_year
    ):
        raise ValueError(
            f"financial.price_base_year {finance.price_base_year} is out of range."
        )


def _asset_errors(assets: Sequence[UploadedAsset]) -> dict[str, str]:
    ids = Counter(asset.asset_id for asset in assets)
    names = Counter(asset.name.casefold() for asset in assets)
    errors = {}
    for asset in assets:
        if not asset.asset_id.strip() or ids[asset.asset_id] != 1:
            errors[asset.asset_id] = f"{asset.name}: missing or duplicate upload ID."
        elif not any(_plain_filename(asset.name, s) for s in (".json", ".csv")):
            errors[asset.asset_id] = f"{asset.name}: use a plain JSON or CSV filename."
        elif names[asset.name.casefold()] != 1:
            errors[asset.asset_id] = f"{asset.name}: ambiguous duplicate filename."
    return errors


def _get_asset(
    assets: Mapping[str, UploadedAsset],
    errors: Mapping[str, str],
    asset_id: str,
    suffix: str,
) -> UploadedAsset:
    if asset_id in errors:
        raise ValueError(errors[asset_id])
    asset = assets.get(asset_id)
    if asset is None:
        raise ValueError(f"Missing uploaded {suffix} file for ID {asset_id!r}.")
    if not _plain_filename(asset.name, suffix):
        raise ValueError(f"{asset.name}: expected an uploaded {suffix} file.")
    return asset


def _read_case(
    request: ImportRequest,
    assets: Mapping[str, UploadedAsset],
    errors: Mapping[str, str],
) -> Case:
    json_asset = _get_asset(assets, errors, request.case_asset_id, ".json")
    used_market = False

    def read_market(reference: str, plant: PlantSpec) -> MarketProfile:
        nonlocal used_market
        if not _plain_filename(reference, ".csv"):
            raise ValueError("scenario.market_data_csv must name a file, not a path.")
        if request.market_asset_id is None:
            raise ValueError(
                f"scenario.market_data_csv {reference!r} needs an explicit CSV binding."
            )
        asset = _get_asset(assets, errors, request.market_asset_id, ".csv")
        _validate_window(plant)
        used_market = True
        return load_market_profile(
            _UploadBytes(asset),
            start_year=plant.start_year,
            lifetime_years=plant.lifetime_years,
        )

    case = _parse_case_text(json_asset.content.decode("utf-8"), read_market)
    if request.market_asset_id is not None and not used_market:
        raise ValueError("Remove the CSV binding: scenario.market_data_csv is missing.")
    _validate_years(case)
    calculate_lcoe(case.plant, case.scenario, case.financial)
    return case


def _validate_key(
    key: CaseKey, existing: set[CaseKey], counts: Mapping[CaseKey, int]
) -> None:
    if not key.technology_id.strip() or not key.scenario_id.strip():
        raise ValueError("Technology and scenario IDs must be nonempty.")
    if key in existing or counts[key] > 1:
        raise ValueError("Duplicate technology/scenario pair; no case was overwritten.")


def stage_import(
    assets: Sequence[UploadedAsset],
    requests: Sequence[ImportRequest],
    existing: Portfolio | None = None,
) -> StagedImport:
    """Preview imported cases without modifying the existing portfolio."""
    _bounded_uploads(assets, requests)
    uploaded = {asset.asset_id: asset for asset in assets}
    errors = _asset_errors(assets)
    existing_keys = set(existing.keys()) if existing is not None else set()
    counts = Counter(request.key for request in requests)
    previews = []
    accepted = {}
    for request in requests:
        asset = uploaded.get(request.case_asset_id)
        filename = None if asset is None else asset.name
        try:
            _validate_key(request.key, existing_keys, counts)
            accepted[request.key] = _read_case(request, uploaded, errors)
        except (
            ValueError,
            TypeError,
            OverflowError,
            RecursionError,
            RuntimeWarning,
        ) as exc:
            previews.append(Preview(request, filename, str(exc)))
        else:
            previews.append(Preview(request, filename))
    return StagedImport(tuple(previews), tuple(errors.values()), Portfolio(accepted))


def _cases_for(portfolio: Portfolio, keys: Sequence[CaseKey]) -> dict[CaseKey, Case]:
    return {key: case for key in keys if (case := portfolio.case_for(key)) is not None}


def commit_import(
    staged: StagedImport,
    existing: Portfolio | None = None,
    *,
    selected: Sequence[CaseKey] | None = None,
) -> Portfolio:
    """Commit all clean entries, or explicitly select a clean subset."""
    valid_keys = set(staged._portfolio.keys())
    if selected is None:
        if staged.asset_errors or any(p.error is not None for p in staged.previews):
            raise ValueError(
                "Fix the import errors or explicitly select a clean subset."
            )
        selected = staged._portfolio.keys()
    if not selected or len(set(selected)) != len(selected):
        raise ValueError("Select at least one case, once per pair.")
    if not set(selected) <= valid_keys:
        raise ValueError("The selection includes a case that is not ready to import.")
    existing_keys = existing.keys() if existing is not None else ()
    if set(selected).intersection(existing_keys):
        raise ValueError("An imported pair already exists; no case was overwritten.")

    cases = _cases_for(existing, existing_keys) if existing is not None else {}
    cases.update(_cases_for(staged._portfolio, selected))
    return Portfolio(cases)
