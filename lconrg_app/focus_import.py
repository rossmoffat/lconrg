"""Explicit staged intake controls for the opt-in Streamlit workspace."""

from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
from re import fullmatch

import streamlit as st
from streamlit.runtime.uploaded_file_manager import UploadedFile

from .intake import (
    MAX_ASSET_BYTES,
    MAX_ASSETS,
    MAX_BATCH_BYTES,
    MAX_CASES,
    ImportRequest,
    StagedImport,
    UploadedAsset,
    commit_import,
    stage_import,
)
from .portfolio import CaseKey, Portfolio, ScenarioId, TechnologyId


@dataclass(frozen=True)
class CaseSource:
    """Retain the actual JSON and explicitly selected market file names."""

    case_name: str
    market_name: str | None = None
    gas_from_market: bool = False


@dataclass(frozen=True)
class ImportCommit:
    """The next workspace, ready only after explicit selection and commit."""

    portfolio: Portfolio
    sources: dict[CaseKey, CaseSource]
    fuelled: frozenset[TechnologyId]


def _assets(files: Sequence[UploadedFile]) -> tuple[UploadedAsset, ...]:
    if len(files) > MAX_ASSETS or sum(file.size for file in files) > MAX_BATCH_BYTES:
        raise ValueError("Too many uploads or more than 16 MiB in this batch.")
    if any(file.size > MAX_ASSET_BYTES for file in files):
        raise ValueError("Each file must be at most 2 MiB.")
    return tuple(
        UploadedAsset(file.file_id, file.name, file.getvalue()) for file in files
    )


def _request(asset: UploadedAsset, csv: dict[str, str], index: int) -> ImportRequest:
    filename = asset.name.removesuffix(".json").removesuffix(".JSON")
    tech, _, scenario = filename.partition("__")
    prefix = f"studio_import_{asset.asset_id}_{index}"
    st.caption(asset.name)
    technology_id = st.text_input(
        f"Technology ID — {asset.name}", tech, key=f"{prefix}_tech"
    )
    scenario_id = st.text_input(
        f"Scenario ID — {asset.name}", scenario or "reference", key=f"{prefix}_scenario"
    )
    market = st.selectbox(
        f"Market CSV — {asset.name}",
        [None, *csv],
        format_func=lambda key: "No market CSV" if key is None else csv[key],
        key=f"{prefix}_market",
    )
    return ImportRequest(
        CaseKey(TechnologyId(technology_id.strip()), ScenarioId(scenario_id.strip())),
        asset.asset_id,
        market,
    )


def _id_valid(key: CaseKey) -> bool:
    return all(
        fullmatch(r"[A-Za-z0-9_-]{1,64}", value)
        for value in (key.technology_id, key.scenario_id)
    )


def _signature(
    assets: Sequence[UploadedAsset], requests: Sequence[ImportRequest], append: bool
) -> str:
    # UploadedFile IDs identify immutable uploaded bytes for this session.
    items = tuple((asset.asset_id, asset.name, len(asset.content)) for asset in assets)
    return sha256(repr((items, tuple(requests), append)).encode()).hexdigest()


def _sources(
    requests: Sequence[ImportRequest], assets: Sequence[UploadedAsset]
) -> dict[CaseKey, CaseSource]:
    by_id = {asset.asset_id: asset for asset in assets}
    result = {}
    for request in requests:
        case = by_id[request.case_asset_id]
        market = (
            by_id.get(request.market_asset_id)
            if request.market_asset_id is not None
            else None
        )
        first_line = market.content.partition(b"\n")[0] if market is not None else b""
        result[request.key] = CaseSource(
            case.name,
            market.name if market else None,
            b"fuel_price_gbp_per_mwh" in first_line,
        )
    return result


def _commit_preview(
    staged: StagedImport,
    existing: Portfolio | None,
    signature: str,
    assets: Sequence[UploadedAsset],
    requests: Sequence[ImportRequest],
    prior_sources: dict[CaseKey, CaseSource],
    prior_fuelled: frozenset[TechnologyId],
) -> ImportCommit | None:
    ready = [row.request.key for row in staged.previews if row.error is None]
    all_clean = not staged.asset_errors and len(ready) == len(staged.previews)
    for error in staged.asset_errors:
        st.error(error)
    for row in staged.previews:
        key = row.request.key
        label = f"{key.technology_id} / {key.scenario_id} · {row.filename}"
        if row.error is None:
            st.text(f"Ready: {label}")
        else:
            st.error(f"{label}: {row.error}")
    st.caption("Nothing has been added yet. Confirm the cases and fuel scope below.")
    selected = st.multiselect(
        "Ready cases to load",
        ready,
        default=ready if all_clean else [],
        format_func=lambda key: f"{key.technology_id} / {key.scenario_id}",
        key=f"studio_selected_{signature}",
    )
    ids = list(
        dict.fromkeys([*(key.technology_id for key in ready), *sorted(prior_fuelled)])
    )
    fuelled = st.multiselect(
        "Technologies using the gas curve",
        ids,
        default=[key for key in ids if key in prior_fuelled],
        key=f"studio_fuelled_{signature}",
        help="Choose only technologies affected by shared gas edits.",
    )
    if not st.button(
        "Load selected cases", disabled=not selected, key="studio_load_import"
    ):
        return None
    merged = commit_import(staged, existing, selected=selected)
    provided = _sources(requests, assets)
    sources = prior_sources | {key: provided[key] for key in selected}
    effective_tech = {key.technology_id for key in merged.keys()}
    st.session_state.pop("studio_staged_import", None)
    return ImportCommit(merged, sources, frozenset(fuelled) & effective_tech)


def render_intake(
    portfolio: Portfolio,
    *,
    example: bool,
    sources: dict[CaseKey, CaseSource],
    fuelled: frozenset[TechnologyId],
) -> ImportCommit | None:
    """Stage explicit file bindings; commit only explicitly selected clean rows."""
    with st.expander(
        "Import portfolio", expanded=bool(st.session_state.get("studio_files"))
    ):
        st.caption(
            "Upload case JSONs and, if referenced, market CSVs. "
            "Naming a case technology__scenario.json fills the editable IDs. "
            "Loading a portfolio starts a new working revision."
        )
        files = st.file_uploader(
            "Upload case JSONs and market CSVs",
            type=["json", "csv"],
            accept_multiple_files=True,
            key="studio_files",
        )
        if not files:
            return None
        try:
            assets = _assets(files)
        except ValueError as exc:
            st.error(str(exc))
            return None
        cases = [asset for asset in assets if asset.name.lower().endswith(".json")]
        if not cases or len(cases) > MAX_CASES:
            st.error("Upload between 1 and 64 case JSON files per batch.")
            return None
        csv = {
            asset.asset_id: asset.name
            for asset in assets
            if asset.name.lower().endswith(".csv")
        }
        append = not example and st.checkbox(
            "Append to loaded cases",
            value=True,
            key="studio_import_append",
            help="Appends to the loaded baseline, not the edited working revision.",
        )
        return _stage_and_choose(
            assets, cases, csv, append, portfolio, sources, fuelled
        )


def _stage_and_choose(
    assets: Sequence[UploadedAsset],
    cases: Sequence[UploadedAsset],
    csv: dict[str, str],
    append: bool,
    portfolio: Portfolio,
    sources: dict[CaseKey, CaseSource],
    fuelled: frozenset[TechnologyId],
) -> ImportCommit | None:
    requests = [_request(asset, csv, i) for i, asset in enumerate(cases)]
    signature = _signature(assets, requests, append)
    existing = portfolio if append else None
    if st.button("Stage import", key="studio_stage_import"):
        st.session_state.pop("studio_staged_import", None)
        if not all(_id_valid(request.key) for request in requests):
            st.error("IDs must be 1–64 letters, digits, hyphens or underscores.")
            return None
        try:
            staged = stage_import(assets, requests, existing)
        except ValueError as exc:
            st.error(str(exc))
            return None
        st.session_state.studio_staged_import = (signature, staged)
    previous = st.session_state.get("studio_staged_import")
    if previous is None:
        return None
    previous_signature, previously_staged = previous
    if signature != previous_signature:
        st.info("The files or bindings changed. Stage the updated import.")
        return None
    return _commit_preview(
        previously_staged,
        existing,
        signature,
        assets,
        requests,
        sources if append else {},
        fuelled if append else frozenset(),
    )
