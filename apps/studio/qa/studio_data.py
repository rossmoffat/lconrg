"""Synthetic browser payloads and a staged 10 × 8 benchmark portfolio."""

import json
from dataclasses import asdict, replace
from time import perf_counter
from typing import TypedDict

from lconrg_app.intake import ImportRequest, UploadedAsset, commit_import, stage_import
from lconrg_app.portfolio import CaseKey, Portfolio, ScenarioId, TechnologyId
from studio_tests.studio_cases import synthetic_ccgt


class UploadFile(TypedDict):
    """Playwright file-upload payload that does not need a local file."""

    name: str
    mimeType: str
    buffer: bytes


TECHNOLOGIES = tuple(
    TechnologyId(f"{'gas' if i < 8 else 'wind'}-{i:02d}") for i in range(10)
)
SCENARIOS = tuple(ScenarioId(f"scenario-{i:02d}") for i in range(8))
FUELLED = frozenset(TECHNOLOGIES[:8])


def json_upload(technology: str, scenario: str, content: bytes) -> UploadFile:
    """Give the real import form a filename it can resolve into explicit IDs."""
    return {
        "name": f"{technology}__{scenario}.json",
        "mimeType": "application/json",
        "buffer": content,
    }


def sample_upload(technology: str, scenario: str) -> UploadFile:
    """Package a golden CCGT example without using user or market files."""
    return json_upload(
        technology, scenario, json.dumps(asdict(synthetic_ccgt())).encode("utf-8")
    )


def benchmark_portfolio() -> tuple[Portfolio, float]:
    """Stage two allowed 40-case uploads and time parsing plus explicit commit."""
    batches: list[tuple[list[UploadedAsset], list[ImportRequest]]] = [
        ([], []),
        ([], []),
    ]
    for i, technology in enumerate(TECHNOLOGIES):
        for j, scenario_id in enumerate(SCENARIOS):
            case = synthetic_ccgt(gas_multiplier=1.0 + j / 16, load_factor=0.60)
            plant = replace(
                case.plant,
                capacity_mw=700.0 - 25 * i,
                efficiency=(0.55 - 0.01 * i) if technology in FUELLED else 1.0,
                fuel_carbon_intensity_t_per_mwh=(
                    case.plant.fuel_carbon_intensity_t_per_mwh
                    if technology in FUELLED
                    else 0.0
                ),
            )
            scenario = case.scenario
            if technology not in FUELLED:
                scenario = replace(scenario, fuel_price_gbp_per_mwh=0.0)
            content = json.dumps(asdict(replace(case, plant=plant, scenario=scenario)))
            asset_id = f"{technology}__{scenario_id}"
            assets, requests = batches[i // 5]
            assets.append(UploadedAsset(asset_id, f"{asset_id}.json", content.encode()))
            requests.append(ImportRequest(CaseKey(technology, scenario_id), asset_id))
    start = perf_counter()
    portfolio: Portfolio | None = None
    for assets, requests in batches:
        portfolio = commit_import(stage_import(assets, requests, portfolio), portfolio)
    elapsed_ms = (perf_counter() - start) * 1000
    if portfolio is None or len(portfolio.keys()) != 80:
        raise RuntimeError("Expected all 80 synthetic benchmark cases to load.")
    return portfolio, elapsed_ms
