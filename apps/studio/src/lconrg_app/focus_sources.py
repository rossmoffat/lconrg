"""Load and explain the repository's Studio datasets."""

from pathlib import Path

from lconrg import load_case

from .focus_import import CaseSource, ImportCommit
from .portfolio import CaseKey, Portfolio, ScenarioId, TechnologyId

_DESNZ_PATH = Path("samples/desnz/2025/2030-portfolio")


def _sample_root() -> Path:
    """Find the checked-out samples independently of the working directory."""
    for parent in Path(__file__).resolve().parents:
        sample = parent / _DESNZ_PATH
        if (parent / "uv.lock").is_file() and sample.is_dir():
            return sample
    raise ValueError(
        "The DESNZ sample requires the samples directory in the app checkout."
    )


DESNZ_TECHNOLOGIES = {
    "gas-ccgt": "Gas CCGT",
    "gas-ocgt-300mw": "Gas OCGT (300 MW class)",
    "gas-ocgt-760mw": "Gas OCGT (760 MW class)",
    "gas-reciprocating-engine": "Gas reciprocating engine",
    "onshore-wind": "Onshore wind",
    "fixed-offshore-wind": "Fixed offshore wind",
    "large-scale-solar": "Large-scale solar",
}
DESNZ_SCENARIOS = {
    "2030-central": "2030 central load",
    "2030-low-load": "2030 low gas load",
    "2030-high-load": "2030 high gas load",
}
SOURCE_LABELS = {
    "built-in": "Built-in opening example",
    "desnz": "DESNZ sample data",
    "uploaded": "Uploaded portfolio",
    "brief": "Reopened Decision Brief",
    "draft": "Restored portable draft",
}
SOURCE_TAGS = {
    "built-in": "Built-in",
    "desnz": "DESNZ",
    "uploaded": "Uploaded",
    "brief": "Brief",
    "draft": "Draft",
}
SOURCE_EXPLANATIONS = {
    "built-in": (
        "Reference uses the illustrative opening assumptions. Gas shock uses "
        "a 25% higher gas price curve where defined; neither is a market forecast."
    ),
    "desnz": (
        "Illustrative reconstruction from DESNZ Electricity Generation Costs 2025, "
        "not the department’s published LCOE outputs. Low and high cases vary gas "
        "utilisation; renewables have a central case only. Costs are in real 2024 GBP."
    ),
}


def load_desnz_sample() -> ImportCommit:
    """Load all curated 2030 sample cases and their repository market data."""
    root = _sample_root()
    cases = {}
    sources = {}
    fuelled = set()
    for technology in DESNZ_TECHNOLOGIES:
        for scenario in DESNZ_SCENARIOS:
            path = root / f"{technology}__{scenario}.json"
            gas = technology.startswith("gas-")
            if not gas and scenario != "2030-central":
                continue
            key = CaseKey(TechnologyId(technology), ScenarioId(scenario))
            cases[key] = load_case(path)
            sources[key] = CaseSource(
                path.name, "gas-and-traded-carbon-2024-gbp.csv" if gas else None, gas
            )
            if gas:
                fuelled.add(key.technology_id)
    return ImportCommit(Portfolio(cases), sources, frozenset(fuelled))
