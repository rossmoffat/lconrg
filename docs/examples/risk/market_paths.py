"""Load a synthetic concurrent gas, power and weather ensemble and replay it."""

import json
from datetime import date
from decimal import Decimal
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from lconrg import capture_market_paths, load_market_paths, replay_market_paths


def main() -> None:
    """Check the weighted observations and an unweighted stress after replay."""
    here = Path(__file__).resolve().parent
    with TemporaryDirectory() as scratch:
        folder = Path(scratch)
        manifest = copyfile(here / "market_paths.json", folder / "market_paths.json")
        table = copyfile(here / "market_paths.csv", folder / "market_paths.csv")
        imported = load_market_paths(manifest)
        saved = folder / "market-paths-snapshot.json"
        saved.write_text(json.dumps(capture_market_paths(manifest)), encoding="utf-8")
        manifest.unlink()
        table.unlink()
        replayed = replay_market_paths(saved)
        if replayed != imported:
            raise ValueError("Replay changed the paths or their source hashes.")

    calm, windy = replayed.weighted_paths
    (stress,) = replayed.stresses
    leap_day = windy.observations[-1]
    if (
        (calm.path_id, windy.path_id, stress.path_id) != ("calm", "windy", "high-gas")
        or calm.weight != Decimal("0.25")
        or windy.weight != Decimal("0.75")
        or stress.weight is not None
        or leap_day.on != date(2028, 2, 29)
        or (leap_day.values["gb-power"], leap_day.values["wind"]) != (-6, 19)
        or stress.observations[-1].values["gb-gas"] != 99
    ):
        raise ValueError("The synthetic paths did not match the source controls.")
    print("Replayed calm (0.25), windy (0.75), and high-gas (unweighted).")
    print("Windy leap day: GBP -6/MWh power and 19 m/s wind on the same path.")
    print("High-gas leap day: GBP 99/MWh of fuel.")


if __name__ == "__main__":
    main()
