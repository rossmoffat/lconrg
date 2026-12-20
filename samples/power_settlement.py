"""Generate the synthetic #156 request or settle it with the public Python API."""

import json
import sys
from dataclasses import asdict
from datetime import UTC, date, datetime, timedelta
from typing import Any

from lconrg import (
    MeteredInterval,
    PowerContract,
    PowerContractInterval,
    PowerPriceIndex,
    settle_power_contracts,
)

START = datetime(2024, 1, 31, tzinfo=UTC)
HOUR = timedelta(hours=1)
PPA_FROM, PPA_TO = START + 22 * HOUR, START + 27 * HOUR
CFD_TO = START + 25 * HOUR
MARKET_PAYMENT = date(2024, 2, 10)
PPA_JAN_PAYMENT = date(2024, 2, 15)
MARCH_PAYMENT = date(2024, 3, 15)


def inputs() -> tuple[
    list[MeteredInterval],
    list[PowerContract],
    list[PowerContractInterval],
    dict[str, Any],
]:
    """Return meter rows, contracts, contract observations and ledger options."""
    rows = {
        22: (4, 4, 50, 10, 40),
        23: (6, 5, 60, 10, 80),
        24: (1, 1, -20, -1, -5),
        25: (1, 1, 30, 10, None),
        26: (0, 0, 25, 10, None),
        27: (3, 2, 25, None, None),
    }
    observations = []
    terms = []
    eligibility = {}
    for hour in range(48):
        start = START + hour * HOUR
        volume, eligible, market, ppa_reference, cfd_reference = rows.get(
            hour, (0, 0, 25, None, None)
        )
        observations.append(
            MeteredInterval(start, start + HOUR, volume, market, MARKET_PAYMENT)
        )
        eligibility[start] = eligible
        if ppa_reference is not None:
            terms.append(
                PowerContractInterval(
                    "ppa",
                    start,
                    PPA_JAN_PAYMENT if hour < 24 else MARCH_PAYMENT,
                    ppa_reference,
                )
            )
        if cfd_reference is not None:
            terms.append(
                PowerContractInterval("cfd", start, MARCH_PAYMENT, cfd_reference)
            )
    index = PowerPriceIndex(
        "synthetic-monthly", {date(2023, 12, 1): 100, date(2024, 1, 1): 120}, 100, 1
    )
    contracts = [
        PowerContract(
            "ppa",
            "ppa",
            PPA_FROM,
            PPA_TO,
            50,
            "synthetic-physical-v1",
            fixed_mwh=2,
            index=index,
            floor_per_mwh=52,
            cap_per_mwh=55,
            negative_price_rule="negative",
            shortfall_cost_per_mwh=4,
        ),
        PowerContract(
            "cfd",
            "cfd",
            PPA_FROM,
            CFD_TO,
            70,
            "synthetic-financial-v1",
            production_share=0.5,
            negative_price_rule="negative",
        ),
    ]
    options = dict(
        first_day=START.date(),
        end_day=date(2024, 2, 2),
        calendar="GB",
        currency="GBP",
        energy_unit="MWh",
        interval_minutes=60,
        pricing_resolution_minutes=60,
        eligible_energy=eligibility,
    )
    return observations, contracts, terms, options


def json_request() -> str:
    """Generate equivalent JSON with string dates and UTC keys."""
    observations, contracts, terms, options = inputs()
    contract_data = [asdict(contract) for contract in contracts]
    contract_data[0]["index"]["levels"] = {
        month.isoformat(): level
        for month, level in contract_data[0]["index"]["levels"].items()
    }
    options["eligible_energy"] = {
        key.isoformat(): value for key, value in options["eligible_energy"].items()
    }
    return json.dumps(
        dict(
            schema_version=1,
            observations=[asdict(row) for row in observations],
            contracts=contract_data,
            contract_intervals=[asdict(row) for row in terms],
            **options,
        ),
        default=lambda value: value.isoformat(),
        indent=2,
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["--request"]:
        print(json_request())
    else:
        meter, contracts, terms, options = inputs()
        result = settle_power_contracts(meter, contracts, terms, **options)
        print(
            json.dumps(
                asdict(result), default=lambda value: value.isoformat(), allow_nan=False
            )
        )
