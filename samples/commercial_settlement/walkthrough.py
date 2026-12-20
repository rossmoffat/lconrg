"""Reproduce synthetic settlement requests, source traces and the annual DCF."""

import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime, timedelta
from math import fsum
from pathlib import Path
from sys import argv

from lconrg import (
    ConcessionPeriod,
    ConcessionTerms,
    MeteredInterval,
    PowerContract,
    PowerContractInterval,
    ScheduleInterval,
    ThermalSchedule,
    calculate_measure,
    settle_concession,
    settle_generation_schedule,
    settle_power_contracts,
)

START = datetime(2031, 12, 31, tzinfo=UTC)
HOUR = timedelta(hours=1)
JAN = date(2032, 1, 15)
FEB = date(2032, 2, 1)
MAR = date(2032, 3, 1)
SOURCE = "Synthetic commercial settlement control"
TARGET = "capacity-contract"
QUOTE = {
    "measure": "capacity-break-even",
    "target": TARGET,
    "start_year": 2032,
    "term_years": 1,
}
SALE_COMPONENTS = {"merchant_sale", "ppa_sale", "cfd_sale"}


@dataclass(frozen=True)
class InvoiceLine:
    """Fixture invoice component and the corresponding full scheduled payment."""

    physical_id: str
    stream_id: str
    billing_source: str
    accrual_date: date
    payment_date: date
    quantity: float
    unit: str
    gross: float
    adjustment: float
    amount: float

    def trace(self) -> dict:
        """Attach stable settlement, invoice, adjustment and receipt identifiers."""
        # Group components with the same source, accrual and payment under one invoice.
        # Cash remains itemised so the payment-year bridge retains each stream.
        case = self.physical_id.split("/", 1)[0]
        invoice_id = (
            f"{case}/invoice/{self.billing_source}/"
            f"{self.accrual_date}/{self.payment_date}"
        )
        line_id = f"{self.physical_id}/{self.stream_id}"
        return {
            **asdict(self),
            "settlement_line_id": line_id,
            "invoice_id": invoice_id,
            "invoice_line_id": f"{line_id}/invoice",
            "adjustment_id": f"{line_id}/adjustment" if self.adjustment else None,
            "receipt_id": f"{line_id}/receipt",
            "payment_year": self.payment_date.year,
        }


def _write_json(folder: Path, name: str, data: object) -> Path:
    path = folder / f"{name}.json"
    path.write_text(
        json.dumps(
            data, indent=2, default=lambda value: value.isoformat(), allow_nan=False
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def _power_example(folder: Path, case: str, *, contracted: bool) -> list[InvoiceLine]:
    gb_rows = {
        22: (4, 40, START.date()),
        23: (1, 40, START.date()),
        24: (3, 30, FEB),
        25: (2, 20, FEB),
    }
    ie_rows = {23: (3, 40, JAN), 24: (2, -10, date(2032, 2, 15)), 25: (1, 50, JAN)}
    meter = []
    for hour in range(48):
        start = START + hour * HOUR
        output, price, paid = (gb_rows if contracted else ie_rows).get(
            hour, (0, 0, FEB)
        )
        meter.append(MeteredInterval(start, start + HOUR, output, price, paid))

    options = {
        "first_day": START.date(),
        "end_day": (START + 48 * HOUR).date(),
        "calendar": "GB" if contracted else "IE",
        "currency": "GBP" if contracted else "EUR",
        "interval_minutes": 60,
        "pricing_resolution_minutes": 60,
    }
    contracts = []
    periods = []
    if contracted:
        dispatch = [
            ScheduleInterval(
                row.start_utc,
                row.end_utc,
                row.price_per_mwh,
                row.payment_date,
                thermal=(ThermalSchedule("generator", row.energy, 2, 0.2),),
            )
            for row in meter
        ]
        limits = {"import_limit_mw": 0, "export_limit_mw": 4}
        schedule = settle_generation_schedule(dispatch, **options, **limits)
        _write_json(
            folder,
            "gb-schedule-request",
            {
                "schema_version": 1,
                **options,
                **limits,
                "intervals": [asdict(row) for row in dispatch],
            },
        )
        _write_json(folder, "gb-schedule-python", asdict(schedule))
        meter = schedule.export_observations
        ppa_start, boundary = START + 22 * HOUR, START + 24 * HOUR
        contracts = [
            PowerContract(
                "ppa",
                "ppa",
                ppa_start,
                boundary,
                50,
                SOURCE,
                fixed_mwh=2,
                shortfall_cost_per_mwh=10,
            ),
            PowerContract(
                "cfd",
                "cfd",
                boundary,
                boundary + HOUR,
                60,
                SOURCE,
                production_share=0.5,
            ),
        ]
        periods = [
            PowerContractInterval("ppa", ppa_start, JAN),
            PowerContractInterval("ppa", ppa_start + HOUR, JAN),
            PowerContractInterval("cfd", boundary, MAR, reference_price_per_mwh=70),
        ]

    power_options = {**options, "energy_unit": "MWh"}
    result = settle_power_contracts(meter, contracts, periods, **power_options)
    _write_json(
        folder,
        f"{case}-request",
        {
            "schema_version": 1,
            **power_options,
            "observations": [asdict(row) for row in meter],
            "contracts": [asdict(row) for row in contracts],
            "contract_intervals": [asdict(row) for row in periods],
        },
    )
    _write_json(folder, f"{case}-python", asdict(result))
    physical = {}
    lines = []
    for interval in result.intervals:
        physical_id = f"{case}/meter/{interval.start_utc.isoformat()}"
        physical[physical_id] = asdict(interval)
        for item in interval.lines:
            gross = item.amount if item.component in SALE_COMPONENTS else 0
            component = item.component.replace("_", "-")
            billing_source = item.contract_id or "market"
            stream_id = f"{billing_source}-{component}"
            lines.append(
                InvoiceLine(
                    physical_id,
                    stream_id,
                    billing_source,
                    interval.accrual_date,
                    item.payment_date,
                    item.quantity_mwh,
                    "MWh",
                    gross,
                    item.amount - gross,
                    item.amount,
                )
            )
    _write_json(folder, f"{case}-physical", physical)
    return lines


def _concession_example(folder: Path, case: str, request: Path) -> None:
    data = json.loads(request.read_bytes())
    periods = [
        ConcessionPeriod(
            **{
                key: date.fromisoformat(value) if key.endswith("_date") else value
                for key, value in row.items()
            }
        )
        for row in data["periods"]
    ]
    result = settle_concession(ConcessionTerms(**data["terms"]), periods)
    _write_json(folder, f"{case}-python", asdict(result))
    physical = {}
    lines = []
    for period in result.periods:
        physical_id = f"{case}/service/{period.period.start_date}"
        physical[physical_id] = asdict(period)
        for line in period.lines:
            gross = (
                line.amount if line.component in {"capacity_payment", "tariff"} else 0
            )
            lines.append(
                InvoiceLine(
                    physical_id,
                    f"{result.terms.contract_id}-{line.component}",
                    result.terms.contract_id,
                    period.accrual_date,
                    period.period.payment_date,
                    line.quantity,
                    line.unit,
                    gross,
                    line.amount - gross,
                    line.amount,
                )
            )
    _write_json(folder, f"{case}-physical", physical)
    _write_json(folder, f"{case}-trace", [line.trace() for line in lines])


def _gb_valuation(folder: Path, power_lines: list[InvoiceLine]) -> None:
    billed = {2031: 800, 2032: 600, 2033: 400}
    prices = {2031: 0.10, 2032: 0.20, 2033: 0.25}
    lines = list(power_lines)
    contracts = {}
    for stream, schedule, unit in (
        (TARGET, billed, "billed kW-year"),
        ("ancillary", {2032: 30, 2033: 25}, "GBP"),
    ):
        for year, quantity in schedule.items():
            day = date(year, 12, 31)
            amount = quantity * prices[year] if stream == TARGET else quantity
            physical_id = f"gb/contract/{stream}/{year}"
            contracts[physical_id] = {
                "stream_id": stream,
                "quantity": quantity,
                "unit": unit,
                "rate": prices[year] if stream == TARGET else 1,
                "accrual_date": day,
                "payment_date": day,
            }
            lines.append(
                InvoiceLine(
                    physical_id,
                    stream,
                    stream,
                    day,
                    day,
                    quantity,
                    unit,
                    amount,
                    0,
                    amount,
                )
            )
    _write_json(folder, "gb-contract-inputs", contracts)
    _write_json(folder, "gb-trace", [line.trace() for line in lines])

    stream_year = defaultdict(list)
    month_stream = defaultdict(list)
    for line in lines:
        year = line.payment_date.year
        month = line.payment_date.replace(day=1).isoformat()
        stream_year[line.stream_id, year].append(line.amount)
        month_stream[month, line.stream_id].append(line.amount)

    streams = {}
    for (stream, year), amounts in sorted(stream_year.items()):
        if stream == TARGET:
            continue
        # Store resolved cash by commercial stream without allocating annual plant MWh.
        kind = "ancillary" if stream == "ancillary" else "other"
        entry = streams.setdefault(stream, {"kind": kind, "source": SOURCE, "cash": {}})
        entry["cash"][year] = fsum(amounts)
    streams[TARGET] = {
        "kind": "capacity",
        "source": SOURCE,
        "billed_kw": billed,
        "price_per_kw_year": prices,
    }
    manifest = {
        "cases": {
            "gb": {
                "dcf": {
                    "currency": "GBP",
                    "base_year": 2031,
                    "cash_flow_basis": "nominal",
                    "discount_rate_basis": "nominal",
                    "discount_rate": 0.10,
                    "capex": {2031: 500},
                    "operating_costs": {2032: 70, 2033: 10},
                },
                "annual_receipts": {
                    "schema_version": 1,
                    "currency": "GBP",
                    "cash_flow_basis": "nominal",
                    "streams": streams,
                },
            }
        },
    }
    _write_json(
        folder,
        "gb-monthly-bridge",
        [
            {"payment_month": month, "stream_id": stream, "amount": fsum(amounts)}
            for (month, stream), amounts in sorted(month_stream.items())
        ],
    )
    path = _write_json(folder, "gb-project", manifest)
    priced = calculate_measure(path, **QUOTE)
    _write_json(folder, "gb-quote-python", priced.to_dict())
    _write_json(
        folder,
        "gb-npv-python",
        calculate_measure(path, measure="project-npv").to_dict(),
    )
    if priced.quote is None:
        raise RuntimeError("The GB fixture must produce a capacity quote.")
    prices[2032] = priced.quote.rate_per_kw_year
    path = _write_json(folder, "gb-repriced", manifest)
    _write_json(
        folder,
        "gb-repriced-python",
        calculate_measure(path, measure="project-npv").to_dict(),
    )


def main(folder: Path) -> None:
    """Write all reproducible requests and audit files to a new directory."""
    folder.mkdir()
    gb = _power_example(folder, "gb", contracted=True)
    ie = _power_example(folder, "ie", contracted=False)
    _write_json(folder, "ie-trace", [line.trace() for line in ie])
    here = Path(__file__).resolve().parent
    _concession_example(folder, "availability", here / "availability.json")
    _concession_example(
        folder, "throughput", here.parent / "concessions" / "water-service.json"
    )
    _gb_valuation(folder, gb)


if __name__ == "__main__":
    main(Path(argv[1]))
