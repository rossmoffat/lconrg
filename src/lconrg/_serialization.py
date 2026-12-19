"""Encode calculated results without filesystem or terminal dependencies."""

import csv
import json
from dataclasses import asdict, fields
from typing import IO

import numpy as np
import pandas as pd

from .dated import InflationAuditRow
from .scenario import LCOEResult


def _summary(result: LCOEResult) -> dict:
    return {
        "lcoe_gbp_per_mwh": result.lcoe_gbp_per_mwh,
        **({"tariffs": asdict(result.tariffs)} if result.tariffs is not None else {}),
        **(
            {"pricing_metadata": asdict(result.pricing_metadata)}
            if result.pricing_metadata is not None
            else {}
        ),
        **(
            {
                "tariff_basis": "flat nominal",
                "price_base_year": int(result.annual_cashflows.price_base_year.iloc[0]),
                "nominal_discount_rate": float(
                    result.annual_cashflows.nominal_discount_rate.iloc[0]
                ),
            }
            if "price_basis" in result.annual_cashflows
            else {}
        ),
        "discounted_generation_mwh": float(
            result.annual_cashflows.discounted_generation_mwh.sum()
        ),
        "annualised_fixed_cost_gbp_per_kw_year": (
            result.annualised_fixed_cost_gbp_per_kw_year
        ),
        "cost_breakdown_gbp_per_mwh": result.cost_breakdown_gbp_per_mwh.to_dict(),
    }


def summary_json(results: dict[str, LCOEResult]) -> str:
    return json.dumps(
        {name: _summary(result) for name, result in results.items()}, allow_nan=False
    )


def write_cashflows(output: IO[str], results: dict[str, LCOEResult]) -> None:
    ledgers = {
        label: result.annual_cashflows.join(result.annual_lcoe_gbp_per_mwh)
        for label, result in results.items()
    }
    with np.errstate(invalid="ignore"):
        pd.concat(ledgers, names=["case"]).to_csv(output)


def write_inflation_audit(output: IO[str], results: dict[str, LCOEResult]) -> None:
    names = ["case", *(field.name for field in fields(InflationAuditRow))]
    writer = csv.DictWriter(output, fieldnames=names)
    writer.writeheader()
    for name, result in results.items():
        for row in result.inflation_audit:
            values = asdict(row)
            values["cost_lines"] = "; ".join(row.cost_lines)
            vintage = row.actuals_vintage
            if vintage and vintage.lstrip().startswith(("=", "+", "-", "@")):
                values["actuals_vintage"] = "'" + vintage
            writer.writerow({"case": name, **values})
