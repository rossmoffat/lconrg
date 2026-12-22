"""Encode calculated results without filesystem or terminal dependencies."""

import csv
import json
from dataclasses import asdict, fields
from typing import IO

import numpy as np
import pandas as pd

from .dated import InflationAuditRow
from .portfolio import PortfolioResult
from .scenario import _LEDGER_MONETARY_INPUTS, LCOEResult, calendar_year


def _summary(result: LCOEResult) -> dict:
    return {
        "lcoe_gbp_per_mwh": result.lcoe_gbp_per_mwh,
        **(
            {
                "market_price_bases": {
                    name: asdict(basis)
                    for name, basis in result.market_price_bases.items()
                }
            }
            if result.market_price_bases
            else {}
        ),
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
    if not ledgers:
        csv.writer(output).writerow(["case", "year", "annual_lcoe_gbp_per_mwh"])
        return
    with np.errstate(invalid="ignore"):
        pd.concat(ledgers, names=["case"]).to_csv(output)


def write_inflation_audit(
    output: IO[str],
    results: dict[str, LCOEResult],
    *,
    additional_rows: dict[str, tuple[InflationAuditRow, ...]] | None = None,
) -> None:
    names = ["case", *(field.name for field in fields(InflationAuditRow))]
    explain_market = any(result.market_price_bases for result in results.values())
    if explain_market:
        names.append("market_price_bases")
    writer = csv.DictWriter(output, fieldnames=names)
    writer.writeheader()
    audits = {name: result.inflation_audit for name, result in results.items()} | (
        additional_rows or {}
    )
    for name, rows in audits.items():
        result = results.get(name)
        for row in rows:
            values = asdict(row)
            values["cost_lines"] = "; ".join(row.cost_lines)
            values["actuals_vintage"] = _csv_text(row.actuals_vintage)
            if explain_market and result is not None:
                bases = {
                    field: asdict(result.market_price_bases[field])
                    for column in row.cost_lines
                    if (field := _LEDGER_MONETARY_INPUTS[column])
                    in result.market_price_bases
                }
                if bases:
                    values["market_price_bases"] = json.dumps(bases, allow_nan=False)
            writer.writerow({"case": name, **values})


def portfolio_json(results: dict[str, PortfolioResult]) -> str:
    """Add input provenance and effective finance to each single-case summary."""
    summaries = {}
    for name, member in results.items():
        entry = member.entry
        profile = entry.market_profile
        case = entry.case
        summaries[name] = {
            **(
                _summary(member.result)
                if member.result is not None
                else {"lcoe_gbp_per_mwh": None, "lcoe_status": member.lcoe_status}
            ),
            "finance": asdict(member.finance) if member.finance is not None else None,
            "provenance": {
                "case_file": entry.case_file,
                "hurdle_source": member.hurdle_source,
                "financial_sources": entry.financial_sources,
                "scenario_sources": entry.scenario_sources,
                "market": entry.market,
                "market_data_csv": profile.source_name if profile else None,
                "market_price_basis": profile.price_basis if profile else None,
                "market_price_base_year": profile.price_base_year if profile else None,
                "market_price_base_date": profile.price_base_date if profile else None,
                "start_year": case.plant.start_year if case is not None else None,
                "lifetime_years": case.plant.lifetime_years
                if case is not None
                else None,
                "load_factor": case.scenario.load_factor if case is not None else None,
            },
        }
        project = entry.dcf_project
        shared = entry.shared_annual_costs
        if shared is not None and project is not None:
            summaries[name]["provenance"]["shared_annual_costs"] = {
                "currency": "GBP",
                "cash_flow_basis": project.cash_flow_basis,
                "real_price_base_year": shared.dcf_real_price_base_year,
                "dcf_currency": project.currency,
                "fx_source": shared.fx_source,
            }
        if member.receipts is not None:
            summaries[name]["receipts"] = member.receipts
        if member.dcf is not None and project is not None:
            summaries[name]["dcf"] = {
                "currency": member.dcf.currency,
                "base_year": calendar_year(project.base_year),
                "discount_rate": float(project.discount_rate),
                "npv": member.dcf.npv,
            }
            if member.dcf.valuation_date is not None:
                summaries[name]["dcf"]["valuation_date"] = member.dcf.valuation_date
            if member.dcf.reporting_price_date is not None:
                summaries[name]["dcf"]["reporting_price_date"] = (
                    member.dcf.reporting_price_date
                )
            if project.cash_flow_basis is not None:
                summaries[name]["dcf"].update(
                    cash_flow_basis=project.cash_flow_basis,
                    discount_rate_basis=project.discount_rate_basis,
                    discount_rate_source=member.dcf_discount_rate_source,
                )
    return json.dumps(summaries, allow_nan=False)


def _csv_text(value: str | None) -> str | None:
    if value and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def write_dcf_cashflows(output: IO[str], results: dict[str, PortfolioResult]) -> None:
    ledgers = {}
    for name, member in results.items():
        if member.dcf is not None:
            ledger = member.dcf.annual_cashflows.assign(currency=member.dcf.currency)
            if member.dcf.reporting_price_date is not None:
                for column in ("cpi_actuals_vintage", "discount_rate_source"):
                    ledger[column] = ledger[column].map(_csv_text)
            ledgers[name] = ledger
    pd.concat(ledgers, names=["case"]).to_csv(output)
