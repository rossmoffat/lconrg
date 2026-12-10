"""Terminal interface for the LCOE scenario calculator."""

import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import click
import numpy as np
import pandas as pd
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from . import FinancialAssumptions, LCOEResult, PlantSpec, Scenario, __version__
from .scenario import calculate_lcoe, negative_prices

COST_LABELS = {
    "capital_gbp": "Capital",
    "fixed_opex_gbp": "Fixed O&M",
    "variable_opex_gbp": "Variable O&M",
    "fuel_gbp": "Fuel",
    "carbon_emissions_gbp": "Carbon emissions",
    "major_maintenance_gbp": "Major maintenance",
    "decommissioning_gbp": "Decommissioning",
    "residual_value_gbp": "Residual value",
    "carbon_transport_storage_gbp": "CO₂ transport & storage",
}
PRICE_LABELS = {
    "fuel_price_gbp_per_mwh": "fuel",
    "carbon_price_gbp_per_tonne": "carbon",
    "co2_transport_storage_gbp_per_tonne": "CO₂ transport and storage",
}


@dataclass(frozen=True)
class Case:
    """Inputs for a reproducible CLI calculation."""

    plant: PlantSpec
    scenario: Scenario
    financial: FinancialAssumptions


def _example() -> Case:
    return Case(
        PlantSpec(
            capacity_mw=700,
            efficiency=0.55,
            start_year=2030,
            lifetime_years=25,
            availability=0.91,
            capital_cost_gbp={2028: 200_000_000, 2029: 280_000_000},
            fixed_opex_gbp=12_000_000,
            variable_opex_gbp_per_mwh=0.5,
            fuel_carbon_intensity_t_per_mwh=0.185,
        ),
        Scenario(
            load_factor=0.60,
            fuel_price_gbp_per_mwh=24,
            carbon_price_gbp_per_tonne=65,
            co2_transport_storage_gbp_per_tonne=10,
        ),
        FinancialAssumptions(base_year=2029, discount_rate=0.08),
    )


def _unique_json_keys(pairs: Iterable[tuple[str, Any]]) -> dict[str, Any]:
    values = {}
    for key, value in pairs:
        if key in values:
            raise ValueError(f"Repeated JSON key: {key!r}.")
        values[key] = value
    return values


def _read_case(path: Path) -> Case:
    try:
        data = json.loads(
            path.read_text(encoding="utf-8"), object_pairs_hook=_unique_json_keys
        )
        if not isinstance(data, dict) or set(data) != {
            "plant",
            "scenario",
            "financial",
        }:
            raise ValueError("Expected plant, scenario and financial sections.")
        for section_name, section in data.items():
            if not isinstance(section, dict):
                raise ValueError("Each section must be a JSON object.")
            for field, value in section.items():
                if section_name != "financial" and isinstance(value, dict):
                    years = {}
                    for key, item in value.items():
                        year = int(key)
                        if year in years:
                            raise ValueError(
                                f"{field} has more than one value for {year}."
                            )
                        years[year] = item
                    section[field] = years
        plant = PlantSpec(**data["plant"])
        if not isinstance(plant.capital_cost_gbp, dict):
            raise ValueError("capital_cost_gbp must map years to amounts.")
        return Case(
            plant,
            Scenario(**data["scenario"]),
            FinancialAssumptions(**data["financial"]),
        )
    except (OSError, ValueError, TypeError) as exc:
        raise click.ClickException(f"{path}: {exc}") from exc


def _evaluate(case: Case, name: str) -> LCOEResult:
    try:
        return calculate_lcoe(case.plant, case.scenario, case.financial)
    except (ValueError, TypeError, OverflowError) as exc:
        raise click.ClickException(f"{name}: {exc}") from exc


def _summary(result: LCOEResult) -> dict:
    return {
        "lcoe_gbp_per_mwh": result.lcoe_gbp_per_mwh,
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
        "annualized_fixed_cost_gbp_per_kw_year": (
            result.annualized_fixed_cost_gbp_per_kw_year
        ),
        "cost_breakdown_gbp_per_mwh": result.cost_breakdown_gbp_per_mwh.to_dict(),
    }


def _difference(value: float) -> Text:
    style = "red" if value > 0 else "green" if value < 0 else "dim"
    return Text(f"{value:+,.2f}" if round(value, 2) else "0.00", style=style)


def _show(results: dict[str, LCOEResult], cases: dict[str, Case]) -> None:
    console = Console(highlight=False)
    base = results["Base"]
    comparison = results.get("Comparison")
    headline = Text()
    for label, result in results.items():
        if headline:
            headline.append("  •  ", style="dim")
        headline.append(f"{label}  ")
        headline.append(f"£{result.lcoe_gbp_per_mwh:,.2f}/MWh", style="bold cyan")
    if comparison:
        delta = comparison.lcoe_gbp_per_mwh - base.lcoe_gbp_per_mwh
        headline.append("  (")
        headline.append_text(_difference(delta))
        headline.append(" £/MWh)")
    console.print(Panel(headline, title="LCOE Scenario Lab", border_style="cyan"))

    table = Table(title="Cost breakdown (£/MWh)", header_style="bold cyan")
    table.add_column("Component")
    table.add_column("Base", justify="right")
    if comparison:
        table.add_column("Comparison", justify="right")
        table.add_column("Change", justify="right")
    else:
        table.add_column("Magnitude", style="cyan")
    largest = base.cost_breakdown_gbp_per_mwh.abs().max()
    components = dict.fromkeys(
        key
        for result in results.values()
        for key in result.cost_breakdown_gbp_per_mwh.index
    )
    for key in components:
        label = COST_LABELS[key]
        amount = base.cost_breakdown_gbp_per_mwh.get(key, 0.0)
        if comparison:
            alternative = comparison.cost_breakdown_gbp_per_mwh.get(key, 0.0)
            table.add_row(
                label,
                f"{amount:,.2f}",
                f"{alternative:,.2f}",
                _difference(alternative - amount),
            )
        else:
            blocks = round(16 * abs(amount) / largest) if largest else 0
            table.add_row(label, f"{amount:,.2f}", "━" * blocks)
    console.print(table)
    for label, result in results.items():
        ledger = result.annual_cashflows
        if "price_basis" in ledger:
            console.print(
                f"{label} tariff: flat nominal · price base year "
                f"{ledger.price_base_year.iloc[0]}",
                style="dim",
            )
        energy = ledger.discounted_generation_mwh.sum() / 1000
        console.print(f"{label} discounted generation: {energy:,.1f} GWh", style="dim")
        console.print(
            f"{label} annualised capital + fixed O&M: "
            f"£{result.annualized_fixed_cost_gbp_per_kw_year:,.2f}/kW-year",
            style="dim",
        )
        negative = negative_prices(cases[label].scenario)
        if negative:
            names = ", ".join(PRICE_LABELS[name] for name in negative)
            console.print(
                f"{label} note: negative {names} prices are included as entered "
                "and reduce the LCOE.",
                style="dim",
            )


def _report(
    base: Case, comparison: Case | None, csv_path: Path | None, as_json: bool
) -> None:
    cases = {"Base": base}
    if comparison is not None:
        cases["Comparison"] = comparison
    results = {
        label: _evaluate(case, "Base case" if label == "Base" else label)
        for label, case in cases.items()
    }
    if csv_path is not None:
        ledgers = {
            label: result.annual_cashflows.join(result.annual_lcoe_gbp_per_mwh)
            for label, result in results.items()
        }
        try:
            with csv_path.open("x", encoding="utf-8", newline="") as output:
                with np.errstate(invalid="ignore"):
                    pd.concat(ledgers, names=["case"]).to_csv(output)
        except OSError as exc:
            raise click.ClickException(
                f"Could not write {csv_path}: {exc.strerror}."
            ) from exc
        if not as_json:
            click.echo(f"Cashflows saved to {csv_path}", err=True)
    if as_json:
        click.echo(
            json.dumps(
                {name: _summary(result) for name, result in results.items()},
                allow_nan=False,
            )
        )
    else:
        _show(results, cases)


@click.group(
    context_settings={"help_option_names": ["-h", "--help"]},
    invoke_without_command=True,
)
@click.version_option(version=__version__)
@click.pass_context
def main(context: click.Context) -> None:
    """Explore, compare and export levelised energy costs.

    Start with "lconrg demo", or use "lconrg wizard" to enter your own case.
    """
    if context.invoked_subcommand is None:
        click.echo(context.get_help())


@main.command()
@click.option(
    "--fuel-price",
    type=float,
    default=40.0,
    show_default=True,
    help="Comparison fuel price (£/MWh HHV).",
)
def demo(fuel_price: float) -> None:
    """Compare two ready-to-run cases."""
    base = _example()
    comparison = replace(
        base, scenario=replace(base.scenario, fuel_price_gbp_per_mwh=fuel_price)
    )
    _report(base, comparison, None, False)


@main.command()
def example() -> None:
    """Print an editable example case as JSON."""
    click.echo(json.dumps(asdict(_example()), indent=2))


@main.command()
@click.argument("case", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--compare",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Compare a second JSON case.",
)
@click.option(
    "--csv",
    "csv_path",
    type=click.Path(dir_okay=False, path_type=Path),
    help="Save annual cashflows to a new file.",
)
@click.option(
    "--json", "as_json", is_flag=True, help="Print the results as JSON for scripts."
)
def run(case: Path, compare: Path | None, csv_path: Path | None, as_json: bool) -> None:
    """Calculate LCOE from a saved JSON CASE."""
    _report(
        _read_case(case), _read_case(compare) if compare else None, csv_path, as_json
    )


def _capital_schedule(value: str) -> dict[int, float]:
    """Parse a sparse schedule in millions of pounds and return GBP."""
    if value.strip().lower() == "none":
        return {}
    schedule = {}
    for entry in value.split(","):
        try:
            year_text, amount_text = entry.split("=")
            year, amount_gbp = int(year_text), float(amount_text) * 1_000_000
        except ValueError as exc:
            raise click.BadParameter(
                "Enter YEAR=AMOUNT pairs, for example 2027=100, 2029=250."
            ) from exc
        if not 1 <= year <= 9999 or not np.isfinite(amount_gbp) or amount_gbp < 0:
            raise click.BadParameter(
                "Use a valid year and a finite, nonnegative amount in £m: "
                f"{entry.strip()}."
            )
        if year in schedule:
            raise click.BadParameter(f"Enter only one amount for {year}.")
        schedule[year] = amount_gbp
    return schedule


@main.command()
@click.option(
    "--csv",
    "csv_path",
    type=click.Path(dir_okay=False, path_type=Path),
    help="Save annual cashflows to a new file.",
)
@click.option(
    "--major-maintenance",
    default="none",
    help="Optional overhaul schedule as YEAR=AMOUNT pairs in £m.",
)
@click.option(
    "--decommissioning",
    default="none",
    help="Optional decommissioning schedule as YEAR=AMOUNT pairs in £m.",
)
@click.option(
    "--residual-value",
    default="none",
    help="Optional residual-value credits as YEAR=AMOUNT pairs in £m.",
)
def wizard(
    csv_path: Path | None,
    major_maintenance: str,
    decommissioning: str,
    residual_value: str,
) -> None:
    """Build a case interactively with sensible defaults."""
    Console().print(
        Panel(
            "Press Enter to keep a default. Ctrl+C exits.",
            title="Build a case",
            border_style="cyan",
        )
    )
    maintenance_gbp = _capital_schedule(major_maintenance)
    decommissioning_gbp = _capital_schedule(decommissioning)
    residual_value_gbp = _capital_schedule(residual_value)
    defaults = _example()
    click.secho("Plant and costs", fg="cyan", bold=True)
    capacity = click.prompt(
        "Net capacity (MW)",
        default=defaults.plant.capacity_mw,
        type=click.FloatRange(min=0, min_open=True),
    )
    efficiency = click.prompt(
        "HHV efficiency (%)", default=55.0, type=click.FloatRange(0, 100, min_open=True)
    )
    start = click.prompt(
        "First operating year",
        default=defaults.plant.start_year,
        type=click.IntRange(1800, 2500),
    )
    lifetime = click.prompt(
        "Operating life (years)",
        default=defaults.plant.lifetime_years,
        type=click.IntRange(1, 100),
    )
    availability = click.prompt(
        "Availability (%)", default=91.0, type=click.FloatRange(0, 100, min_open=True)
    )
    click.echo(
        "Enter YEAR=AMOUNT pairs separated by commas, or 'none' for no capital spend."
    )
    capital = click.prompt(
        "Capital schedule (£m)",
        default=f"{start - 2}=200, {start - 1}=280",
        value_proc=_capital_schedule,
    )
    fixed = click.prompt(
        "Fixed O&M (£m/year)", default=12.0, type=click.FloatRange(min=0)
    )
    variable = click.prompt(
        "Variable O&M (£/MWh generated)", default=0.5, type=click.FloatRange(min=0)
    )
    intensity = click.prompt(
        "Fuel carbon intensity (tCO₂/MWh HHV)",
        default=0.185,
        type=click.FloatRange(min=0),
    )
    capture = click.prompt(
        "Carbon capture (%)", default=0.0, type=click.FloatRange(0, 100)
    )
    click.secho("\nOperating assumptions", fg="cyan", bold=True)
    click.echo(
        "Load factor is the share of available hours spent generating at rated output."
    )
    load = click.prompt(
        "Load factor (%)", default=60.0, type=click.FloatRange(0, 100, min_open=True)
    )
    fuel_price = click.prompt("Fuel price (£/MWh HHV)", default=24.0)
    carbon_price = click.prompt("Carbon price (£/tCO₂)", default=65.0)
    storage = click.prompt(
        "CO₂ transport and storage (£/tCO₂)",
        default=10.0,
        type=float,
    )
    hours = click.prompt("Hours per year", default=8760, type=click.IntRange(1, 8784))
    click.secho("\nFinancing", fg="cyan", bold=True)
    base_year = click.prompt(
        "Discount base year", default=start - 1, type=click.IntRange(1, 9999)
    )
    discount = click.prompt(
        "Discount rate (%)", default=8.0, type=click.FloatRange(min=-100, min_open=True)
    )
    base = Case(
        PlantSpec(
            capacity,
            efficiency / 100,
            start,
            lifetime,
            availability=availability / 100,
            capital_cost_gbp=capital,
            fixed_opex_gbp=fixed * 1_000_000,
            variable_opex_gbp_per_mwh=variable,
            fuel_carbon_intensity_t_per_mwh=intensity,
            carbon_capture_rate=capture / 100,
            major_maintenance_gbp=maintenance_gbp,
            decommissioning_gbp=decommissioning_gbp,
            residual_value_gbp=residual_value_gbp,
        ),
        Scenario(
            load_factor=load / 100,
            fuel_price_gbp_per_mwh=fuel_price,
            carbon_price_gbp_per_tonne=carbon_price,
            co2_transport_storage_gbp_per_tonne=storage,
            hours_in_year=hours,
        ),
        FinancialAssumptions(base_year, discount / 100),
    )
    comparison = None
    if click.confirm("Compare a different fuel price?"):
        price = click.prompt("Comparison fuel price (£/MWh HHV)", default=40.0)
        comparison = replace(
            base, scenario=replace(base.scenario, fuel_price_gbp_per_mwh=price)
        )
    _report(base, comparison, csv_path, False)
