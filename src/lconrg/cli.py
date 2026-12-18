"""Terminal interface for the LCOE scenario calculator."""

import csv
import json
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import click
import numpy as np
import pandas as pd
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from . import FinancialAssumptions, LCOEResult, PlantSpec, Scenario, __version__
from .case import Case, load_case
from .dated import ONS_CPI_URL, InflationAuditRow, ons_cpi_snapshot
from .scenario import (
    COST_LABELS,
    MAX_YEAR,
    MIN_YEAR,
    MONETARY_INPUTS,
    _effective_rate,
    _price_basis_overrides,
    calculate_lcoe,
    negative_prices,
)

PRICE_LABELS = {
    "fuel_price_gbp_per_mwh": "fuel",
    "carbon_price_gbp_per_tonne": "carbon",
    "co2_transport_storage_gbp_per_tonne": "CO₂ transport and storage",
}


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


def _evaluate(case: Case, name: str, *, audit: bool = False) -> LCOEResult:
    try:
        return calculate_lcoe(
            case.plant, case.scenario, case.financial, include_inflation_audit=audit
        )
    except (ValueError, TypeError, OverflowError) as exc:
        raise click.ClickException(f"{name}: {exc}") from exc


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


@dataclass(frozen=True)
class _Tariff:
    label: str
    rate: float
    rate_basis: str
    comparison_key: tuple[str, str | None] | None = None


def _describe_tariff(result: LCOEResult, financial: FinancialAssumptions) -> _Tariff:
    """Describe the existing calculation without changing any inputs or maths."""
    ledger = result.annual_cashflows
    if (metadata := result.pricing_metadata) is not None:
        if metadata.tariff_basis == "inflation-linked":
            report_date = metadata.reporting_price_date or str(
                metadata.reporting_price_base_year
            )
            return _Tariff(
                f"Inflation-linked break-even (£/net MWh, {report_date} prices)",
                metadata.applied_discount_rate,
                metadata.discount_rate_basis,
                ("inflation-linked", report_date),
            )
        if metadata.valuation_date is not None:
            return _Tariff(
                "Flat nominal break-even (£/net MWh, no uplift)",
                metadata.applied_discount_rate,
                metadata.discount_rate_basis,
                ("flat nominal", None),
            )
    if "price_basis" in ledger:
        return _Tariff(
            "Flat nominal break-even (£/net MWh, no uplift)",
            float(ledger.nominal_discount_rate.iloc[0]),
            "nominal",
            ("flat nominal", None),
        )

    # In the legacy no-inflation path the engine uses prices and rate as
    # supplied. Only describe a real tariff when all contributing inputs agree.
    try:
        overrides = _price_basis_overrides(financial)
        bases = {
            overrides.get(name, financial.price_basis)
            for column, name in MONETARY_INPUTS.items()
            if column in ledger and ledger[column].ne(0).any()
        }
    except (ValueError, TypeError):
        # The legacy calculation doesn't validate inactive inflation settings.
        return _unspecified_tariff(financial)
    year = financial.price_base_year
    if (
        type(year) is int
        and MIN_YEAR <= year <= MAX_YEAR
        and financial.discount_rate_basis == "real"
        and bases <= {"real"}
    ):
        return _Tariff(
            f"Inflation-linked break-even (£/net MWh, {year} prices)",
            financial.discount_rate,
            "real",
            ("inflation-linked", str(year)),
        )
    return _unspecified_tariff(financial)


def _unspecified_tariff(financial: FinancialAssumptions) -> _Tariff:
    return _Tariff(
        "Break-even (£/net MWh, price basis unspecified or inconsistent)",
        financial.discount_rate,
        "as entered; basis unverified",
    )


def _difference(value: float) -> Text:
    style = "red" if value > 0 else "green" if value < 0 else "dim"
    return Text(f"{value:+,.2f}" if round(value, 2) else "0.00", style=style)


def _valuation(case: Case) -> str:
    finance = case.financial
    if finance.dated is not None:
        return str(finance.dated["valuation_date"])
    return f"{finance.base_year:04d}-01-01"


def _show(results: dict[str, LCOEResult], cases: dict[str, Case]) -> None:
    console = Console(highlight=False)
    tariffs = {
        name: _describe_tariff(
            result, _effective_rate(cases[name].plant, cases[name].financial)
        )
        for name, result in results.items()
    }
    base_key = tariffs["Base"].comparison_key
    show_change = (
        "Comparison" in tariffs
        and base_key is not None
        and base_key == tariffs["Comparison"].comparison_key
        and _valuation(cases["Base"]) == _valuation(cases["Comparison"])
    )
    headline = Text()
    for label, result in results.items():
        if headline:
            headline.append("  •  ", style="dim")
        headline.append(f"{label}  ")
        headline.append(f"£{result.lcoe_gbp_per_mwh:,.2f}/net MWh", style="bold cyan")
    if show_change:
        delta = (
            results["Comparison"].lcoe_gbp_per_mwh - results["Base"].lcoe_gbp_per_mwh
        )
        headline.append("  (")
        headline.append_text(_difference(delta))
        headline.append(" £/net MWh)")
    console.print(Panel(headline, title="LCOE Scenario Lab", border_style="cyan"))

    if "Comparison" in tariffs and not show_change:
        console.print(
            "Change not shown: tariff basis, real price year or discount base "
            "year differs or is unverified.",
            style="yellow",
        )
    for label, result in results.items():
        tariff = tariffs[label]
        financial = cases[label].financial
        console.print(f"{label} tariff: {tariff.label}", style="dim")
        console.print(
            f"{label} discount: {tariff.rate:.4%} ({tariff.rate_basis}); "
            f"discount base year {financial.base_year}",
            style="dim",
        )
        _show_input_prices(console, label, result)
        _show_tariff_pair(console, label, result)
        if financial.dated is not None:
            console.print(
                f"{label} valuation date: {_valuation(cases[label])}", style="dim"
            )
    _show_cost_breakdown(console, results, show_change)
    for label, result in results.items():
        ledger = result.annual_cashflows
        energy = ledger.discounted_generation_mwh.sum() / 1000
        console.print(f"{label} discounted generation: {energy:,.1f} GWh", style="dim")
        console.print(
            f"{label} annualised capital + fixed O&M: "
            f"£{result.annualised_fixed_cost_gbp_per_kw_year:,.2f}/kW-year",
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


def _show_tariff_pair(console: Console, label: str, result: LCOEResult) -> None:
    if (tariffs := result.tariffs) is not None:
        console.print(
            f"{label} inflation-linked break-even: "
            f"£{tariffs.inflation_linked_gbp_per_mwh:,.2f}/net MWh "
            f"({tariffs.reporting_price_date} prices)."
        )
        console.print(
            f"{label} flat nominal break-even: "
            f"£{tariffs.flat_nominal_gbp_per_mwh:,.2f}/net MWh (no uplift)."
        )


def _show_input_prices(console: Console, label: str, result: LCOEResult) -> None:
    ledger = result.annual_cashflows
    if (metadata := result.pricing_metadata) is not None:
        console.print(
            f"{label} discount rate source: {metadata.discount_rate_source}",
            style="dim",
        )
        if metadata.year_end is not None:
            console.print(f"{label} year end: {metadata.year_end}", style="dim")
        for name, basis in metadata.input_price_bases.items():
            price_year = metadata.input_price_base_years[name]
            if price_year is not None:
                price_date = (metadata.input_price_base_dates or {}).get(name)
                console.print(
                    f"  {name}: {basis}, {price_date or price_year} prices", style="dim"
                )
            elif basis == "nominal":
                console.print(f"  {name}: nominal, as entered", style="dim")
    elif "price_basis" in ledger:
        console.print(
            f"{label} input price base year: {ledger.price_base_year.iloc[0]}",
            style="dim",
        )


def _show_cost_breakdown(
    console: Console, results: dict[str, LCOEResult], show_change: bool
) -> None:
    base = results["Base"]
    comparison = results.get("Comparison")
    table = Table(title="Cost breakdown (£/net MWh)", header_style="bold cyan")
    table.add_column("Component")
    table.add_column("Base", justify="right")
    if comparison:
        table.add_column("Comparison", justify="right")
        if show_change:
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
                *([_difference(alternative - amount)] if show_change else []),
            )
        else:
            blocks = round(16 * abs(amount) / largest) if largest else 0
            table.add_row(label, f"{amount:,.2f}", "━" * blocks)
    console.print(table)


def _write_inflation_audit(path: Path, results: dict[str, LCOEResult]) -> None:
    names = ["case", *(field.name for field in fields(InflationAuditRow))]
    try:
        with path.open("x", encoding="utf-8", newline="") as output:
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
    except OSError as exc:
        raise click.ClickException(
            f"Could not write inflation audit to {path}: {exc.strerror}."
        ) from exc


def _report(
    base: Case,
    comparison: Case | None,
    csv_path: Path | None,
    as_json: bool,
    *,
    audit_path: Path | None = None,
) -> None:
    if audit_path is not None and csv_path is not None:
        if audit_path.resolve() == csv_path.resolve():
            raise click.ClickException(
                "Use distinct cashflow and inflation audit paths."
            )
    cases = {"Base": base}
    if comparison is not None:
        cases["Comparison"] = comparison
    results = {
        label: _evaluate(
            case,
            "Base case" if label == "Base" else label,
            audit=audit_path is not None,
        )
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
    if audit_path is not None:
        _write_inflation_audit(audit_path, results)
        if not as_json:
            click.echo(f"Inflation audit saved to {audit_path}", err=True)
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
    example_case = _example()
    base = replace(
        example_case,
        financial=replace(
            example_case.financial, price_base_year=2029, discount_rate_basis="real"
        ),
    )
    comparison = replace(
        base, scenario=replace(base.scenario, fuel_price_gbp_per_mwh=fuel_price)
    )
    _report(base, comparison, None, False)


@main.command("uk-cpi")
@click.option("--from-file", type=click.Path(exists=True, path_type=Path))
def uk_cpi(from_file: Path | None) -> None:
    """Export a pin-able monthly ONS D7BT snapshot from ONS or a saved response."""
    try:
        if from_file is not None:
            payload = json.loads(from_file.read_bytes())
        else:
            with urlopen(ONS_CPI_URL, timeout=15) as response:  # noqa: S310
                raw = response.read(4 * 1024 * 1024 + 1)
            if len(raw) > 4 * 1024 * 1024:
                raise ValueError("Unexpectedly large CPI response.")
            payload = json.loads(raw)
        click.echo(json.dumps(ons_cpi_snapshot(payload), indent=2, allow_nan=False))
    except (OSError, URLError, ValueError) as exc:
        raise click.ClickException(f"Could not load UK CPI: {exc}") from exc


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
@click.option(
    "--inflation-audit-csv",
    "audit_path",
    type=click.Path(dir_okay=False, path_type=Path),
    help="Save dated cost-line CPI factors to a new file.",
)
def run(
    case: Path,
    compare: Path | None,
    csv_path: Path | None,
    as_json: bool,
    audit_path: Path | None,
) -> None:
    """Calculate LCOE from a saved JSON CASE.

    Set scenario.market_data_csv in the case to load a shared forecast.
    Relative paths are resolved against the JSON file's directory.
    """
    try:
        base = load_case(case)
        comparison = load_case(compare) if compare else None
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    _report(base, comparison, csv_path, as_json, audit_path=audit_path)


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
        if (
            not MIN_YEAR <= year <= MAX_YEAR
            or not np.isfinite(amount_gbp)
            or amount_gbp < 0
        ):
            raise click.BadParameter(
                f"Use a year from {MIN_YEAR} to {MAX_YEAR} and a finite, "
                "nonnegative amount in £m: "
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
        type=click.IntRange(MIN_YEAR, MAX_YEAR),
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
        "Discount base year",
        default=start - 1,
        type=click.IntRange(MIN_YEAR, MAX_YEAR),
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
