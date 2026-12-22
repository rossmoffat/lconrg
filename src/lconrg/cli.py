"""Terminal interface for the LCOE scenario calculator."""

import json
from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path
from typing import IO
from urllib.error import URLError
from urllib.request import urlopen

import click
import numpy as np
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from . import FinancialAssumptions, LCOEResult, PlantSpec, Scenario, __version__
from ._concession_json import settle_concession_json
from ._export_files import _publish_exports
from ._power_json import settle_power_json
from ._schedule_json import settle_schedule_json
from ._serialization import (
    portfolio_json,
    summary_json,
    write_cashflows,
    write_dcf_cashflows,
    write_inflation_audit,
)
from .case import Case, load_case
from .comparison import ComparisonDecision, compare_results
from .dated import ONS_CPI_URL, ons_cpi_snapshot
from .measures import DatedCapacityQuote, ProjectMeasure, calculate_measure
from .portfolio import PortfolioEntry, PortfolioResult, calculate_portfolio
from .refresh import ComparisonOptions, ComparisonResult, compare_measures
from .replay import (
    MeasureRequest,
    capture_comparison_replay,
    capture_replay,
    load_replay,
)
from .reporting import FinanceDescription, describe_finance
from .review import capture_review, replay_review
from .scenario import (
    COST_LABELS,
    MAX_YEAR,
    MIN_YEAR,
    MarketPriceBasis,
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


def _describe_tariff(finance: FinanceDescription) -> str:
    if finance.basis == "inflation-linked":
        return (
            "Inflation-linked break-even "
            f"(£/net MWh, {finance.reporting_period} prices)"
        )
    if finance.basis == "flat nominal":
        return "Flat nominal break-even (£/net MWh, no uplift)"
    return "Break-even (£/net MWh, price basis unspecified or inconsistent)"


_COMPARISON_MESSAGES = {
    "unknown_basis": "price basis is unspecified or inconsistent",
    "tariff_basis_mismatch": "tariff bases differ",
    "reporting_period_mismatch": "reporting price periods differ",
    "valuation_date_mismatch": "valuation dates differ",
    "discount_rate_difference": "discount rates differ",
    "discount_basis_difference": "discount rate bases differ",
    "discount_source_difference": "discount rate sources differ",
}


def _difference(value: float) -> Text:
    style = "red" if value > 0 else "green" if value < 0 else "dim"
    return Text(f"{value:+,.2f}" if round(value, 2) else "0.00", style=style)


def _show_decision(console: Console, decision: ComparisonDecision) -> None:
    if decision.common_hurdle:
        console.print("Common-rate benchmark: matching portfolio hurdles.", style="dim")
    for prefix, codes in (
        ("Change not shown", decision.reasons),
        ("Comparison note", decision.warnings),
    ):
        if codes:
            messages = "; ".join(_COMPARISON_MESSAGES[code] for code in codes)
            console.print(f"{prefix}: {messages}.", style="yellow")


def _show(results: dict[str, LCOEResult], cases: dict[str, Case]) -> None:
    console = Console(highlight=False)
    descriptions = {
        name: describe_finance(cases[name], result) for name, result in results.items()
    }
    decision = (
        compare_results(
            cases["Base"], results["Base"], cases["Comparison"], results["Comparison"]
        )
        if "Comparison" in cases
        else None
    )
    show_change = decision is not None and decision.comparable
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

    if decision is not None:
        _show_decision(console, decision)
    for label, result in results.items():
        _show_finance(
            console, label, result, cases[label].financial, descriptions[label]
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


def _show_finance(
    console: Console,
    label: str,
    result: LCOEResult,
    financial: FinancialAssumptions,
    finance: FinanceDescription,
) -> None:
    rate = finance.rate
    basis = finance.rate_basis
    if finance.basis == "flat nominal" and finance.nominal_equivalent is not None:
        rate, basis = finance.nominal_equivalent, "nominal"
    elif finance.basis is None:
        basis = "as entered; basis unverified"
    console.print(f"{label} tariff: {_describe_tariff(finance)}", style="dim")
    console.print(
        f"{label} discount: {rate:.4%} ({basis}); "
        f"discount base year {financial.base_year}",
        style="dim",
    )
    if finance.nominal_equivalent is not None:
        console.print(
            f"{label} supplied hurdle: {finance.rate:.4%} real ({finance.rate_source})",
            style="dim",
        )
    _show_input_prices(console, label, result)
    _show_tariff_pair(console, label, result)
    if financial.dated is not None:
        console.print(f"{label} valuation date: {finance.valuation_date}", style="dim")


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


_MARKET_PRICE_REASONS = {
    "explicit_month": "explicit price_base_date",
    "year_to_december": "December fallback from price_base_year",
    "explicit_year": "explicit price_base_year",
    "inherited_default": "inherited financial price base",
    "nominal_no_uplift": "already nominal, no CPI uplift",
    "as_entered": "no price base specified",
}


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
            if name in result.market_price_bases:
                continue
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

    _show_market_prices(console, label, result)


def _show_market_prices(console: Console, label: str, result: LCOEResult) -> None:
    for name, basis in result.market_price_bases.items():
        price = _describe_market_basis(basis)
        console.print(Text(f"{label} {PRICE_LABELS[name]}: {price}"), style="dim")


def _describe_market_basis(basis_info: MarketPriceBasis) -> str:
    source = "market CSV" if basis_info.source == "market_csv" else "inline"
    details = [_MARKET_PRICE_REASONS[basis_info.reason]]
    if basis_info.ignored_legacy_years:
        years = ", ".join(map(str, basis_info.ignored_legacy_years))
        details.append(f"price_base_date took precedence over price_base_year {years}")
    if basis_info.ignored_invalid_legacy_year:
        details.append(
            "price_base_date took precedence over an unrecognised price_base_year"
        )
    if basis_info.base_cpi_source:
        details.append(f"base CPI: {basis_info.base_cpi_source.replace('_', ' ')}")
    period = basis_info.price_base_month or basis_info.price_base_year
    convention = f"{basis_info.basis} {period} GBP" if period else basis_info.basis
    return f"{convention}, {source} ({', '.join(details)})"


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


def _validate_export_paths(
    targets: list[Path], *, replay_snapshot: bool, dcf_export: bool = False
) -> None:
    try:
        if len({p.resolve() for p in targets}) != len(targets):
            message = (
                "Use distinct paths for the replay manifest and CSV exports."
                if replay_snapshot
                else "Use distinct cashflow and inflation audit paths."
            )
            raise click.ClickException(
                "Use distinct export paths." if dcf_export else message
            )
        for path in targets:
            if not path.parent.is_dir():
                raise click.ClickException(f"Missing output directory: {path.parent}")
            if path.exists() or path.is_symlink():
                raise click.ClickException(
                    f"Output already exists: {path} (File exists)"
                )
    except (OSError, RuntimeError) as exc:
        raise click.ClickException(f"Could not resolve export paths: {exc}") from exc


def _exports(
    csv_path: Path | None,
    audit_path: Path | None,
    snapshot: tuple[Path, str] | None = None,
    *,
    dcf_path: Path | None = None,
) -> dict[Path, Callable[[IO[str], dict[str, LCOEResult]], None]]:
    targets = [path for path in (csv_path, audit_path, dcf_path) if path is not None]
    if snapshot is not None:
        targets.append(snapshot[0])
    _validate_export_paths(
        targets, replay_snapshot=snapshot is not None, dcf_export=dcf_path is not None
    )
    exports: dict[Path, Callable[[IO[str], dict[str, LCOEResult]], None]] = {}
    if csv_path is not None:
        exports[csv_path] = write_cashflows
    if audit_path is not None:
        exports[audit_path] = write_inflation_audit
    if snapshot is not None:
        path, manifest = snapshot

        def write_manifest(output: IO[str], _results: dict[str, LCOEResult]) -> None:
            output.write(manifest)

        exports[path] = write_manifest
    return exports


def _report(
    base: Case,
    comparison: Case | None,
    csv_path: Path | None,
    as_json: bool,
    *,
    audit_path: Path | None = None,
    snapshot: tuple[Path, str] | None = None,
    recorded_audit: bool = False,
) -> None:
    exports = _exports(csv_path, audit_path, snapshot)
    cases = {"Base": base}
    if comparison is not None:
        cases["Comparison"] = comparison
    results = {
        label: _evaluate(
            case,
            "Base case" if label == "Base" else label,
            audit=recorded_audit or audit_path is not None,
        )
        for label, case in cases.items()
    }
    try:
        json_output = summary_json(results) if as_json else None
        _publish_exports(exports, results)
    except (OSError, ValueError, TypeError) as exc:
        raise click.ClickException(f"Could not publish exports: {exc}") from exc
    if json_output is not None:
        click.echo(json_output)
    else:
        if csv_path is not None:
            click.echo(f"Cashflows saved to {csv_path}", err=True)
        if audit_path is not None:
            click.echo(f"Inflation audit saved to {audit_path}", err=True)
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


@main.command("settle-power")
@click.argument("request", type=click.Path(exists=True, dir_okay=False, path_type=Path))
def settle_power(request: Path) -> None:
    """Settle metered PPAs, CfDs and merchant sales from a JSON request."""
    try:
        result = settle_power_json(request.read_bytes())
        click.echo(
            json.dumps(
                asdict(result), default=lambda value: value.isoformat(), allow_nan=False
            )
        )
    except (OSError, ValueError, TypeError) as exc:
        raise click.ClickException(f"Could not settle power: {exc}") from exc


@main.command("settle-schedule")
@click.argument("request", type=click.Path(exists=True, dir_okay=False, path_type=Path))
def settle_schedule(request: Path) -> None:
    """Reconcile external generation and storage schedules from a JSON request."""
    try:
        result = settle_schedule_json(request.read_bytes())
        click.echo(
            json.dumps(
                asdict(result), default=lambda value: value.isoformat(), allow_nan=False
            )
        )
    except (OSError, ValueError, TypeError) as exc:
        raise click.ClickException(f"Could not settle schedule: {exc}") from exc


@main.command("settle-concession")
@click.argument("request", type=click.Path(exists=True, dir_okay=False, path_type=Path))
def settle_concession(request: Path) -> None:
    """Settle capacity and delivered service from a concession JSON request."""
    try:
        result = settle_concession_json(request.read_bytes())
        click.echo(
            json.dumps(
                asdict(result), default=lambda value: value.isoformat(), allow_nan=False
            )
        )
    except (OSError, ValueError, TypeError) as exc:
        raise click.ClickException(f"Could not settle concession: {exc}") from exc


@main.command("review")
@click.argument("request", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--snapshot",
    type=click.Path(dir_okay=False, path_type=Path),
    help="Save the plan, any results and exact inputs for offline replay.",
)
@click.option(
    "--replay",
    "offline",
    is_flag=True,
    help="Read a saved review snapshot instead of live inputs.",
)
@click.option("--execute", is_flag=True, help="Calculate the applicable measures.")
def review_preview(
    request: Path, snapshot: Path | None, offline: bool, execute: bool
) -> None:
    """Preview, execute or replay independent plant runs."""
    if offline and execute:
        raise click.UsageError("--execute cannot be combined with --replay.")
    if offline and snapshot is not None:
        raise click.UsageError("--snapshot cannot be combined with --replay.")
    try:
        if offline:
            plan = replay_review(request)
        else:
            captured = capture_review(request, execute=execute)
            plan = captured["execution" if execute else "plan"]
            if snapshot is not None:

                def write(output: IO[str], document: dict) -> None:
                    json.dump(
                        document, output, indent=2, sort_keys=True, allow_nan=False
                    )
                    output.write("\n")

                _publish_exports({snapshot: write}, captured)
        click.echo(json.dumps(plan, indent=2, sort_keys=True, allow_nan=False))
    except (OSError, TypeError, ValueError, OverflowError) as exc:
        raise click.ClickException(f"Could not process review: {exc}") from exc
    if any(row["status"] == "error" for row in plan["runs"]):
        raise click.exceptions.Exit(1)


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
@click.option(
    "--replay-manifest",
    type=click.Path(dir_okay=False, path_type=Path),
    help="Save the input snapshot to a new JSON file.",
)
def run(
    case: Path,
    compare: Path | None,
    csv_path: Path | None,
    as_json: bool,
    audit_path: Path | None,
    replay_manifest: Path | None,
) -> None:
    """Calculate LCOE from a saved JSON CASE.

    Set scenario.market_data_csv in the case to load a shared forecast.
    Relative paths are resolved against the JSON file's directory.
    """
    snapshot = None
    try:
        if replay_manifest is None:
            base = load_case(case)
            comparison = load_case(compare) if compare else None
        else:
            inputs, manifest = capture_replay(
                case, compare=compare, include_inflation_audit=audit_path is not None
            )
            replayed_base = inputs.entries["Base"].case
            if replayed_base is None:
                raise ValueError("A replay of run requires a plant case.")
            base = replayed_base
            comparison = inputs.entries["Comparison"].case if compare else None
            snapshot = (replay_manifest, manifest)
    except (ValueError, TypeError) as exc:
        raise click.ClickException(str(exc)) from exc
    _report(
        base, comparison, csv_path, as_json, audit_path=audit_path, snapshot=snapshot
    )


def _show_portfolio(members: dict[str, PortfolioResult], *, include_dcf: bool) -> None:
    table = Table(title="Portfolio", highlight=False)
    for heading in ("Case", "GBP/net MWh", "Hurdle", "Source", "Price basis"):
        table.add_column(heading, no_wrap=heading == "GBP/net MWh")
    if include_dcf:
        table.add_column("Project NPV", justify="right")
    for name, member in members.items():
        finance = member.finance
        basis = (
            f"{finance.basis or 'unspecified'} {finance.reporting_period or ''}".strip()
            if finance is not None
            else ""
        )
        project = member.dcf
        dcf = f"{project.currency} {project.npv:,.2f}" if project is not None else ""
        table.add_row(
            Text(name),
            (
                f"{member.result.lcoe_gbp_per_mwh:,.2f}"
                if member.result is not None
                else "LCOE not calculated"
            ),
            f"{finance.rate:.2%} {finance.rate_basis}" if finance is not None else "",
            member.hurdle_source or "",
            basis,
            *([dcf] if include_dcf else []),
        )
    console = Console(highlight=False)
    console.print(table)
    for name, member in members.items():
        if member.result is not None:
            _show_market_prices(console, name, member.result)
        project_input = member.entry.dcf_project
        rate_source = member.dcf_discount_rate_source
        if project_input is not None and rate_source is not None:
            reporting_date = member.dcf.reporting_price_date if member.dcf else None
            reporting = f" NPV is in {reporting_date} prices." if reporting_date else ""
            console.print(
                Text(
                    f"{name} DCF uses {project_input.cash_flow_basis} cash flows "
                    f"and a {float(project_input.discount_rate)} "
                    f"{project_input.discount_rate_basis} discount rate "
                    f"({rate_source}).{reporting}"
                )
            )
    console.print("Individual results. Check price bases and hurdles before comparing.")


@main.command()
@click.argument(
    "manifest", type=click.Path(exists=True, dir_okay=False, path_type=Path)
)
@click.option(
    "--json", "as_json", is_flag=True, help="Print summaries and input sources."
)
@click.option(
    "--csv",
    "csv_path",
    type=click.Path(dir_okay=False, path_type=Path),
    help="Save annual ledgers for calculated LCOE results to a new CSV.",
)
@click.option(
    "--inflation-audit-csv",
    "audit_path",
    type=click.Path(dir_okay=False, path_type=Path),
    help="Save CPI factors to a new CSV. Members with a plant must be dated.",
)
@click.option(
    "--replay-manifest",
    type=click.Path(dir_okay=False, path_type=Path),
    help="Save the input snapshot to a new JSON file.",
)
@click.option("--dcf", "include_dcf", is_flag=True, help="Calculate project DCFs.")
@click.option(
    "--dcf-csv",
    "dcf_path",
    type=click.Path(dir_okay=False, path_type=Path),
    help="Calculate project DCFs and save their ledgers to a new CSV.",
)
@click.option(
    "--overrides",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Compare annual project NPV after applying sparse JSON overrides.",
)
@click.option(
    "--compare",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Compare annual project NPV with a second portfolio manifest.",
)
@click.option(
    "--measure",
    type=click.Choice(["lcoe", "project-npv", "capacity-break-even"]),
    multiple=True,
    help="Select a measure. Repeat in comparison mode to request multiple measures.",
)
@click.option(
    "--audit-csv",
    type=click.Path(dir_okay=False, path_type=Path),
    help="Save a side-by-side annual comparison audit to a new CSV.",
)
@click.option("--case", "case_name", help="Select one member for a project measure.")
@click.option("--target", help="Capacity stream ID.")
@click.option(
    "--start-year",
    type=int,
    help="First service year for dated DCF or payment year for annual DCF.",
)
@click.option(
    "--term-years", type=int, help="Number of years in the replacement window."
)
@click.option("--quote-basis", type=click.Choice(["flat", "indexed"]))
def portfolio(
    manifest: Path,
    as_json: bool,
    csv_path: Path | None,
    audit_path: Path | None,
    replay_manifest: Path | None,
    include_dcf: bool,
    dcf_path: Path | None,
    measure: tuple[str, ...],
    case_name: str | None,
    target: str | None,
    start_year: int | None,
    term_years: int | None,
    quote_basis: str | None,
    overrides: Path | None,
    compare: Path | None,
    audit_csv: Path | None,
) -> None:
    """Calculate every named case in a JSON MANIFEST in declaration order."""
    options: MeasureRequest = {
        "measure": measure[0] if measure else "project-npv",
        "case": case_name,
        "target": target,
        "start_year": start_year,
        "term_years": term_years,
        "quote_basis": quote_basis,
    }
    if overrides is not None or compare is not None:
        if any((csv_path, audit_path, dcf_path, include_dcf)):
            raise click.ClickException(
                "Use --audit-csv for comparison. "
                "Standalone DCF or CSV options do not apply."
            )
        _refresh_report(
            manifest,
            overrides,
            compare,
            measure,
            options,
            as_json,
            audit_csv,
            replay_manifest,
        )
        return
    if audit_csv is not None:
        raise click.ClickException("--audit-csv requires --overrides or --compare.")
    if measure:
        if len(measure) != 1 or measure == ("lcoe",):
            raise click.ClickException(
                "Multiple measures and --measure lcoe require comparison."
            )
        if any((csv_path, audit_path, include_dcf, dcf_path)):
            raise click.ClickException(
                "Project measures cannot be combined with DCF or CSV options."
            )
        _measure_report(manifest, options, as_json, replay_manifest)
        return
    if any(
        option is not None
        for option in (case_name, target, start_year, term_years, quote_basis)
    ):
        raise click.ClickException("Case and capacity options require --measure.")
    include_dcf = include_dcf or dcf_path is not None
    if replay_manifest is None:
        _portfolio_report(
            manifest,
            csv_path,
            audit_path,
            as_json,
            include_dcf=include_dcf,
            dcf_path=dcf_path,
        )
        return
    try:
        inputs, document = capture_replay(
            manifest,
            portfolio=True,
            include_inflation_audit=audit_path is not None,
            include_dcf=include_dcf,
        )
    except (OSError, ValueError, TypeError) as exc:
        raise click.ClickException(str(exc)) from exc
    _portfolio_report(
        inputs.entries,
        csv_path,
        audit_path,
        as_json,
        snapshot=(replay_manifest, document),
        include_dcf=include_dcf,
        dcf_path=dcf_path,
    )


def _refresh_report(
    manifest: Path,
    overrides: Path | None,
    compare: Path | None,
    measures: tuple[str, ...],
    options: MeasureRequest,
    as_json: bool,
    audit_csv: Path | None,
    replay_manifest: Path | None,
) -> None:
    request: ComparisonOptions = {
        "overrides": overrides,
        "compare": compare,
        "measures": measures or ("project-npv",),
        "case": options["case"],
        "target": options["target"],
        "start_year": options["start_year"],
        "term_years": options["term_years"],
        "quote_basis": options["quote_basis"],
    }
    try:
        if replay_manifest is None:
            report = compare_measures(manifest, **request, audit_csv=audit_csv)
        else:
            inputs, document = capture_comparison_replay(manifest, **request)
            result = inputs.comparison
            if result is None:
                raise ValueError("Replay capture did not resolve a comparison.")
            targets = [replay_manifest]
            if audit_csv is not None:
                targets.append(audit_csv)
            _validate_export_paths(targets, replay_snapshot=True, dcf_export=True)

            def write_manifest(output: IO[str], _unused: None) -> None:
                output.write(document)

            exports: dict[Path, Callable[[IO[str], None], None]] = {
                replay_manifest: write_manifest
            }
            if audit_csv is not None:
                exports[audit_csv] = result._write_csv
            _publish_exports(exports, None)
            report = result.to_dict()
        _show_refresh(report, as_json)
    except (OSError, ValueError, TypeError, OverflowError) as exc:
        raise click.ClickException(str(exc)) from exc


def _show_refresh(report: dict, as_json: bool) -> None:
    if as_json:
        click.echo(json.dumps(report, indent=2, allow_nan=False))
        return
    for name, result in report["measures"].items():
        click.echo(name)
        for side in ("base", "alternative"):
            value = result[side]
            if value is None:
                click.echo(f"  {side.capitalize()}: unavailable")
                continue
            unit = "GBP/net MWh" if name == "lcoe" else report[side]["currency"]
            if name == "capacity-break-even":
                unit += "/billed kW-year"
            click.echo(f"  {side.capitalize()}: {value:,.8g} {unit}")
        if result["comparable"]:
            click.echo(f"  Change: {result['delta']:,.8g} {result['unit']}")
        else:
            click.echo(f"  Change unavailable ({', '.join(result['reasons'])})")
        if result["warnings"]:
            click.echo(f"  Warnings: {', '.join(result['warnings'])}")


def _measure_report(
    manifest: Path, options: MeasureRequest, as_json: bool, replay_path: Path | None
) -> None:
    try:
        if replay_path is None:
            result = calculate_measure(manifest, **options)
        else:
            inputs, document = capture_replay(
                manifest, portfolio=True, measure_request=options
            )
            if inputs.measure is None:
                raise ValueError("Replay capture did not resolve a project measure.")
            result = inputs.measure
            exports = _exports(None, None, snapshot=(replay_path, document))
            empty: dict[str, LCOEResult] = {}
            _publish_exports(exports, empty)
        _show_measure(result, as_json)
    except (OSError, ValueError, TypeError, OverflowError) as exc:
        raise click.ClickException(str(exc)) from exc


def _show_measure(result: ProjectMeasure, as_json: bool) -> None:
    if as_json:
        click.echo(json.dumps(result.to_dict(), indent=2, allow_nan=False))
        return
    npv = (
        f"{result.currency} {result.npv:,.2f}"
        if result.npv is not None
        else "unavailable"
    )
    date = result.base.valuation_date if result.base is not None else None
    if isinstance(result.quote, DatedCapacityQuote):
        date = result.quote.valuation_date
    valuation = f"date {date}" if date is not None else f"year {result.valuation_year}"
    if result.base is not None and result.base.reporting_price_date is not None:
        npv += f" in {result.base.reporting_price_date} prices"
    click.echo(f"{result.case} project NPV: {npv} (valuation {valuation})")
    if result.quote is not None:
        quote = result.quote
        end_year = quote.start_year + quote.term_years - 1
        basis = result.cash_flow_basis or "unspecified basis"
        if result.price_base_year is not None:
            basis += f" {result.price_base_year}"
        if quote.quote_basis == "indexed":
            basis = (
                f"indexed {quote.index_name}, {quote.index_reference_year} reference, "
                f"{basis} payments"
            )
        click.echo(
            f"{quote.target} ({quote.start_year}–{end_year}): {result.currency} "
            f"{quote.rate_per_kw_year:,.8f} per billed kW-year ({basis})"
        )
        if isinstance(quote, DatedCapacityQuote):
            _show_dated_capacity(quote, result.currency)


def _show_dated_capacity(quote: DatedCapacityQuote, currency: str) -> None:
    price_basis = (
        f"{quote.reporting_price_date} prices"
        if quote.reporting_price_date
        else "nominal valuation-date prices"
    )
    click.echo(
        f"Retained PV: {currency} {quote.retained_npv:,.8g}; "
        f"repriced NPV: {currency} {quote.repriced_npv:,.8g} ({price_basis})"
    )
    click.echo(f"Weighted billed kW-years: {quote.discounted_kw_years:,.8g}")
    click.echo("Use --json for the full service and settlement audit.")


def _portfolio_report(
    inputs: Path | dict[str, PortfolioEntry],
    csv_path: Path | None,
    audit_path: Path | None,
    as_json: bool,
    *,
    snapshot: tuple[Path, str] | None = None,
    recorded_audit: bool = False,
    include_dcf: bool = False,
    dcf_path: Path | None = None,
) -> None:
    exports = _exports(csv_path, audit_path, snapshot, dcf_path=dcf_path)
    try:
        members = calculate_portfolio(
            inputs,
            include_inflation_audit=recorded_audit or audit_path is not None,
            include_dcf=include_dcf,
        )
        output = portfolio_json(members) if as_json else None
        if audit_path is not None:

            def write_portfolio_audit(
                output: IO[str], results: dict[str, LCOEResult]
            ) -> None:
                write_inflation_audit(
                    output,
                    results,
                    additional_rows={
                        name: member.shared_cost_inflation_audit
                        for name, member in members.items()
                        if member.result is None and member.shared_cost_inflation_audit
                    },
                )

            exports[audit_path] = write_portfolio_audit
        if dcf_path is not None:

            def write_dcf(output: IO[str], _results: dict[str, LCOEResult]) -> None:
                write_dcf_cashflows(output, members)

            exports[dcf_path] = write_dcf
        _publish_exports(
            exports,
            {
                name: member.result
                for name, member in members.items()
                if member.result is not None
            },
        )
    except (OSError, ValueError, TypeError) as exc:
        raise click.ClickException(str(exc)) from exc
    if output is not None:
        click.echo(output)
    else:
        _show_portfolio(members, include_dcf=include_dcf)


@main.command()
@click.argument(
    "manifest", type=click.Path(exists=True, dir_okay=False, path_type=Path)
)
@click.option(
    "--json", "as_json", is_flag=True, help="Print the replayed results as JSON."
)
@click.option(
    "--csv",
    "csv_path",
    type=click.Path(dir_okay=False, path_type=Path),
    help="Save annual cashflows to a new CSV.",
)
@click.option(
    "--inflation-audit-csv",
    "audit_path",
    type=click.Path(dir_okay=False, path_type=Path),
    help="Save dated cost-line CPI factors to a new CSV.",
)
@click.option(
    "--dcf-csv",
    "dcf_path",
    type=click.Path(dir_okay=False, path_type=Path),
    help="Save recorded project DCF ledgers to a new CSV.",
)
@click.option(
    "--audit-csv",
    type=click.Path(dir_okay=False, path_type=Path),
    help="Save an annual comparison audit to a new CSV.",
)
def replay(
    manifest: Path,
    as_json: bool,
    csv_path: Path | None,
    audit_path: Path | None,
    dcf_path: Path | None,
    audit_csv: Path | None,
) -> None:
    """Recalculate a saved replay MANIFEST without opening the original inputs."""
    try:
        inputs = load_replay(manifest)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    if inputs.comparison is not None:
        _replay_comparison(
            inputs.comparison, as_json, audit_csv, (csv_path, audit_path, dcf_path)
        )
        return
    if audit_csv is not None:
        raise click.ClickException("--audit-csv requires a comparison replay.")
    if inputs.measure is not None:
        if any((csv_path, audit_path, dcf_path)):
            raise click.ClickException(
                "Project measure replay does not support CSV options."
            )
        _show_measure(inputs.measure, as_json)
        return
    if dcf_path is not None and not inputs.include_dcf:
        raise click.ClickException("The replay did not record project DCFs.")
    if inputs.portfolio:
        _portfolio_report(
            inputs.entries,
            csv_path,
            audit_path,
            as_json,
            recorded_audit=inputs.include_inflation_audit,
            include_dcf=inputs.include_dcf,
            dcf_path=dcf_path,
        )
    else:
        base = inputs.entries["Base"].case
        if base is None:
            raise click.ClickException("A replay of run requires a plant case.")
        comparison = inputs.entries.get("Comparison")
        _report(
            base,
            comparison.case if comparison else None,
            csv_path,
            as_json,
            audit_path=audit_path,
            recorded_audit=inputs.include_inflation_audit,
        )


def _replay_comparison(
    result: ComparisonResult,
    as_json: bool,
    audit_csv: Path | None,
    legacy_csv: tuple[Path | None, ...],
) -> None:
    if any(legacy_csv):
        raise click.ClickException("Use --audit-csv to export a comparison replay.")
    try:
        if audit_csv is not None:
            result.write_audit_csv(audit_csv)
        _show_refresh(result.to_dict(), as_json)
    except (OSError, ValueError, TypeError, OverflowError) as exc:
        raise click.ClickException(str(exc)) from exc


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
