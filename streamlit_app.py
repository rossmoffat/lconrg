"""Calculate and compare LCOE using the lconrg calculation engine."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from math import isfinite
from typing import IO, Any, TypedDict

import pandas as pd
import streamlit as st
from streamlit.runtime.uploaded_file_manager import UploadedFile

from lconrg import (
    FinancialAssumptions,
    LCOEResult,
    PlantSpec,
    Scenario,
    calculate_lcoe,
)
from lconrg.market import MarketProfile, load_market_profile
from lconrg.scenario import (
    COST_LABELS,
    LIFECYCLE_COSTS,
    MAX_YEAR,
    MIN_YEAR,
    MONETARY_INPUTS,
    negative_prices,
)

PROFILE_DEFAULTS = {
    "load_factor": 0.60,
    "fuel_price_gbp_per_mwh": 24.0,
    "carbon_price_gbp_per_tonne": 65.0,
    "co2_transport_storage_gbp_per_tonne": 10.0,
    "hours_in_year": 8760.0,
}

DEFAULT_CAPITAL_MILLIONS = {2028: 200.0, 2029: 280.0}


class FinanceOptions(TypedDict, total=False):
    """Optional inflation settings passed to FinancialAssumptions."""

    inflation_rate: float
    price_base_year: int
    price_basis: str
    discount_rate_basis: str
    price_basis_overrides: dict[str, str]


def read_profiles(upload: str | IO) -> dict[str, pd.Series]:
    """Read any subset of the supported annual scenario profiles."""
    frame = pd.read_csv(upload)
    fields = frame.columns.drop("year", errors="ignore")
    if "year" not in frame or fields.empty or set(fields) - PROFILE_DEFAULTS.keys():
        raise ValueError("Use the annual profile template for the column names.")
    year = pd.to_numeric(frame["year"], errors="raise")
    if year.isna().any() or not (year.mod(1) == 0).all():
        raise ValueError("The year column must contain whole years.")
    frame.index = year.astype(int)
    return {name: pd.to_numeric(frame[name], errors="coerce") for name in fields}


def sync_input(source: str, target: str) -> None:
    """Copy one widget's session value to its paired widget."""
    st.session_state[target] = st.session_state[source]


def live_input(
    label: str,
    key: str,
    default: float,
    lower: float,
    upper: float,
    disabled: bool = False,
    help: str | None = None,
) -> float:
    """Pair a slider with an exact input. Fuel prices can extend the slider range."""
    slider_key = f"{key}_slider"
    value = st.session_state.setdefault(key, default)
    st.session_state.setdefault(slider_key, value)
    row = st.columns([3, 1])
    row[0].slider(
        label,
        min(lower, value),
        max(upper, value),
        step=0.01,
        key=slider_key,
        disabled=disabled,
        help=help,
        on_change=sync_input,
        args=(slider_key, key),
    )
    bounded = key == "base_load"
    return row[1].number_input(
        f"{label} exact value",
        min_value=lower if bounded else None,
        max_value=upper if bounded else None,
        key=key,
        step=0.01,
        disabled=disabled,
        label_visibility="collapsed",
        on_change=sync_input,
        args=(key, slider_key),
    )


MarketInputs = tuple[Scenario, MarketProfile | None]
MARKET_LABELS = {
    "fuel_price_gbp_per_mwh": "Fuel (£/MWh HHV)",
    "carbon_price_gbp_per_tonne": "Carbon (£/tCO₂ emitted)",
    "co2_transport_storage_gbp_per_tonne": "Transport and storage (£/tCO₂ captured)",
}


def market_uploader(key: str) -> UploadedFile | None:
    """Select a market forecast to apply to the case's operating years."""
    return st.file_uploader(
        "Market forecast CSV",
        type="csv",
        key=f"{key}_market_upload",
        help="Use year, price_basis, price_base_year and one or more market prices.",
    )


def market_inputs(
    upload: UploadedFile, start: int, lifetime: int, profiles: Mapping[str, pd.Series]
) -> MarketProfile:
    """Select and preview this case's prices, rejecting competing uploaded columns."""
    upload.seek(0)
    market = load_market_profile(upload, start_year=start, lifetime_years=lifetime)
    overlap = sorted(market.prices.keys() & profiles.keys())
    if overlap:
        raise ValueError(
            f"{upload.name}: both CSV files supply {', '.join(overlap)}. "
            "Supply each price in a single file."
        )
    basis = (
        f"real ({market.price_base_year} GBP)"
        if market.price_basis == "real"
        else "nominal (each year's GBP)"
    )
    st.caption(f"{upload.name} · {basis} · {start}–{start + lifetime - 1}")
    preview = pd.DataFrame(market.prices).rename(columns=MARKET_LABELS).sort_index()
    st.dataframe(preview.rename_axis("Year"))
    return market


def scenario_inputs(
    key: str, start: int, lifetime: int, market_upload: UploadedFile | None
) -> MarketInputs | None:
    """Collect scalar and uploaded assumptions for one case's operating window."""
    market = None
    with st.expander("Annual profiles"):
        st.caption(
            "Uploaded columns replace constant inputs. Use load factors from 0 to 1."
        )
        upload = st.file_uploader("Annual profile CSV", type="csv", key=f"{key}_upload")
        template_slot = st.empty()

    try:
        profiles = read_profiles(upload) if upload is not None else {}
        if market_upload is not None:
            market = market_inputs(market_upload, start, lifetime, profiles)
    except (ValueError, OSError, TypeError) as exc:
        st.error(str(exc))
        profiles = None

    def overridden(field: str, label: str) -> bool:
        if market is not None and field in market.prices:
            st.caption(f"{label} · Using market forecast.")
            return True
        active = profiles is not None and field in profiles
        if active:
            st.caption(
                f"{label} · Using annual profile. Remove the CSV to use a constant."
            )
        return active

    load_label = "Load factor (%)"
    load_help = "Share of available hours spent generating at rated output."
    load_override = overridden("load_factor", load_label)
    if key == "base":
        load = live_input(
            load_label, "base_load", 60.0, 0.0, 100.0, load_override, load_help
        )
    else:
        load = st.number_input(
            load_label,
            0.0,
            100.0,
            60.0,
            key=f"{key}_load",
            disabled=load_override,
            help=load_help,
        )

    fuel_label = "Fuel price (£/MWh HHV)"
    fuel_override = overridden("fuel_price_gbp_per_mwh", fuel_label)
    if key == "base":
        fuel = live_input(fuel_label, "base_fuel", 24.0, 0.0, 60.0, fuel_override)
    else:
        fuel = st.number_input(
            fuel_label, value=24.0, key=f"{key}_fuel", disabled=fuel_override
        )

    row = st.columns(2)
    with row[0]:
        carbon_label = "Carbon (£/tCO₂)"
        carbon = st.number_input(
            carbon_label,
            value=65.0,
            key=f"{key}_carbon",
            disabled=overridden("carbon_price_gbp_per_tonne", carbon_label),
        )
    with row[1]:
        storage_label = "CO₂ transport and storage (£/t)"
        storage = st.number_input(
            storage_label,
            value=10.0,
            key=f"{key}_storage",
            disabled=overridden("co2_transport_storage_gbp_per_tonne", storage_label),
        )
    hours_label = "Hours per year"
    hours = st.number_input(
        hours_label,
        1,
        8784,
        8760,
        key=f"{key}_hours",
        disabled=overridden("hours_in_year", hours_label),
    )
    values = dict(
        zip(PROFILE_DEFAULTS, (load / 100, fuel, carbon, storage, hours), strict=True)
    )
    template = pd.DataFrame(
        values, index=pd.RangeIndex(start, start + lifetime, name="year")
    )
    template_slot.download_button(
        "Download profile template",
        template.to_csv(),
        "annual-profile.csv",
        "text/csv",
        key=f"{key}_template",
    )
    if profiles is None:
        return None
    inputs: dict[str, Any] = {**values, **profiles}
    return Scenario(**inputs), market


def calculate_case(
    plant: PlantSpec, inputs: MarketInputs | None, finance: FinancialAssumptions
) -> LCOEResult | None:
    """Calculate a case, showing validation errors instead of raising."""
    if inputs is not None:
        case, market = inputs
        try:
            if market is not None:
                case, finance = market.apply(case, finance)
            result = calculate_lcoe(plant, case, finance)
        except ValueError as exc:
            st.error(str(exc))
            return None
        if negative_prices(case):
            st.info(
                "Negative prices are included as entered. They are valid in some "
                "markets and reduce the LCOE, which can then be negative."
            )
        return result
    return None


def copy_comparison_defaults() -> None:
    """Start an editable comparison from the base case's constant inputs."""
    if not st.session_state.copy_base:
        for field in ("load", "fuel", "carbon", "storage", "hours"):
            st.session_state[f"comparison_{field}"] = st.session_state[f"base_{field}"]


def capital_frame(schedule: Mapping[int, float]) -> pd.DataFrame:
    """Tabulate a capital schedule in £m by year."""
    return pd.DataFrame(
        {"Year": list(schedule), "Spend (£m)": list(schedule.values())}
    ).astype({"Year": "int64", "Spend (£m)": "float64"})


def read_capital_schedule(frame: pd.DataFrame) -> dict[int, float]:
    """Validate an edited capital table and return spend in £m by year."""
    schedule = {}
    for row, (year, spend) in enumerate(frame.itertuples(index=False, name=None), 1):
        if pd.isna(year) or pd.isna(spend):
            raise ValueError(
                f"Row {row} needs a year and an amount. Enter 0 for zero spend."
            )
        if not isfinite(year) or year % 1 or not MIN_YEAR <= year <= MAX_YEAR:
            raise ValueError(
                f"Row {row} needs a whole year from {MIN_YEAR} to {MAX_YEAR}."
            )
        if not isfinite(spend * 1_000_000) or spend < 0:
            raise ValueError(f"Row {row} needs a finite, nonnegative amount.")
        if year in schedule:
            raise ValueError(f"Row {row} repeats {int(year)}. Use one row per year.")
        schedule[int(year)] = spend
    return schedule


def capital_inputs() -> dict[int, float]:
    """Render capital inputs and return the applied schedule in GBP."""
    applied = st.session_state.setdefault("applied_capital", DEFAULT_CAPITAL_MILLIONS)
    draft_error = st.session_state.get("capital_error")
    guided, annual = st.tabs(["Total and timing", "Annual schedule"])
    with guided:
        row = st.columns(3)
        total = row[0].number_input(
            "Total capital cost (£m)", min_value=0.0, value=480.0
        )
        first = row[1].number_input("First spending year", MIN_YEAR, MAX_YEAR, 2028)
        years = row[2].number_input("Spending years", 1, MAX_YEAR - MIN_YEAR + 1, 2)
        allocation = st.radio(
            "Spend allocation",
            ["First-year amount", "Equal split"],
            horizontal=True,
            disabled=years == 1,
        )
        proposed = None
        if first + years - 1 > MAX_YEAR:
            st.error(f"The last spending year must be {MAX_YEAR} or earlier.")
        elif not isfinite(total * 1_000_000):
            st.error("Enter a finite total capital cost.")
        elif years == 1 or allocation == "Equal split":
            proposed = dict.fromkeys(range(first, first + years), total / years)
        else:
            first_spend = st.number_input(
                "First-year spend (£m)",
                min_value=0.0,
                value=200.0,
                help=(
                    "The rest of the total is split evenly across the remaining years."
                ),
            )
            if not isfinite(first_spend) or first_spend > total:
                st.error("Enter a first-year spend within the total capital cost.")
            else:
                remaining = (total - first_spend) / (years - 1)
                proposed = {
                    first: first_spend,
                    **dict.fromkeys(range(first + 1, first + years), remaining),
                }
        if proposed is not None and proposed != applied:
            st.caption("Proposed capital schedule")
            st.dataframe(capital_frame(proposed), hide_index=True)
        if st.button("Apply total and timing", disabled=proposed is None):
            applied = proposed
            draft_error = None
    with annual:
        with st.form("annual_capital"):
            draft = st.data_editor(
                capital_frame(applied),
                column_config={
                    "Year": st.column_config.NumberColumn(
                        min_value=MIN_YEAR, max_value=MAX_YEAR, step=1
                    ),
                    "Spend (£m)": st.column_config.NumberColumn(min_value=0.0),
                },
                num_rows="dynamic",
                hide_index=True,
                key="capital_schedule",
            )
            annual_submit = st.form_submit_button("Apply annual schedule")
        if annual_submit:
            try:
                applied = read_capital_schedule(draft)
                draft_error = None
            except ValueError as exc:
                draft_error = str(exc)
        if draft_error:
            st.error(draft_error)

    st.session_state.applied_capital = applied
    st.session_state.capital_error = draft_error
    st.caption(f"Applied capital schedule · £{sum(applied.values()):,.2f}m total")
    st.dataframe(capital_frame(dict(sorted(applied.items()))), hide_index=True)
    return {year: spend * 1_000_000 for year, spend in applied.items()}


def lifecycle_inputs(start: int) -> dict[str, dict[int, float]]:
    """Render whole-life cost inputs and return schedules in GBP."""
    events = st.session_state.setdefault("lifecycle_events", {})
    st.caption(
        "Enter residual value as a positive amount. It is credited against costs."
    )
    with st.form("lifecycle_cost"):
        row = st.columns(3)
        kind = row[0].selectbox(
            "Cost type", LIFECYCLE_COSTS, format_func=COST_LABELS.__getitem__
        )
        year = row[1].number_input("Cost year", MIN_YEAR, MAX_YEAR, start)
        amount = row[2].number_input("Amount (£m)", min_value=0.0, value=0.0)
        save = st.form_submit_button("Add or update cost")
    if save:
        if isfinite(amount * 1_000_000):
            events[kind, year] = amount
        else:
            st.error("Enter a finite amount.")
    if events:
        remove_row = st.columns([3, 1], vertical_alignment="bottom")
        selected = remove_row[0].selectbox(
            "Cost to remove",
            sorted(events, key=lambda item: (item[1], item[0])),
            index=None,
            format_func=lambda item: f"{item[1]} · {COST_LABELS[item[0]]}",
        )
        if remove_row[1].button("Remove cost", disabled=selected is None):
            del events[selected]
            st.rerun()
        st.dataframe(
            pd.DataFrame(
                [
                    (COST_LABELS[kind], year, amount)
                    for (kind, year), amount in events.items()
                ],
                columns=["Type", "Year", "Amount (£m)"],
            ).sort_values(["Year", "Type"]),
            hide_index=True,
        )
    return {
        name: {
            year: amount * 1_000_000
            for (kind, year), amount in events.items()
            if name == kind
        }
        for name in LIFECYCLE_COSTS
    }


st.set_page_config(page_title="LCOE Scenario Lab", page_icon="⚡", layout="wide")
if "studio_focus_enabled" not in st.session_state:
    st.session_state.studio_focus_enabled = st.query_params.get("preview") == "focus"
with st.container(key="studio_preview_switch"):
    preview_enabled = st.toggle("Try Focus preview", key="studio_focus_enabled")
if preview_enabled:
    from lconrg_app.focus import render_focus

    if st.query_params.get("preview") != "focus":
        st.query_params["preview"] = "focus"
    render_focus()
    st.stop()
for studio_param in ("preview", "view", "workspace"):
    if studio_param in st.query_params:
        del st.query_params[studio_param]

st.title("LCOE Scenario Lab")
base_result_column, base_inputs_column = st.columns([1, 2], gap="large")
cost_settings = st.container()

with st.sidebar:
    st.header("Plant and finance")
    start = st.number_input("First operating year", MIN_YEAR, MAX_YEAR, 2030)
    lifetime = st.number_input("Operating life (years)", 1, 100, 25)
    capacity = st.number_input("Net capacity (MW)", min_value=0.01, value=700.0)
    efficiency = st.number_input("HHV efficiency (%)", 0.01, 100.0, 55.0)
    availability = st.number_input("Availability (%)", 0.0, 100.0, 91.0)
    with st.expander("Carbon, discounting and capture"):
        intensity = st.number_input(
            "Fuel carbon intensity (tCO₂/MWh HHV)",
            min_value=0.0,
            value=0.185,
            format="%.3f",
        )
        capture = st.number_input("Carbon capture (%)", 0.0, 100.0, 0.0)
        base_year = st.number_input("Discount base year", MIN_YEAR, MAX_YEAR, 2029)
    base_rate = st.number_input("Base discount rate (%)", -99.0, 100.0, 8.0)
    finance_options: FinanceOptions = {}
    if st.checkbox("Apply inflation"):
        inflation = st.number_input("Inflation rate (%)", min_value=-99.0, value=2.0)
        price_year = st.number_input("Price base year", MIN_YEAR, MAX_YEAR, base_year)
        price_basis = st.selectbox("Default monetary input basis", ["real", "nominal"])
        discount_basis = st.selectbox("Discount rate basis", ["nominal", "real"])
        exception_basis = "nominal" if price_basis == "real" else "real"
        exceptions = st.multiselect(
            f"Inputs already in {exception_basis} terms", list(MONETARY_INPUTS.values())
        )
        finance_options = {
            "inflation_rate": inflation / 100,
            "price_base_year": price_year,
            "price_basis": price_basis,
            "discount_rate_basis": discount_basis,
            "price_basis_overrides": {name: exception_basis for name in exceptions},
        }

with cost_settings:
    with st.expander("Capital and operating costs"):
        capital = capital_inputs()
        row = st.columns(2)
        fixed = row[0].number_input("Fixed O&M (£m/year)", min_value=0.0, value=12.0)
        row[0].caption(
            f"£{fixed * lifetime:,.2f}m over {lifetime} years at the entered rate"
        )
        variable = row[1].number_input(
            "Variable O&M (£/MWh generated)", min_value=0.0, value=0.5
        )
    with st.expander("Whole-life costs"):
        lifecycle = lifecycle_inputs(start)

plant = PlantSpec(
    capacity_mw=capacity,
    efficiency=efficiency / 100,
    start_year=start,
    lifetime_years=lifetime,
    availability=availability / 100,
    capital_cost_gbp=capital,
    fixed_opex_gbp=fixed * 1_000_000,
    variable_opex_gbp_per_mwh=variable,
    fuel_carbon_intensity_t_per_mwh=intensity,
    carbon_capture_rate=capture / 100,
    major_maintenance_gbp=lifecycle["major_maintenance_gbp"],
    decommissioning_gbp=lifecycle["decommissioning_gbp"],
    residual_value_gbp=lifecycle["residual_value_gbp"],
)

with base_inputs_column:
    st.subheader("Base case operating assumptions")
    base_upload = market_uploader("base")
    base_case = scenario_inputs("base", start, lifetime, base_upload)
with base_result_column:
    st.subheader("Base case result")
    base_result = calculate_case(
        plant,
        base_case,
        FinancialAssumptions(base_year, base_rate / 100, **finance_options),
    )
    if base_result is not None:
        st.metric(
            "Levelised cost of electricity", f"£{base_result.lcoe_gbp_per_mwh:,.2f}/MWh"
        )
        if finance_options:
            st.caption(f"Flat nominal tariff · price base year {price_year}")
        ledger = base_result.annual_cashflows
        st.metric(
            "Undiscounted whole-life cost",
            f"£{ledger.total_cost_gbp.sum() / 1_000_000:,.2f}m",
        )
        st.metric(
            f"Present value of costs ({base_year})",
            f"£{ledger.discounted_cost_gbp.sum() / 1_000_000:,.2f}m",
        )
        if st.session_state.capital_error:
            st.warning("Using the last applied capital schedule.")

comparison_result = None
if st.checkbox("Compare a second case"):
    st.caption(
        "Cases share plant characteristics, cost schedules, the discount base year "
        "and inflation settings."
    )
    copy_base = st.checkbox(
        "Use base operating assumptions",
        value=True,
        key="copy_base",
        on_change=copy_comparison_defaults,
    )
    comparison_plant = plant
    alternative = base_case
    if not copy_base:
        row = st.columns(2)
        alt_start = row[0].number_input(
            "Comparison first operating year", MIN_YEAR, MAX_YEAR, start
        )
        alt_lifetime = row[1].number_input(
            "Comparison operating life", 1, 100, lifetime
        )
        comparison_plant = replace(
            plant, start_year=alt_start, lifetime_years=alt_lifetime
        )
        use_base_market = base_upload is not None and st.checkbox(
            "Use base market forecast", value=True, key="reuse_market"
        )
        comparison_upload = (
            base_upload if use_base_market else market_uploader("comparison")
        )
        alternative = scenario_inputs(
            "comparison", alt_start, alt_lifetime, comparison_upload
        )
    same_rate = st.checkbox("Use base discount rate", value=True)
    alt_rate = (
        base_rate
        if same_rate
        else st.number_input("Comparison discount rate (%)", -99.0, 100.0, 8.0)
    )
    comparison_result = calculate_case(
        comparison_plant,
        alternative,
        FinancialAssumptions(base_year, alt_rate / 100, **finance_options),
    )
    if comparison_result is not None:
        delta = None
        if base_result is not None:
            change = comparison_result.lcoe_gbp_per_mwh - base_result.lcoe_gbp_per_mwh
            delta = f"£{change:+,.2f}/MWh"
        st.metric(
            "Comparison LCOE",
            f"£{comparison_result.lcoe_gbp_per_mwh:,.2f}/MWh",
            delta,
            delta_color="inverse",
        )

results = {
    name: result
    for name, result in (("Base case", base_result), ("Comparison", comparison_result))
    if result is not None
}

if results:
    breakdown = (
        pd.DataFrame(
            {
                name: result.cost_breakdown_gbp_per_mwh
                for name, result in results.items()
            }
        )
        .fillna(0)
        .rename(index=COST_LABELS)
    )
    st.subheader("Cost breakdown")
    st.bar_chart(
        breakdown.T,
        y_label="£/MWh",
        stack=True,
    )

    with st.expander("Annual cash flows"):
        case_name = st.selectbox("Scenario", list(results))
        chosen = results[case_name]
        ledger = chosen.annual_cashflows.join(chosen.annual_lcoe_gbp_per_mwh)
        st.dataframe(ledger, width="stretch")
        st.download_button(
            "Download cash flows CSV",
            ledger.to_csv(),
            f"{case_name.lower().replace(' ', '-')}-cashflows.csv",
            "text/csv",
        )
        st.caption("Annual LCOE is blank in years with no generation.")
