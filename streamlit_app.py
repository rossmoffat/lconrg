"""Compare two LCOE scenarios using the lconrg calculation engine."""

import pandas as pd
import streamlit as st

from lconrg import FinancialAssumptions, PlantSpec, Scenario, calculate_lcoe
from lconrg.scenario import LIFECYCLE_COSTS, MONETARY_INPUTS

PROFILE_DEFAULTS = {
    "load_factor": 0.60,
    "fuel_price_gbp_per_mwh": 24.0,
    "carbon_price_gbp_per_tonne": 65.0,
    "co2_transport_storage_gbp_per_tonne": 10.0,
    "hours_in_year": 8760.0,
}
COST_LABELS = {
    "capital_gbp": "Capital",
    "fixed_opex_gbp": "Fixed O&M",
    "variable_opex_gbp": "Variable O&M",
    "fuel_gbp": "Fuel",
    "carbon_emissions_gbp": "Carbon emissions",
    "major_maintenance_gbp": "Major maintenance",
    "decommissioning_gbp": "Decommissioning",
    "residual_value_gbp": "Residual value",
    "carbon_transport_storage_gbp": "CO₂ transport and storage",
}


def read_profiles(upload):
    """Read any subset of the supported annual scenario profiles."""
    frame = pd.read_csv(upload)
    fields = frame.columns.drop("year", errors="ignore")
    if (
        "year" not in frame
        or fields.empty
        or set(fields) - (PROFILE_DEFAULTS.keys() | {"actual_operating_hours"})
    ):
        raise ValueError("Use the annual profile template for the column names.")
    year = pd.to_numeric(frame["year"], errors="raise")
    if year.isna().any() or not (year.mod(1) == 0).all():
        raise ValueError("The year column must contain whole years.")
    frame.index = year.astype(int)
    return {name: pd.to_numeric(frame[name], errors="coerce") for name in fields}


def scenario_inputs(key, start, lifetime, availability):
    row = st.columns(2)
    load = row[0].number_input(
        "Load during available hours (%)", 0.0, 100.0, 60.0, key=f"{key}_load"
    )
    fuel = row[1].number_input("Fuel (£/MWh HHV)", value=24.0, key=f"{key}_fuel")
    row = st.columns(2)
    carbon = row[0].number_input("Carbon (£/tCO₂)", value=65.0, key=f"{key}_carbon")
    storage = row[1].number_input(
        "CO₂ transport and storage (£/t)", value=10.0, key=f"{key}_storage"
    )
    hours = st.number_input("Hours per year", 1, 8784, 8760, key=f"{key}_hours")
    values = dict(zip(PROFILE_DEFAULTS, (load / 100, fuel, carbon, storage, hours)))
    if st.checkbox("Bill variable O&M on actual operating hours", key=f"{key}_actual"):
        values["actual_operating_hours"] = st.number_input(
            "Actual operating hours per year",
            min_value=0.0,
            value=hours * availability / 100,
            key=f"{key}_actual_hours",
        )
    else:
        st.caption("Variable O&M uses equivalent full-load hours.")
    with st.expander("Annual profiles"):
        st.caption(
            "Uploaded columns override the constant values above. Use load factors from 0 to 1."
        )
        template = pd.DataFrame(
            values, index=pd.RangeIndex(start, start + lifetime, name="year")
        )
        st.download_button(
            "Download profile template",
            template.to_csv(),
            "annual-profile.csv",
            "text/csv",
            key=f"{key}_template",
        )
        upload = st.file_uploader("Annual profile CSV", type="csv", key=f"{key}_upload")
    try:
        if upload is not None:
            values.update(read_profiles(upload))
        return Scenario(**values)
    except (ValueError, TypeError) as exc:
        st.error(str(exc))
        return None


def copy_comparison_defaults():
    """Start an editable comparison from the base case's constant inputs."""
    if not st.session_state.copy_base:
        for field in (
            "load",
            "fuel",
            "carbon",
            "storage",
            "hours",
            "actual",
            "actual_hours",
        ):
            if f"base_{field}" not in st.session_state:
                continue
            st.session_state[f"comparison_{field}"] = st.session_state[f"base_{field}"]


st.set_page_config(page_title="LCOE Scenario Lab", page_icon="⚡", layout="wide")
st.title("LCOE Scenario Lab")
st.caption(
    "Compare the lifetime cost of generating energy under two sets of assumptions."
)

with st.sidebar:
    st.header("Plant and finance")
    start = st.number_input("First operating year", 1900, 2300, 2030)
    lifetime = st.number_input("Operating life (years)", 1, 100, 25)
    capacity = st.number_input("Net capacity (MW)", min_value=0.01, value=700.0)
    efficiency = st.number_input("HHV efficiency (%)", 0.01, 100.0, 55.0)
    availability = st.number_input("Availability (%)", 0.0, 100.0, 91.0)
    with st.expander("Capital and operating costs", expanded=True):
        st.caption("Capital spend by year (£m)")
        capex = st.data_editor(
            pd.DataFrame({"Year": [2028, 2029], "Spend (£m)": [200.0, 280.0]}),
            column_config={
                "Year": st.column_config.NumberColumn(
                    min_value=1800, max_value=2400, step=1, required=True
                ),
                "Spend (£m)": st.column_config.NumberColumn(
                    min_value=0.0, required=True
                ),
            },
            num_rows="dynamic",
            hide_index=True,
            key="capital_schedule",
        )
        fixed = st.number_input("Fixed O&M (£m/year)", min_value=0.0, value=12.0)
        variable = st.number_input(
            "Variable O&M (£/billable hour)", min_value=0.0, value=350.0
        )
    with st.expander("Carbon, discounting and capture"):
        intensity = st.number_input(
            "Fuel carbon intensity (tCO₂/MWh HHV)",
            min_value=0.0,
            value=0.185,
            format="%.3f",
        )
        capture = st.number_input("Carbon capture (%)", 0.0, 100.0, 0.0)
        base_year = st.number_input("Discount base year", 1800, 2400, 2029)
    with st.expander("Whole-life costs"):
        events = st.data_editor(
            pd.DataFrame(
                {
                    "Type": pd.Series(dtype=str),
                    "Year": pd.Series(dtype=int),
                    "Amount (£m)": pd.Series(dtype=float),
                }
            ),
            num_rows="dynamic",
            hide_index=True,
            column_config={
                "Type": st.column_config.SelectboxColumn(
                    options=[COST_LABELS[name] for name in LIFECYCLE_COSTS],
                    required=True,
                ),
                "Year": st.column_config.NumberColumn(
                    min_value=1, max_value=9999, step=1, required=True
                ),
                "Amount (£m)": st.column_config.NumberColumn(
                    min_value=0.0, required=True
                ),
            },
        )
    base_rate = st.number_input("Base discount rate (%)", -99.0, 100.0, 8.0)
    finance_options = {}
    if st.checkbox("Apply inflation"):
        inflation = st.number_input("Inflation rate (%)", min_value=-99.0, value=2.0)
        price_year = st.number_input("Price base year", value=base_year)
        price_basis = st.selectbox("Default monetary input basis", ["real", "nominal"])
        discount_basis = st.selectbox("Discount rate basis", ["nominal", "real"])
        exception_basis = "nominal" if price_basis == "real" else "real"
        exceptions = st.multiselect(
            f"Inputs already in {exception_basis} terms", list(MONETARY_INPUTS.values())
        )
        finance_options = dict(
            inflation_rate=inflation / 100,
            price_base_year=price_year,
            price_basis=price_basis,
            discount_rate_basis=discount_basis,
            price_basis_overrides={name: exception_basis for name in exceptions},
        )

if capex.isna().any().any():
    st.error("Every capital spend row needs a year and an amount.")
    st.stop()
if capex["Year"].duplicated().any():
    duplicates = capex.loc[capex["Year"].duplicated(), "Year"].astype(int).tolist()
    st.error(f"Use one capital spend row per year. Repeated years: {duplicates}.")
    st.stop()

if events.isna().any().any() or events.duplicated(["Type", "Year"]).any():
    st.error("Enter one complete row per whole-life cost type and year.")
    st.stop()
lifecycle = {
    name: {
        int(year): amount * 1_000_000
        for year, amount in events.loc[
            events.Type == COST_LABELS[name], ["Year", "Amount (£m)"]
        ].itertuples(index=False, name=None)
    }
    for name in LIFECYCLE_COSTS
}

plant = PlantSpec(
    capacity_mw=capacity,
    efficiency=efficiency / 100,
    start_year=start,
    lifetime_years=lifetime,
    availability=availability / 100,
    capital_cost_gbp={
        int(year): cost * 1_000_000
        for year, cost in capex.itertuples(index=False, name=None)
    },
    fixed_opex_gbp=fixed * 1_000_000,
    variable_opex_gbp_per_hour=variable,
    fuel_carbon_intensity_t_per_mwh=intensity,
    carbon_capture_rate=capture / 100,
    **lifecycle,
)

base, comparison = st.columns(2)
with base:
    st.subheader("Base case")
    base_case = scenario_inputs("base", start, lifetime, availability)
with comparison:
    st.subheader("Comparison")
    copy_base = st.checkbox(
        "Use base operating assumptions",
        value=True,
        key="copy_base",
        on_change=copy_comparison_defaults,
    )
    alternative = (
        base_case
        if copy_base
        else scenario_inputs("comparison", start, lifetime, availability)
    )
    same_rate = st.checkbox("Use base discount rate", value=True)
    alt_rate = (
        base_rate
        if same_rate
        else st.number_input("Comparison discount rate (%)", -99.0, 100.0, 8.0)
    )

cases = {
    "Base case": (base_case, base_rate),
    "Comparison": (alternative, alt_rate),
}
results = {}
for name, (case, rate) in cases.items():
    if case is not None:
        try:
            results[name] = calculate_lcoe(
                plant,
                case,
                FinancialAssumptions(base_year, rate / 100, **finance_options),
            )
        except ValueError as exc:
            st.error(f"{name}: {exc}")

if results:
    st.header("Lifetime cost")
    if finance_options:
        st.caption(f"Flat nominal tariff · price base year {price_year}")
    metric_columns = st.columns(len(results))
    base_result = results.get("Base case")
    for column, (name, result) in zip(metric_columns, results.items()):
        delta = None
        if name == "Comparison" and base_result is not None:
            delta = (
                f"£{result.lcoe_gbp_per_mwh - base_result.lcoe_gbp_per_mwh:+,.2f}/MWh"
            )
        column.metric(
            name, f"£{result.lcoe_gbp_per_mwh:,.2f}/MWh", delta, delta_color="inverse"
        )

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

    st.header("Annual cashflows")
    case_name = st.selectbox("Scenario", list(results))
    chosen = results[case_name]
    ledger = chosen.annual_cashflows.join(chosen.annual_lcoe_gbp_per_mwh)
    st.dataframe(ledger, width="stretch")
    st.download_button(
        "Download cashflows CSV",
        ledger.to_csv(),
        f"{case_name.lower().replace(' ', '-')}-cashflows.csv",
        "text/csv",
    )
    st.caption("Annual LCOE is blank in years with no generation.")
