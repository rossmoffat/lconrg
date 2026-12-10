Usage
=====

Python API
----------

The scenario API keeps plant specifications, operating assumptions and
discounting separate:

* :class:`~lconrg.PlantSpec` holds the plant's capacity, efficiency,
  lifetime and costs.
* :class:`~lconrg.Scenario` holds operating assumptions such as load factor
  and fuel, carbon and CO₂ storage prices.
* :class:`~lconrg.FinancialAssumptions` holds the discount rate, the
  discount base year and optional inflation settings.

:func:`~lconrg.calculate_lcoe` returns an :class:`~lconrg.LCOEResult` with the
lifetime LCOE, a cost breakdown, the annual cashflow ledger and annual LCOE.

Operating assumptions can be a single value applied to every operating
year, or a mapping (or pandas Series) of year to value. A mapping must cover
each operating year exactly once. Capital and whole-life cost schedules can
be sparse. Years can be integers, :class:`datetime.date` objects or
:class:`numpy.datetime64` values. Costs are in GBP and generation in MWh.

Command line
------------

Installing LCONRG adds an ``lconrg`` command:

.. code-block:: console

   $ lconrg demo                  # compare the example plant at two fuel prices
   $ lconrg wizard                # build a case interactively
   $ lconrg example > base.json   # write an editable JSON case
   $ lconrg run base.json --compare alternative.json --csv cashflows.csv

JSON cases use the same field names and units as the Python API. Fractions
such as load factor and discount rate are written as decimals, and any
constant operating assumption can be replaced by a mapping of year to value.

.. click:: lconrg.cli:main
   :prog: lconrg
   :nested: full

.. _shared-market-forecast:

Share an annual market forecast
-------------------------------

A market CSV holds annual prices for reuse across plants. Each case selects
its own operating years. For example, create a directory with these files:

.. code-block:: text

   cases/
   ├── base.json
   └── forecasts/
       └── central.csv

Save this UTF-8 CSV as ``cases/forecasts/central.csv``:

.. code-block:: text

   year,price_basis,price_base_year,fuel_price_gbp_per_mwh,carbon_price_gbp_per_tonne
   2030,real,2025,20,65
   2031,real,2025,22,70

Each fuel price is in GBP per MWh of fuel. Each carbon price is in GBP per
tonne of emitted CO₂. To include the cost per tonne of captured CO₂, add
``co2_transport_storage_gbp_per_tonne``. Include at least one of these price
columns. Zero and negative prices are valid.

Choose one monetary basis for every price in the file. Here the 2031 fuel
price of 22 is expressed in 2025 pounds. For a forecast in each operating
year's pounds, put ``nominal`` in every ``price_basis`` cell and leave every
``price_base_year`` cell empty. Keep both column headers in either case.

**Run a case from the CLI**

Save this complete case as ``cases/base.json``:

.. code-block:: json

   {
     "plant": {
       "capacity_mw": 10, "efficiency": 0.5,
       "start_year": 2030, "lifetime_years": 2,
       "fuel_carbon_intensity_t_per_mwh": 0.185
     },
     "scenario": {
       "load_factor": 0.6,
       "market_data_csv": "forecasts/central.csv"
     },
     "financial": {
       "base_year": 2029, "discount_rate": 0.05,
       "inflation_rate": 0.02, "price_base_year": 2025
     }
   }

From the directory containing ``cases/``, run:

.. code-block:: console

   $ lconrg run cases/base.json
   $ cp cases/base.json cases/alternative.json

In ``alternative.json``, change ``start_year`` to 2031 and ``lifetime_years``
to 1. Compare the plants and export their cashflows:

.. code-block:: console

   $ lconrg run cases/base.json --compare cases/alternative.json --csv cashflows.csv

Each JSON file resolves its forecast path relative to its own directory.
The comparison plant uses just the 2031 prices. Provide one row per operating
year and a finite value for each included price. Years may appear in any
order. Construction and decommissioning years outside operations need no
prices. A price supplied by CSV must be omitted from the case's ``scenario``
section, including when the inline price is zero. Other prices keep their
case values or defaults.

The CSV declares the basis of the imported prices. The case controls
inflation and discounting. In this example the engine escalates real prices
from 2025 at 2% per year and discounts cashflows to 2029. Nominal prices
are already expressed in each year's pounds. Loading a forecast never turns
inflation on. When the case specifies a real price base year, a real forecast
must use that same year. Set ``financial.price_base_year`` explicitly when
enabling inflation with other real costs. To reproduce a calculation after
a forecast update, keep the JSON and its referenced CSV together in version
control.

**Use the same forecast from Python**

Read the complete case with :func:`~lconrg.load_case`:

.. code-block:: python

   from lconrg import calculate_lcoe, load_case

   case = load_case("cases/base.json")
   result = calculate_lcoe(case.plant, case.scenario, case.financial)
   print(result.lcoe_gbp_per_mwh)

When your plant and assumptions already exist in Python, load the CSV
directly. Applying the forecast returns the scenario and financial
assumptions to pass to the calculator:

.. code-block:: python

   from lconrg import (
       FinancialAssumptions, PlantSpec, Scenario, calculate_lcoe, load_market_profile,
   )

   plant = PlantSpec(
       capacity_mw=10, efficiency=0.5, start_year=2030, lifetime_years=2,
       fuel_carbon_intensity_t_per_mwh=0.185,
   )
   forecast = load_market_profile(
       "cases/forecasts/central.csv",
       start_year=plant.start_year,
       lifetime_years=plant.lifetime_years,
   )
   scenario, financial = forecast.apply(
       Scenario(load_factor=0.6),
       FinancialAssumptions(
           base_year=2029, discount_rate=0.05, inflation_rate=0.02,
           price_base_year=2025,
       ),
   )
   result = calculate_lcoe(plant, scenario, financial)
   print(result.lcoe_gbp_per_mwh)

You may also pass an open text or binary stream to
:func:`~lconrg.load_market_profile`. Applying the profile replaces the scenario
prices represented by CSV columns. Fields absent from the file retain their
existing values. An incompatible explicit field-basis override or real price
base year raises an error.

Streamlit app
-------------

From a clone of the repository, run:

.. code-block:: console

   $ uv run --locked --group app streamlit run streamlit_app.py

Start from the example plant, adjust the base and comparison cases, and
review their LCOE and cost components. You can upload year-by-year
operating profiles from a CSV template, and download either case's annual
cashflows.

For a market forecast, set the plant's operating window and upload the same
file under **Market forecast CSV** in the base case. Review the selected
years, units and monetary basis. To compare different operating assumptions,
turn off **Use base operating assumptions** and select **Use base market
forecast**. Clear that selection to upload a separate comparison forecast.
The existing **Annual profile CSV** accepts load factor and hours. Give
each market price a single source when using both upload controls.
