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

.. _portfolio-batch:

Calculate a portfolio
---------------------

A manifest names each case once. Each member uses the same engine as
``lconrg run``. Results retain declaration order. The command does not
aggregate or rank cases, since the hurdle, monetary basis and delivery
period can differ. Use :func:`~lconrg.compare_results` to check a pair
before showing differences.

For a runnable illustration from the repository root, use the
`ten-technology manifest <https://github.com/rossmoffat/lconrg/blob/master/samples/portfolio/ten-technologies.json>`_.
Its simplified costs and operating lives demonstrate input handling.
They are unsuitable for investment decisions.

.. code-block:: console

   $ lconrg portfolio samples/portfolio/ten-technologies.json
   $ lconrg portfolio samples/portfolio/ten-technologies.json --json --csv annual.csv

To build a smaller manifest, save the following as ``portfolio.json`` next
to an existing ``plant.json`` case and a ``gas.csv`` forecast covering 2030
and 2031 (see :ref:`shared-market-forecast`).

.. code-block:: json

   {
     "financial": {"base_year": 2024, "discount_rate": 0.06,
                   "discount_rate_basis": "real", "price_base_year": 2024},
     "markets": {"central": "gas.csv"},
     "cases": {
       "peaker": {
         "plant": {"capacity_mw": 50, "efficiency": 0.4,
                   "start_year": 2030, "lifetime_years": 2},
         "market": "central",
         "scenario": {"load_factor": {"2030": 0.12, "2031": 0.18}}
       },
       "alternative": {
         "case_file": "plant.json",
         "scenario": {"load_factor": 0.45},
         "financial": {"discount_rate": 0.07}
       }
     }
   }

* ``cases`` is a nonempty object. Use unique printable names without
  surrounding whitespace. Names beginning with ``=``, ``+``, ``-`` or ``@``
  are rejected to protect spreadsheet exports.
* Supply either an inline ``plant`` or a ``case_file`` with the three standard
  case sections. Manifest paths are relative to the manifest. A CSV
  reference inherited from a saved case stays relative to that case.
* Financial fields are applied in order from the saved file, optional
  shared ``financial``, then member ``financial``. Member ``scenario`` fields
  replace saved scenario fields. Each replacement covers the whole field,
  including nested schedules or dated settings. A plant hurdle still takes
  precedence unless ``use_common_discount_rate`` is true. To impose one rate,
  set this flag, rate and basis in shared finance and omit member overrides.
* Select a named CSV from ``markets`` using ``market``, or use
  ``scenario.market_data_csv``. Supplying both is an error. Omit both for
  inline prices. Each plant uses only its operating years. A price supplied
  by both the CSV and the scenario is rejected.

In Python, pass a manifest path directly or inspect the resolved cases first.

.. code-block:: python

   from lconrg import calculate_portfolio, load_portfolio

   entries = load_portfolio("samples/portfolio/ten-technologies.json")
   results = calculate_portfolio(entries)
   for name, member in results.items():
       print(name, member.result.lcoe_gbp_per_mwh, member.hurdle_source)
   ledger = results["gas-engine"].result.annual_cashflows
   selected = calculate_portfolio({"one": entries["solar"].case})

``--json`` adds effective ``finance`` and ``provenance`` to each single-case
summary. The source maps record explicitly supplied fields before the
engine applies plant and market conventions. ``hurdle_source`` identifies
the applied rate's origin. The market metadata describes the imported
price columns. Python exposes the complete inputs via ``member.entry.case``
and the selected prices via ``member.entry.market_profile``.

``--csv`` writes one ledger with a ``case`` column. For an entirely dated
portfolio, add ``--inflation-audit-csv audit.csv`` or use
``include_inflation_audit=True`` in Python. Use distinct new output paths.
An invalid member stops the batch before any export is published.

Add project DCFs to a portfolio
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Add a ``dcf`` object to each member that needs an annual pre-tax project
valuation. Supply its ``currency`` and explicit year-to-amount schedules in
that currency's major units. The accepted schedules are ``revenue``,
``operating_costs``, ``capex``, ``major_maintenance``, ``decommissioning``
and ``residual_value``. Omitted schedules contribute zero. Members without
a project keep their LCOE results and have no DCF summary or ledger rows.

The project can supply its own ``base_year`` and ``discount_rate``. Otherwise,
the resolved case's annual base year and effective hurdle apply, including
the plant override where applicable. For member cases with dated finance,
provide an explicit annual DCF base year. Supply project costs and receipts
directly. The DCF uses the supplied scalar rate and schedules without LCOE
cost or forecast conversion, CPI, FX, tax, financing or aggregation.

Set ``dcf.cash_flow_basis`` to ``real`` or ``nominal`` to check the basis of
every project receipt and outlay. Express real amounts in one common price
base before loading them. An inherited plant hurdle uses the plant's declared
rate and basis. If the hurdle comes from financial assumptions, supply both
``discount_rate`` and ``discount_rate_basis`` in the same effective layer
(case file, shared manifest assumptions or member assumptions). Override the
hurdle in ``dcf`` by supplying both fields there. A missing or incompatible
basis raises an error. Legacy manifests that omit the DCF basis fields
continue to use the supplied rate with an unspecified cash-flow basis.

.. code-block:: console

   $ lconrg portfolio samples/portfolio/project-dcf.json --dcf --json --dcf-csv dcf.csv

``--dcf`` adds a ``dcf`` object with currency, base year, rate and NPV to
the JSON for each participating member. ``--dcf-csv`` also enables DCF and
writes the annual project ledger with case and currency columns. It accepts
a distinct new path and can run alongside ``--csv``, which writes the LCOE
ledger. When ``--replay-manifest`` captures a run with DCF enabled, ``replay``
recalculates those same project results and accepts ``--dcf-csv`` for export.
Basis-checked projects also report ``cash_flow_basis``, ``discount_rate_basis``
and ``discount_rate_source`` in the JSON ``dcf`` object. The source identifies the
layer that supplied the paired rate and basis. The text report shows the same
conventions and decimal rate. In Python the resolved ``entry.dcf_project`` holds
the rate and both basis fields, and the portfolio result exposes
``dcf_discount_rate_source``.

.. code-block:: python

   from lconrg import calculate_portfolio

   results = calculate_portfolio("samples/portfolio/project-dcf.json", include_dcf=True)
   project = results["gb-wind"].dcf
   assert project is not None
   print(project.currency, project.npv)
   print(project.annual_cashflows)

The example uses synthetic cash flows. The GBP project discounts
:math:`-100 + 66/1.1 + 60.5/1.1^2 = 10`. The EUR member overrides the
shared discount rate with zero, giving :math:`-80 + 100 - 15 = 5`.

Run DCF without an LCOE
~~~~~~~~~~~~~~~~~~~~~~~

For a DCF-only member, supply just its ``dcf`` section, including its own
``base_year`` and ``discount_rate``. With no plant or case file, the member
uses these explicit DCF inputs. Run the manifest with ``--dcf`` or
``--dcf-csv``. In Python, use
``PortfolioEntry(dcf_project=project)`` with ``include_dcf=True``.

A valid plant case with zero lifetime generation can still have project
receipts, such as contracted capacity payments. When its DCF is enabled,
the batch reports the project NPV and leaves LCOE unavailable. The CLI
shows “LCOE not calculated” for both this case and a DCF-only member.
Positive generation with zero discounted costs produces a numeric zero.

In Python, ``PortfolioResult.lcoe_status`` gives ``"calculated"``,
``"not_requested"`` (DCF-only) or ``"unavailable"`` (zero generation).
The last two have ``result=None``. JSON uses ``"lcoe_gbp_per_mwh": null``
with the corresponding ``lcoe_status`` when the value is absent. Calculated
members retain their existing numeric fields. LCOE CSV and inflation audit
exports contain rows only for calculated LCOE results. The DCF CSV still
includes the project ledger whenever DCF was evaluated. Replay preserves
the member inputs and recorded request, reproducing the same reports.

.. code-block:: console

   $ lconrg portfolio samples/portfolio/annual-metric-status.json --dcf
   $ lconrg portfolio samples/portfolio/annual-metric-status.json --json --dcf-csv dcf.csv
   $ lconrg portfolio samples/portfolio/annual-metric-status.json --dcf --replay-manifest replay.json
   $ lconrg replay replay.json --json

See :ref:`annual-metric-status` for the sample's expected results.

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

**Read the CLI tariff labels**

The price base year is the purchasing-power year of real inputs. The
discount base year is the year to which cashflows are discounted. They can
differ.

* **Inflation-linked break-even** is a base-year price in £/net MWh. The
  CLI uses this label when no inflation conversion is requested, the
  contributing inputs are real in a named price year and the discount rate
  is marked real.
* **Flat nominal break-even** is a fixed £/net MWh payment with no annual
  uplift. A numeric ``inflation_rate`` (including zero) selects this
  calculation. The discount rate defaults to nominal; set
  ``discount_rate_basis`` to ``"real"`` to convert it to a nominal rate.
  Real inputs are escalated; already-nominal inputs are not.
* If the CLI cannot verify the basis, it still shows the existing result but
  labels it unspecified or inconsistent. ``--compare`` displays both
  results, but shows no differences for unverified or unlike bases,
  different real price years or different discount base years. Existing JSON
  and CSV output is unchanged; neither contains calculated comparison deltas.

For example, take a plant producing exactly 1 net MWh per year in 2025 and
2026 and costing £100 per year in 2024 money. Run one case with
``base_year: 2024``, ``price_base_year: 2024``, ``discount_rate: 0.08`` and
``discount_rate_basis: "real"``. For the other case add
``inflation_rate: 0.02``, then run
``lconrg run real.json --compare flat.json``. The indexed break-even is
£100/net MWh in 2024 prices, paying £102 and £104.04 in cash. The flat
nominal break-even is £102.97/net MWh each year. The cost PV is £178.33
using either the real or the nominal (10.16%) rate, but the discounted
revenue per £1 of tariff differs. Neither lifetime tariff on its own prices
a shorter contract.

**Keep plant, market and portfolio assumptions separate**

Set ``financial.reporting_price_base_year`` to opt in to source-specific
pricing. For example, merge these fields into the corresponding sections:

.. code-block:: json

   {
     "plant": {
       "price_basis": "real",
       "price_base_year": 2022,
       "price_base_year_overrides": {"fixed_opex_gbp": 2023},
       "discount_rate": 0.08,
       "discount_rate_basis": "real"
     },
     "financial": {
       "base_year": 2024,
       "price_base_year": 2021,
       "reporting_price_base_year": 2024,
       "discount_rate": 0.06,
       "discount_rate_basis": "real",
       "inflation_rate": 0.02
     }
   }

If the attached market CSV specifies real 2020 prices, that applies only to
its supplied price columns. The plant's 2022 prices apply to its costs
except fixed O&M, which uses 2023. Other inline prices can use the financial
fallback year (2021 here). Set ``plant.price_basis_overrides`` for individual
plant costs already in nominal pounds. Do not specify a price year for a
nominal market curve; its rows are already expressed in their own year's
pounds.

All cases discount to ``financial.base_year``. The 8% real plant hurdle takes
precedence unless you explicitly choose a common benchmark, using
``financial.use_common_discount_rate: true`` with the shared rate and its
real/nominal convention. A full JSON case with a plant hurdle may omit the
shared rate if common benchmarking is off.

With inflation off, every contributing cost must already be real in the
specified reporting year. No rebasing is guessed. With inflation on, each
real cost is escalated from its own base year and the result is a flat
nominal tariff, not a price expressed in the reporting year's pounds.
The CLI's JSON and Python result expose ``pricing_metadata`` in this mode.
Older case files without source-specific pricing retain their existing
behaviour, including legacy validation of CSV and case price dates.

**Use monthly price dates and financial-year cash flows**

For new dated cases, give each plant a ``price_base_date`` such as
``"2023-12"``, and/or set ``price_base_date_overrides`` by cost-input name.
Financial ``price_base_date_overrides`` supply inline assumptions. In a market
CSV, add the optional ``price_base_date`` column (YYYY-MM). Keep the
``price_base_year`` column header, leaving its values blank if the date is
given. A market date applies only to prices from that CSV. In dated mode a
year-only real cost input means **December** of its stated price year.
An individual plant cost's year or month override takes precedence over
the plant-wide default. If the same cost has both a year and a month
override, the more precise month takes precedence.

Add a ``dated`` object to the case's financial section:

.. code-block:: json

   {
     "valuation_date": "2023-12-31",
     "reporting_price_date": "2023-12",
     "year_end": "03-31",
     "first_operating_date": "2024-01-01",
     "inflation_forecast": {"2024": 0.02, "2025": 0.022}
   }

The valuation date must fall in the shared ``financial.base_year``. Year
labels identify the year a period **ends**: 2024 with a 31 March year end
covers 1 April 2023 through 31 March 2024. Use ``"12-31"`` for calendar
years. All ledger amounts settle at period end and are discounted using
actual days divided by 365.25. The optional first operating date must fall
within the first labelled operating period. Its actual-day fraction
prorates generation, operating costs and capacity-years; it never prorates
a capital or lifecycle schedule. ``lifetime_years`` counts labelled
periods, including a first stub. Annual prices and schedules are keyed to
those labels and are not reaggregated from monthly dispatch.

Use ``lconrg uk-cpi > uk-cpi.json`` to download and pin monthly ONS
`all-items CPI D7BT <https://www.ons.gov.uk/economy/inflationandpriceindices/timeseries/d7bt/mm23>`_.
Paste that JSON object under ``financial.dated.inflation_actuals``. The
command can also convert a saved ONS response with ``--from-file``; normal
case calculations never make a network request. The snapshot identifies
the published vintage and includes the actual monthly observations. Missing
historical months are errors.

The forecast is separate: supply a single annual fraction or a schedule
of calendar year to annual fraction. Use ``dated.inflation_forecast`` in place
of the legacy ``inflation_rate``. The month after the last published
observation compounds at the corresponding annualised forecast rate to
the power of 1/12. With no actual data, forecast-only cases index from the
earliest required month. The dated calculation uses each cost's own price
month and the CPI of its payment month; already-nominal prices are not
inflated again. A real hurdle is converted into period-specific nominal
discount factors using the same index. If neither actuals nor forecast is
provided, prices must already be real in the reporting month.

The CLI and Python expose provenance through ``pricing_metadata``, and
cash-flow CSVs include ``payment_date_ordinal`` (Python date ordinal, 1 =
0001-01-01). Existing undated cases still use the legacy method.

**Audit the CPI uplift by period and cost**

.. code-block:: console

   lconrg run case.json --csv cashflows.csv --inflation-audit-csv inflation-audit.csv

The second CSV is opt-in and requires a dated case. It groups nonzero cost
lines by period end and effective price base month. It shows the ISO period
start and payment dates, the two CPI levels and their sources (actual,
forecast or forecast anchor), the actuals vintage, and the multiplier used.
Cost-line names match the cash-flow CSV columns. Nominal lines are grouped
separately with a multiplier of one and no CPI uplift; dated real cases
without a CPI path identify that no CPI was required. Periods with no costs
have no audit rows. In a comparison both cases must be dated. The existing
cash-flow CSV and summary JSON are unchanged.

In Python pass include_inflation_audit=True to calculate_lcoe and read
result.inflation_audit for the same factors.

**Read both break-even tariffs**

Source-aware cases with an inflation curve return both tariffs from one
discounted cost ledger. The existing headline is still the flat nominal
tariff in an inflation-enabled case. The additional ``tariffs`` object in
the CLI JSON and Python result contains:

* ``flat_nominal_gbp_per_mwh``: the same cash price in every payment period.
* ``inflation_linked_gbp_per_mwh``: the starting price in
  ``reporting_price_date`` pounds, uplifted by the same index at every payment.
* The shared discounted cost and both discounted revenue weights. These
  allow reconciliation: each tariff multiplied by its own revenue weight
  equals that same present value.

The indexed revenue weight multiplies each year's net MWh by both the
nominal discount factor and the index ratio from reporting date to payment.
Neither tariff assumes the other one's revenue timing. Undated source-aware
cases can use a flat annual rate; cases without an inflation curve do not
get a second tariff. Legacy inputs and JSON remain unchanged. Studio shows
the pair on Focus and in frozen Briefs. In Matrix, select which tariff to
rank; comparisons require the same valuation date and, for an indexed
tariff, the same reporting price date.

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
