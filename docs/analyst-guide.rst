Analyst guide
=============

Start with the :doc:`quick-start` for a working command. The annual project
DCF examples and shared-cost controls are available from v2026.12.19.1.
The pinned v2026.12.19 baseline in the quick start covers the LCOE workflow,
including the plant cost breakdown and tariff outputs on compatible inputs.

Choose the measure for the decision
------------------------------------

* **Lifetime LCOE (GBP/net MWh)** gives the level price that recovers
  the included lifetime costs over the plant's net electricity output
  at the assumed hurdle. Use it to compare the cost of producing
  electricity on a common basis. It omits project revenue and therefore
  cannot establish project profitability.
* **Dispatch cost (GBP/net MWh)** asks what one more MWh costs at the assumed
  operating point. In this plant model, use variable O&M, fuel, carbon and
  CO₂ transport and storage for the period. Fixed O&M and capital do not
  change with that MWh. A lifetime weighted cost breakdown can hide a
  high- or low-cost year. The annual inputs also leave hourly constraints
  such as start-up and ramping outside the comparison.
* **Annualised capital + fixed O&M (GBP/kW-year)** spreads the present
  value of those two cost lines over discounted plant capacity-years.
  Use it to compare fixed cost burdens. It excludes fuel, other running
  costs and lifecycle items such as decommissioning and residual value.
* **Project NPV (for example GBP or EUR)** adds discounted receipts and
  subtracts discounted outlays at the specified valuation year and hurdle.
  Use it to test the economics of the supplied revenue and cost scenario.
  Annual project DCF is pre-tax and unlevered. It does not model debt
  service, tax, equity returns or within-year settlement. It is unsuitable
  for lender use.
* **Project break-even energy price (currency/net MWh)** is the price for
  the energy stream that makes project NPV zero after other receipts.
  **Project break-even capacity price (currency/billed kW-year)** does
  the same for the capacity stream being priced, retaining energy and
  other receipts. It uses eligible billed kW after de-rating and any
  proration, over the paid contract term. The numerator still includes
  the project's full remaining cash requirement. Plant capacity-years in
  the annualised fixed-cost measure answer a different question. Capacity
  can earn revenue in a year with zero generation.

For a comparison, align the metric definition, cost boundary (including
lifecycle items), net output or billed capacity definition, currency, price
basis and real price date. Align the valuation date, period conventions,
delivery or contract horizon and effective hurdle, or show how differences
in these assumptions affect the result. Define load, availability, fuel
basis and other scenario assumptions consistently so differences can be
attributed to the inputs being tested. Treat each portfolio member as a
separate result unless you have explicitly reconciled the bases.

Keep price, valuation and payment separate
------------------------------------------

The **price base** tells you which year's or month's purchasing power a
real amount represents. A **payment year or date** tells you when the cash
is due. The **valuation year or date** tells you where the discounting
puts all those payments for comparison. For example, a 2035 payment can
be quoted in 2024 pounds and valued as of 2030. Use a real hurdle with
cash flows expressed in one common real price base. Use a nominal hurdle
with cash flows already stated in each payment period's money.

When an LCOE case uses inflation conversion, the engine escalates real
costs from their own price bases to their payment periods. Amounts already
in payment-period money stay as supplied. A real hurdle can be converted
using the same inflation assumptions. Annual project DCF takes the price
basis and rate as supplied and checks their compatibility when declared.
Normalize project inputs before submitting them.

The flat nominal tariff pays the same amount per MWh in every period.
An indexed tariff starts at a price in the quote's reference period and
multiplies it by the index ratio at each payment. For the same nominal
cost PV, a flat tariff divides by discounted net MWh. The indexed tariff
divides by net MWh weighted by both the discount factor and the index
ratio. These weights value the receipts from one unit of quoted tariff.
Inflation can change the cash cost schedule and the amount paid per unit
of indexed tariff. It does not change the physical MWh. In a compatible
real calculation, discounted real costs divided by discounted net MWh
give the real tariff. See :doc:`usage` for a worked inflation comparison
and :doc:`methodology` for the lifetime and annual LCOE conventions.

For project break-even, first deduct the present value of the retained
receipts from the cost PV. Divide that remaining value by the discounted
net MWh or billed kW-years, with the supplied index multipliers for an
indexed quote. Retain only receipts outside the stream being repriced.
Use the same index factors when turning the quote back into annual
receipts and check that the repriced NPV is zero. The :doc:`reference`
provides energy and capacity examples with both flat and indexed prices.

Share annual project costs
--------------------------

LCOE uses cost and volume by year. Annual DCF uses cash by year, including
revenue entered separately. Opt into ``shared_annual_costs`` to resolve one
undiscounted GBP cost schedule from the plant and scenario and use it for
both calculations. Enter development and lifecycle spending once. A positive
residual lowers LCOE costs and adds to project cash. Let LCOE value the
costs against the net MWh. Let DCF value those same costs and the supplied
receipts at its own hurdle and valuation year. This is useful when an
assumption such as fuel price needs to flow through to both results.
Supply annual inputs on an explicit basis compatible with the DCF. Leave
the independent DCF cost schedules empty in a shared-cost case. The
:doc:`reference` specifies inputs and how to handle dated LCOE cases.

LCOE's cost inputs and output stay in GBP. An annual DCF uses a single
project currency. For an EUR DCF using shared GBP costs, provide the
source and the EUR-per-GBP factor for each cost-bearing year, consistent
with the declared real or nominal basis. Shared costs are translated
once. Supply all project revenue already in EUR on that same basis.
Keep GBP and EUR NPVs separate unless you translate them on an explicit
common valuation basis. Standalone DCF expects already translated cash.
See :doc:`architecture/dated-fx` for a separate workflow using dated FX.

.. _analyst-split-case:

Compose a single asset from reusable files
-------------------------------------------

Use a split manifest when the same plant or finance assumptions should feed
several saved scenarios. Each manifest selects one case ID and one file for
each of the plant, scenario and finance roles. It can also map receipt IDs
to reusable definition files. The five document formats have their own
``format`` value and require ``schema_version: 1``. The local editor
associations and suffixes are listed in :doc:`json-editor`.

.. code-block:: json

    {
      "format": "lconrg.split-case",
      "schema_version": 1,
      "case": "ccgt",
      "plant_file": "../plants/ccgt.plant.json",
      "scenario_file": "../scenarios/gross.scenario.json",
      "finance_file": "../finance/gbp.finance.json",
      "receipt_files": {
        "merchant": "../receipts/merchant.receipt.json",
        "ancillary": "../receipts/ancillary.receipt.json",
        "capacity": "../receipts/capacity.receipt.json"
      }
    }

* The plant owns rated performance, availability, construction and lifecycle
  cost schedules, their input price bases and the default hurdle and basis.
  The scenario owns load factor, operating hours, inline fuel, carbon and
  storage prices, the optional first operating date and the named market
  and revenue CSV bindings. Select one market ID from ``markets``. The CSV
  can supply multiple prices. A field present in the selected market CSV
  must be absent from the inline scenario.
* Finance owns the reporting and valuation conventions. Set
  ``reporting_price_base_year`` for annual work. For dated inputs supply
  ``financial.dated`` with valuation date, reporting price month, fiscal
  year-end, pinned monthly CPI actuals and forecast growth. Plant cost
  bases belong in the plant file. Finance per-field basis overrides are
  limited to operating prices, and any override for an imported price
  must agree with its CSV. The CSV's effective month and basis follow
  the existing market price conventions. The plant hurdle applies unless
  finance sets ``use_common_discount_rate`` with both a rate and a basis.
* Optional ``dcf`` settings in finance use the existing shared-cost workflow.
  Finance supplies the project currency and cash-flow basis, with any
  explicit DCF hurdle and existing shared-cost valuation settings.
  Annual shared DCF requires costs already on the declared basis. Dated
  shared GBP DCF applies the existing CPI conversion for mixed-basis
  costs. A receipt file owns its stream ID, kind and contract terms.
  The matching scenario ``revenue_sources`` entry supplies the CSV value
  series and source basis. A CSV can supply several bound IDs, each with
  exactly one source. The signed ``market_profit`` convention excludes the
  covered fuel and carbon emissions deductions from project cash. LCOE
  still uses generation costs, including fuel and carbon.

Paths in the split manifest start at its directory. Paths in a scenario
start at that scenario's directory. Each component has a fixed role and
cannot import another component. Duplicate keys, wrong document types,
self-references, unmatched receipt IDs and conflicting settings fail with
source diagnostics. There is no implicit merge. The existing sparse
``--overrides`` workflow can replace fields on the assembled case, including
the selected named market CSV. Every supplied schedule replaces the whole
field, and its replacement CSV path starts at the override file. Existing
refresh limits still apply, including its exclusion of CSV-backed revenue
schedules. Use standalone portfolio measures for those cases.

From a directory outside the checkout, use an installed LCONRG build
containing the split format. Point ``inputs`` to a copy of
``samples/split-case`` and run::

    lconrg run "$inputs/cases/gross.split-case.json" --csv lcoe.csv --json
    lconrg portfolio "$inputs/cases/gross.split-case.json" --dcf-csv dcf.csv \
        --replay-manifest saved.json --json
    lconrg portfolio "$inputs/cases/net.split-case.json" --measure project-npv --json

The equivalent Python entry points are ``load_case`` for LCOE and
``load_portfolio`` or ``calculate_measure`` for the single named entry::

    from pathlib import Path

    from lconrg import calculate_lcoe, calculate_measure, load_case, load_portfolio

    path = Path("/path/to/inputs/cases/gross.split-case.json")
    case = load_case(path)
    lcoe = calculate_lcoe(case.plant, case.scenario, case.financial)
    entries = load_portfolio(path)
    npv = calculate_measure(entries, measure="project-npv")
    print(lcoe.lcoe_gbp_per_mwh, npv.npv)
    print(entries["ccgt"].field_origins)

After moving the copied source directory, run
``lconrg replay saved.json --dcf-csv replayed.csv --json``. The replay uses
the original JSON and CSV bytes and verifies their SHA-256 checksums.
Inspect ``resolved.ccgt`` for the resolved inputs, field origins and effective
pricing conventions. Measure output includes applied receipt basis multipliers.
Replay requires the recorded code and runtime. Store the saved manifest with
the same access controls as the source inputs.

.. _analyst-plant-ledger:

Check the plant ledger
----------------------

Open a Python session with the released v2026.12.19.1 package. This command
creates an isolated environment and needs no repository checkout.

.. code-block:: console

   uv run --no-project --with 'lconrg-uk==2026.12.19.1' --python 3.12 python

Run the one-year example in :func:`lconrg.calculate_lcoe` in that session,
omitting the Python prompts when copying it. At 1 MW,
100 hours, default full availability and 50% load, the plant generates
50 net MWh. At 50% efficiency it uses 100 MWh of fuel. Fuel at £20/MWh
and £2,000 of capital give £4,000 of cost in the valuation year, when the
discount factor is one. LCOE is £80/net MWh. In the same Python session,
reduce availability to 80% and raise load to 62.5% of the available hours.
This keeps the generation and all costs in this example the same.

.. code-block:: python

   from dataclasses import replace

   result = calculate_lcoe(
       replace(plant, availability=0.8),
       replace(scenario, load_factor=0.625),
       finance,
   )
   ledger = result.annual_cashflows
   assert ledger.loc[2030, "generation_mwh"] == 50
   assert ledger.loc[2030, "total_cost_gbp"] == 4_000
   assert result.lcoe_gbp_per_mwh == 80

To reconcile lifetime LCOE in Excel, sum ``discounted_cost_gbp`` and
``discounted_generation_mwh`` over the whole ledger for a single case,
then divide the two totals. Keep construction, idle and post-operation
rows in the sums. The ``--csv`` export described in :doc:`cli-and-json`
contains the annual LCOE column alongside the ledger. A blank annual LCOE
cell means no generation for that row. Zero is a valid calculated result.
The CLI's separate ``--dcf-csv`` export contains project cash flows for
NPV. For a wholly idle plant, use :func:`lconrg.calculate_annual_cashflows`
when you need the cost ledger without an LCOE.

Use the :class:`lconrg.FinancialAssumptions` definition to choose annual
or dated valuation. Dated cases assign costs to each financial period end
and discount from the exact valuation date using actual days divided by
365.25. A 31 March year end labels the period ending in March, so the
period labelled 2030 starts on 1 April 2029. The first operating stub
prorates output and operating costs. Scheduled capital and lifecycle cash
flows keep their full amounts. See the
:ref:`dated input setup and tariff labels <analyst-dated-setup>` for a
worked financial block, index inputs and the inflation-audit export.

.. _annual-sample-arithmetic:

Check the annual sample by hand
-------------------------------

Run this from the repository root after the checkout steps in the
:doc:`quick-start`. JSON keeps the full case names and exposes the LCOE
status. Use new filenames if you add ``--csv`` for the LCOE ledger or
``--dcf-csv`` for the project cash ledger.

.. code-block:: sh

   uv run --locked --python 3.12 lconrg portfolio samples/portfolio/annual-metric-status.json --dcf --json

The sample uses a 2030 valuation year and a 10% real hurdle. Its real
amounts are in 2030 pounds. A 2030 outlay uses a discount factor of one
and a 2031 amount uses 1/1.10.

* ``shared-costs`` pays £120 in 2030 and £12 in 2031. Discount costs and net
  generation to 2030: (120 + 12 / 1.10) / (60 / 1.10) = **£2.40/net MWh**. The £165 receipt leaves £153
  of net operating cash. Its PV less the original outlay is
  153 / 1.10 − 120 = **£19.09 NPV**, rounded. If all receipts were replaced
  by one energy price, £144 in 2031 would make NPV zero, so the strike
  would equal LCOE here. If 2031 instead kept £60 of total energy receipts
  and billed 800 kW for that year, the capacity strike would be
  (144 − 60) / 800 = **£0.105/billed kW-year**. Those last two checks are
  alternative revenue assumptions derived from the same costs.
* ``zero-dispatch`` and ``dcf-only`` each pay £100 and receive £132 the
  following year. A capacity contract billing 800 kW at £0.165/kW-year
  accounts for the £132. NPV is 132 / 1.10 − 100 = **£20**. Both have a
  JSON ``null`` LCOE. ``zero-dispatch`` has a plant but no generation,
  so LCOE is ``unavailable``. ``dcf-only`` has no plant case, so LCOE is
  ``not_requested``.
* ``zero-lcoe`` has 60 net MWh and no costs. The denominator exists,
  so the calculated LCOE is **£0/net MWh**. It has no DCF.

Run the same sample in Python
-----------------------------

From the repository root, run ``uv run --locked --python 3.12 python``
and enter the following. The assertions check the calculated values before
rounding and confirm the missing-metric statuses.

.. code-block:: python

   from math import isclose

   from lconrg import calculate_portfolio

   results = calculate_portfolio(
       "samples/portfolio/annual-metric-status.json", include_dcf=True
   )
   shared = results["shared-costs"]
   assert shared.result is not None and shared.dcf is not None
   assert isclose(shared.result.lcoe_gbp_per_mwh, 2.4, rel_tol=0, abs_tol=1e-12)
   assert isclose(shared.dcf.npv, 210 / 11, rel_tol=0, abs_tol=1e-12)

   for name, status in (
       ("zero-dispatch", "unavailable"),
       ("dcf-only", "not_requested"),
   ):
       member = results[name]
       assert member.result is None and member.lcoe_status == status
       assert member.dcf is not None
       assert isclose(member.dcf.npv, 20, rel_tol=0, abs_tol=1e-12)

   zero = results["zero-lcoe"]
   assert zero.result is not None and zero.result.lcoe_gbp_per_mwh == 0
   assert zero.dcf is None

.. _ccgt-python-dcf:

Reconcile an illustrative CCGT in Python
----------------------------------------

Use the development checkout at
``b9f43c3e2f14c2a4461b31b991da67654b60537e`` and its
`named-capacity manifest <https://github.com/rossmoffat/lconrg/blob/b9f43c3e2f14c2a4461b31b991da67654b60537e/samples/portfolio/named-capacity.json>`_.
The forecasts are illustrative. From that checkout's root, run
``uv run --locked python`` and enter the example. The published
v2026.12.19.1 package has the low-level DCF and capacity solvers, while
``calculate_measure`` and this manifest require the development checkout.

.. code-block:: python

   from math import fsum, isclose

   from lconrg import calculate_measure, calculate_portfolio

   manifest = "samples/portfolio/named-capacity.json"
   member = calculate_portfolio(manifest, include_dcf=True)["ccgt"]
   priced = calculate_measure(
       manifest,
       case="ccgt",
       measure="capacity-break-even",
       target="capacity-contract",
       start_year=2030,
       term_years=15,
       quote_basis="flat",
   )
   assert member.result is not None and member.dcf is not None
   assert priced.base is not None and priced.quote is not None
   assert round(member.result.lcoe_gbp_per_mwh, 2) == 86.28

   ledger = priced.base.annual_cashflows
   pv = fsum(ledger["discounted_net_cash"])
   assert isclose(pv, 122_518_603.98, rel_tol=0, abs_tol=0.01)
   assert isclose(pv, member.dcf.npv, rel_tol=0, abs_tol=0.01)

   quote = priced.quote
   assert quote.billed_kw[2030] == 630_000
   assert tuple(sorted(quote.billed_kw)) == tuple(range(2030, 2045))
   assert isclose(quote.rate_per_kw_year, 2.27969405, rel_tol=0, abs_tol=1e-8)
   assert isclose(quote.repriced_npv, 0, rel_tol=0, abs_tol=0.01)

   indexed = calculate_measure(
       manifest, case="ccgt", measure="capacity-break-even",
       target="capacity-contract", start_year=2030, term_years=15,
       quote_basis="indexed",
   ).quote
   assert indexed is not None and indexed.index_reference_year == 2030
   assert isclose(indexed.rate_per_kw_year, 2.15891444, rel_tol=0, abs_tol=1e-8)
   assert isclose(indexed.repriced_npv, 0, rel_tol=0, abs_tol=0.01)
   assert indexed.assumed_rate_per_kw_year is None

The baseline NPV includes the full forecast at £25 per billed kW-year.
The £2.28 quote is the **full replacement price** in real 2026 GBP for
2030–2044. The original rate still applies in 2045–2054. Read
``priced.npv`` for base forecast NPV and ``quote.repriced_npv`` for the
PV after replacing the selected receipts. Use the full precision of
``quote.rate_per_kw_year`` when reconciling. The £2.15891444 indexed
quote is at the 2030 index reference. The index multipliers convert it to
payment rates in real 2026 GBP. The flat £25 forecast provides no comparable
indexed rate, so the indexed result leaves the forecast comparison empty.

See :ref:`project-dcf-csv` for the Excel reconciliation and
:class:`lconrg.CapacityQuote` for the result fields.

Next steps
----------

* Use :doc:`usage` and :doc:`reference` to set up cases or work with
  the Python API.
* Work through the
  `DESNZ electricity generation cost samples <https://github.com/rossmoffat/lconrg/blob/master/samples/desnz/README.md>`_
  for sourced UK inputs and their assumptions.
* Check the :doc:`international-reference-cases` for independent
  reconciliations and :doc:`architecture/calculation-replay` to save and
  rerun resolved inputs for assurance.

.. _analyst-gross-revenue:

Annual revenue schedules
------------------------

Use ``revenue_data_csv`` on a portfolio member with a named
``annual_receipts`` block and declared DCF basis. Supply one CSV path or an
array of paths relative to the portfolio manifest. Each file uses one
currency and one source price basis. Keep fuel and carbon in the case's
market and cost inputs. Define each receipt's ``kind`` under
``annual_receipts.streams`` and keep capacity terms there. For imported
streams, omit the inline cash or rate and optionally omit ``source``. The
audit takes the source from the CSV. Use separate stream identifiers
for separate contracts, and one energy stream for the model's net output.
Leave ``dcf.revenue`` out of the project.

.. list-table:: Annual revenue CSV headings
   :header-rows: 1
   :widths: 28 21 51

   * - Heading
     - Unit or metadata
     - Rules
   * - ``year``
     - Integer model year
     - Required. One row per year per file. For a dated project, use the
       closing year of the fiscal period.
   * - ``price_basis``
     - ``real`` or ``nominal``
     - Required and identical across all rows.
   * - ``price_base_date``
     - ``YYYY-MM``
     - Either this heading or ``price_base_year`` must appear. For real
       prices a valid date takes precedence over the year and requires a
       dated calculation. An invalid explicit date is an error. Leave
       both values blank for nominal prices.
   * - ``price_base_year``
     - Integer calendar year
     - Required for real prices without an explicit date. In a dated
       project, a year-only source uses December.
   * - ``<stream>_<ccy>``
     - Annual cash in major currency units
     - Supported for ``energy``, ``ancillary``, ``other`` and ``capacity``.
       The value is the full amount even in a partial operating or payment
       year. Energy, ancillary and other profiles for a plant cover every
       operating year. For capacity with billing terms, cover every year with
       positive billed kW and optionally supply residual forecast cash in
       other years. A capacity cash profile without billing terms can specify
       any cash-flow years and supplies no strike denominator.
   * - ``<stream>_<ccy>_per_mwh``
     - Currency per net MWh
     - Energy only. Applied to modelled net generation in each operating
       year. Cover every operating year, including zero-generation years.
   * - ``<stream>_<ccy>_per_kw_year``
     - Currency per billed kW-year
     - Capacity only. Use the configured ``billed_kw`` or contracted MW
       times 1,000, eligibility and paid-year fraction. Supply all years with
       positive billed kW, with optional entries for configured zero-billed
       years. Leave the cell empty for years outside that capacity forecast.

   * - ``market_profit_gbp``
     - Annual GBP total
     - Use the full signed operating-period margin. A partial operating year
       uses the supplied annual total.
   * - ``market_profit_gbp_per_mwh``
     - GBP per net MWh
     - Multiplied by modelled net MWh for the same period. Zero generation
       yields zero market profit.
   * - ``market_profit_gbp_per_installed_mw_year``
     - GBP per installed MW-year
     - Multiplied by installed plant nameplate MW and the operating-year
       fraction. In a dated stub the fraction counts days in operation over
       the fiscal period's days. Cash before operation is zero.

For ``<stream>`` use a lower-case ASCII identifier beginning with a letter.
Digits and single underscores or hyphens may follow. For ``<ccy>`` use
``gbp``, ``eur`` or ``usd``, matching the DCF currency. Choose exactly one
heading per named stream across all files and inline inputs. A blank
value cell supplies no value. Use ``0`` to declare zero. Signed values
are allowed. Ancillary and other streams currently use annual cash.

For an annual GBP case, conversion between annual price bases uses
``financial.inflation_rate``. For dated project NPV, real inputs convert
to nominal GBP using the pinned CPI levels for the source month and the
period-end payment month. Nominal inputs pass through at face value. A
:ref:`dated GBP real-hurdle DCF <dated-real-project-npv>` applies the
payment-specific CPI discount and reports NPV in the requested price month.
The audit includes the source basis, effective year or month,
any superseded legacy year, the applied multiplier and CPI provenance
where applicable. A dated project can combine sourced schedules with
disjoint inline streams on the nominal DCF basis. At least one sourced
schedule is required to use named receipts with dated project NPV.
Non-GBP inputs need to be supplied in the DCF currency
and basis. Capacity break-even supports annual timing. Refresh comparisons
with these schedules remain outside both workflows.

Runnable CCGT
^^^^^^^^^^^^^

The complete `samples/portfolio/gross-revenue/project.json` manifest points
to three source files. The energy and capacity forecasts are in real 2026
GBP and the services and residual capacity forecasts are in nominal GBP.

.. literalinclude:: ../samples/portfolio/gross-revenue/merchant.csv
   :language: text

.. literalinclude:: ../samples/portfolio/gross-revenue/capacity.csv
   :language: text

.. literalinclude:: ../samples/portfolio/gross-revenue/services.csv
   :language: text

To use one shared-basis file, set ``revenue_data_csv`` to ``"single-file.csv"``.
It contains the equivalent nominal cash and rates.

.. literalinclude:: ../samples/portfolio/gross-revenue/single-file.csv
   :language: text

Run the annual capacity quote from the repository root.

.. code-block:: sh

   lconrg portfolio samples/portfolio/gross-revenue/project.json \
     --measure capacity-break-even --target cm_contract --start-year 2027 \
     --term-years 1 --json

Equivalent direct Python inputs use the same stream definitions and plant.
Scalars repeat over operating years for energy, ancillary and other cash.
For capacity with billing terms, a cash scalar repeats in years with
positive billed kW, and a rate scalar applies to the configured billed
years. A cash-only capacity scalar without billing terms uses the plant's
operating years. A DCF-only case without eligible years requires an explicit
profile. Mappings and pandas Series use the same year coverage checks as CSVs.

.. code-block:: python

   from dataclasses import replace
   from pathlib import Path

   from lconrg import RevenueSchedule, calculate_measure, load_portfolio

   portfolio = Path("samples/portfolio/gross-revenue/project.json")
   case = load_portfolio(portfolio)["ccgt"]
   base = calculate_measure(portfolio, measure="project-npv")
   direct = replace(case, revenue_schedules=(
       RevenueSchedule(stream="merchant_power", unit="per_mwh", currency="GBP",
                       price_basis="real", price_base_year=2026, values=80),
       RevenueSchedule(stream="cm_contract", unit="per_kw_year", currency="GBP",
                       price_basis="real", price_base_year=2026, values={2027: 20}),
       RevenueSchedule(stream="ancillary", unit="cash", currency="GBP",
                       price_basis="nominal", values=500_000),
       RevenueSchedule(stream="residual_capacity", unit="cash", currency="GBP",
                       price_basis="nominal", values={2028: 250_000}),
   ))
   assert calculate_measure({"ccgt": direct}, measure="project-npv").npv == base.npv
   assert round(base.npv, 2) == -643_636.36

At reference quantities, 100,000 MWh × £80 plus £500,000 plus
50,000 billed kW-years × £20 gives £9.5m before price-basis conversion.
For this two-year case, 2% annual inflation on the real inputs produces
£9.68m and £9.0732m nominal receipts. Outflows are £10m in 2026 and £4m
in each operating year. Discounting net cash to 2026 at 10% yields
−£643,636.36. The 2027 quote is £34.56 per billed kW-year in the DCF's
nominal basis. Use the returned full precision to replace the original
2027 payment and reconcile to zero NPV within half a penny. The £250,000
2028 capacity receipt and all other streams stay in the valuation.

To test only the energy curve, change ``merchant.csv`` to
``merchant-downside.csv``. The £70/MWh real downside leaves generation,
cost LCOE and the other receipts unchanged, and reduces NPV to
−£2,430,743.80. Export the measure with ``--replay-manifest`` to capture
the manifest and the original CSVs for offline replay.

.. _analyst-market-profit:

Net market profit
^^^^^^^^^^^^^^^^^

Use one of the three ``market_profit_gbp`` forms in the heading table. In
``annual_receipts.streams``, declare ``"market_profit": {"kind": "market_profit"}``.
This declaration covers all of the modelled plant's merchant energy sales
in every operating period, with the fuel and carbon emissions costs of
those same sales already deducted. Submit one form across all files and
direct inputs. Profiles cover exactly the operating years, with zero values
entered explicitly. Leave pre-operation cells blank. A scalar covers all
operating years. A portfolio member using market profit must supply shared
plant costs and a GBP DCF. Gross energy receipts and partial coverage are
errors.

The DCF audit lists the normalized margin, modelled net MWh, installed MW,
operating-year fraction, any applied billing quantity and the fuel and
carbon emissions deductions avoided. The DCF still includes O&M, CO₂
transport and storage, capex and other project costs. Ancillary and capacity
receipts use their own inputs. LCOE and dispatch costs continue to use
modelled fuel and carbon charges. Capacity break-even remains annual, with
the denominator coming from the named capacity contract. Dated project NPV
uses the declared fiscal payment dates and CPI convention.

The runnable `samples/portfolio/market-profit/project.json` control uses
a 200 MW CCGT starting on 2 July 2028. Its first operating period contains
183 of the leap year's 366 days. The plant generates 100,000 net MWh. Gross
sales of £8m at £80/MWh, less £5m for fuel and £1m for carbon emissions,
give a £2m margin. Each of the following files gives that result. Point the
first ``revenue_data_csv`` entry at the file you want to use.

.. literalinclude:: ../samples/portfolio/market-profit/margin-amount.csv
   :language: text

.. literalinclude:: ../samples/portfolio/market-profit/margin-energy.csv
   :language: text

.. literalinclude:: ../samples/portfolio/market-profit/margin-installed.csv
   :language: text

The second entry keeps the £500,000 ancillary forecast and capacity rate
separate. Capacity is billed on 150 contracted MW × two-thirds eligibility
× a 0.5 paid-year fraction, or 50,000 billed kW-years. At £20 per billed
kW-year this pays £1m. Changing the capacity terms leaves the £2m margin
unchanged in this example. The equivalent ``single-file.csv`` bundles the
three nominal streams.

.. literalinclude:: ../samples/portfolio/market-profit/services.csv
   :language: text

.. literalinclude:: ../samples/portfolio/market-profit/single-file.csv
   :language: text

Run the DCF from the repository root.

.. code-block:: sh

   lconrg portfolio samples/portfolio/market-profit/project.json \
     --measure project-npv --json

Use direct Python schedules with the same receipt definitions and costs.
In this example, loading the case supplies those definitions and the
independent services forecasts. Constructing a ``PortfolioEntry`` directly
also accepts the same schedule objects.

.. code-block:: python

   from dataclasses import replace
   from pathlib import Path

   from lconrg import RevenueSchedule, calculate_measure, load_portfolio

   path = Path("samples/portfolio/market-profit/project.json")
   case = load_portfolio(path)["ccgt"]
   other = tuple(s for s in case.revenue_schedules if s.stream != "market_profit")
   for unit, values in (
       ("cash", 2_000_000),
       ("per_mwh", {2028: 20}),
       ("per_installed_mw_year", {2028: 20_000}),
   ):
       margin = RevenueSchedule(stream="market_profit", unit=unit, values=values,
                                currency="GBP", price_basis="nominal")
       inputs = replace(case, revenue_schedules=(margin, *other))
       result = calculate_measure({"ccgt": inputs}, measure="project-npv")
       assert result.receipts["market_profit"]["cash"] == {"2028": 2_000_000}
       assert round(result.npv, 2) == -273_260.97

After £400,000 fixed and £100,000 variable O&M, operating cash including
ancillary and capacity payments is £3m. Discount £3m by a factor of
1.10^(−366/365.25) and deduct £3m capex at valuation for dated NPV of
−£273,260.97. An annual valuation
with the same operating cash and a full 10% discount year gives −£272,727.27.
The annual break-even capacity rate is £26 per billed kW-year.


.. _analyst-review-preview:

Preview a review
----------------

The version 1 review in :file:`samples/review/plants.review.json` plans
independent runs for a CCGT, its delayed variant and a wind asset under two
markets. It explicitly requests LCOE, project NPV and required capacity price.

.. code-block:: console

   uv run --locked lconrg review samples/review/plants.review.json --snapshot review.snapshot.json
   uv run --locked lconrg review review.snapshot.json --replay

The Python entry points return ordinary dictionaries:

.. code-block:: python

   import json
   from pathlib import Path

   from lconrg import capture_review, preview_review, replay_review

   path = Path("samples/review/plants.review.json")
   snapshot = capture_review(path)
   assert preview_review(path) == snapshot["plan"]
   output = Path("review.snapshot.json")
   output.write_text(json.dumps(snapshot), encoding="utf-8")
   assert replay_review(output) == snapshot["plan"]

The review supplies the shared valuation date, reporting price month, fiscal
year-end and pinned CPI. These replace the split case's valuation settings.
The plant keeps its input price basis and its real or nominal hurdle.
An optional benchmark adds a separate run with a label, rate and hurdle basis.

Each case_file points to a version 1 split case. References are relative to
the file declaring them. Put the market CSV paths in the review and use
required_curves on each asset to name the market columns it needs. An
asset without market-priced costs can use an empty list. A plant with
positive fuel carbon intensity must declare a fuel curve or an explicit
inline fuel price. The scenario still owns its inline inputs and
receipt references. Remove single-file market and markets declarations
from a scenario used in a review. Existing single-case and portfolio
overlays continue to replace the selected market CSV in full.

Each market's files list can supply several CSVs. A file has one price
basis, and its price columns name the curves. Files at the same level
must supply distinct columns. An inherited market copies its parent's
bindings and replaces only the columns present in its own files. The
high-gas file supplies fuel in real December 2026 prices. Carbon
continues to come from the original nominal central file, which also
contains the original fuel curve. Each active curve must cover the
plant's operating window. A stress applies when at least one changed curve
contributes to the requested measure. A net market profit receipt already
includes fuel and emissions. Those costs affect LCOE and have no separate
effect on project NPV or its capacity quote.

Each named variant inherits omitted fields. A supplied schedule replaces
the entire original field. In the example, delayed CCGT replaces its
2026 and 2027 capex entries with a single 2028 instalment and starts
operating on 1 July 2029. Operating receipt CSVs can cover the union of
the original and delayed horizons. Capacity receipts follow their
declared billing years. Use capacity_target to identify a named capacity
stream when more than one is supplied.

The JSON lists rows in asset, variant, market, hurdle and measure order,
with base variants and plant hurdles first. Each row has a stable ID.
The plan uses four statuses.

* **planned** means an applicable LCOE run.
* **unsupported** means an applicable dated NPV or capacity quote awaiting
  support in the review workflow.
* **skipped** means a market change has no effect for this row.
* **error** means inputs were missing or invalid. The CLI returns exit
  status 1 when any row has an error.

A structurally invalid review or conflicting market definitions fail
before the preview emits a plan. An LCOE-only review can omit receipt
definitions and data. The preview publishes no measure values and
applies no scenario weights.

A snapshot captures exact UTF-8 inputs and hashes, market inheritance,
overrides, effective assumptions and the run list. Replay verifies the
captured inputs and reconstructs the plan without the original files.
Store the snapshot with the original inputs because it contains their
contents.
