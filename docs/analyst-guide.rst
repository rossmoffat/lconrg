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
