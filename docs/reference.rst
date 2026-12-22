.. _reference:

Python API
==========

For input files, commands and exports, start with :doc:`cli-and-json`.

.. contents::
   :local:
   :backlinks: none

Scenario API
------------

See :ref:`analyst-plant-ledger` for a released Python example and a guide to
reading the ledger and its CSV export.

.. autofunction:: lconrg.calculate_lcoe

.. autofunction:: lconrg.calculate_annual_cashflows

.. autoclass:: lconrg.PlantSpec

.. autoclass:: lconrg.Scenario

.. autoclass:: lconrg.FinancialAssumptions

.. autoclass:: lconrg.LCOEResult

.. autoclass:: lconrg.PricingMetadata

.. autoclass:: lconrg.BreakEvenTariffs

.. autoclass:: lconrg.InflationAuditRow

Annual operating revenue
------------------------

.. autofunction:: lconrg.calculate_annual_revenue

Pass net generation in MWh for each operating year. To use the cost and
generation ledger from :func:`lconrg.calculate_annual_cashflows`, select its
operating years before passing the ``generation_mwh`` column. Include zero
generation for operating years with no dispatch. This keeps annual capacity
and availability payments independent of dispatch. Billable volume can differ
from net generation.

Run one calculation per currency. Values use the price basis supplied for
that year. The calculation applies no FX, inflation, payment timing,
discounting or contract eligibility adjustments. Supply any annual proration
or eligibility in the inputs. Use distinct payments for each component to avoid
double counting. The result is annual operating revenue for use in subsequent
cash-flow modelling.

For a zero-dispatch year, 250 MW eligible at GBP 35/kW-year pays
250 × 1,000 × 35 = GBP 8,750,000.

For a two-year EUR case, 120 and 80 net MWh at −12.50 and 42.25 EUR/MWh
produce −1,500 and 3,380 EUR in power revenue. In both years, capacity pays
2 MW × 0.75 × 1,000 × 20 EUR/kW-year = 30,000 EUR. Billable volumes of
100 and 60 MWh at 3 EUR/MWh pay 300 and 180 EUR. With availability
payments of 1,000 and 900 EUR, 125 EUR ancillary income each year and
a −25 EUR other adjustment each year, the totals are 29,900 and 34,560 EUR.
These synthetic cases reconcile exactly to the amounts in the regression tests.

Named revenue schedules
-----------------------

See :ref:`analyst-gross-revenue` for the heading reference and a runnable project.
See :ref:`analyst-market-profit` for the three net market profit forms.

.. autoclass:: lconrg.RevenueSchedule

.. autofunction:: lconrg.load_revenue_schedules

Annual pre-tax project cash flow
--------------------------------

.. autofunction:: lconrg.calculate_dcf

.. autoclass:: lconrg.DCFProject

.. autoclass:: lconrg.DCFResult

See :ref:`ccgt-python-dcf` for a worked annual project and
:ref:`project-dcf-csv` to reconcile the CLI export.

Pass amounts in GBP, EUR or USD for one project and one price basis. Use the
``total_revenue`` Series from :func:`lconrg.calculate_annual_revenue` and
supply the operating costs and investment schedules on the same basis.
Annual schedules can be sparse. Date-like schedule keys contribute to
their calendar year, and there may be only one amount per year in each
schedule. Supply separately timed or already translated amounts when
constructing the schedules. Depreciation, tax, financing, FX, CPI and
within-year settlement are outside this calculation.

Set both ``cash_flow_basis`` and ``discount_rate_basis`` on a
:class:`~lconrg.DCFProject` to validate the valuation convention. Both
must be ``real`` for cash flows in one common real price base or both
must be ``nominal`` for amounts in the prices of their respective years.
Normalize the amounts and select the compatible rate before calculation.

An outlay of GBP 100 in the base year and GBP 110 of revenue one year later
at 10% reconcile to an NPV of zero::

    from lconrg import DCFProject, calculate_dcf

    result = calculate_dcf(DCFProject(
        currency="GBP", base_year=2030, discount_rate=0.10,
        revenue={2031: 110}, capex={2030: 100},
    ))

For the independent EUR reference at 25% with base year 2030, 1,000 of
capex in 2029 compounds forward to a present cost of 1,250. Revenue of
−20 and operating costs of 30 give 2030 cash of −50. There is no cash in
2031. In 2032, EBITDA is 440 − 40 = 400 and cash after major maintenance
of 50 is 350. The 2033 residual receipt of 400 less decommissioning
of 150 leaves 250. The present values are −1,250, −50, 0,
350 × 0.64 = 224 and 250 × 0.512 = 128. Starting from zero, the
cumulative balances are −1,250, −1,300, −1,300, −1,076 and −948.
Tests compare discounted amounts using relative and absolute tolerances
of 1e-12.

Shared annual costs for LCOE and project DCF
--------------------------------------------

.. autoclass:: lconrg.SharedAnnualCosts

Add a ``shared_annual_costs`` object to a portfolio member, or set
``PortfolioEntry.shared_annual_costs`` in Python. The annual engine resolves
net MWh, capex, fuel, carbon, fixed and variable O&M, and lifecycle cash from
the plant and scenario. Use ``development_cost_gbp`` in the new object for
annual development outlays on the financial section's default price basis
and year. Development, capex, major maintenance and decommissioning are
nonnegative outlays. Enter residuals on the plant as signed receipts.
A positive residual is a credit to LCOE and a receipt in DCF. A negative
residual increases LCOE costs and reduces DCF cash. Enter separately modelled
receipts in ``dcf.revenue``, in the project currency. Omit all independent
DCF cost schedules from an opted-in member.

The Python result's ``annual_project_costs`` is the GBP input-price ledger
with net MWh and signed cost columns. LCOE applies its own pricing and
discounting to a copy. Project DCF uses the original annual amounts and
its own discount base year and rate. For a real DCF, supply
``dcf_real_price_base_year`` and express contributing inputs and project
revenues in that purchasing-power year. For a nominal DCF, supply nominal
costs and revenues by cash-flow year. Enable explicit input price conventions
with ``financial.reporting_price_base_year``. DCF rejects contributing costs
on a different basis or real price year and retains the cash-flow and hurdle
basis checks. Annual shared schedules use integer calendar years. For
dated payments, use the opt-in workflow below.

For a non-GBP DCF, supply ``dcf_currency_per_gbp`` in target-currency units
per GBP for each year with nonzero cost components, and give the source in
``fx_source``. These are user-supplied factors for the declared purchasing
power basis, or payment-year factors for nominal cash. The engine multiplies
the unvalued GBP cost components once and keeps net MWh unchanged. LCOE stays
in GBP per MWh. Native EUR cost inputs for LCOE require a separate workflow.
Members without the shared option retain their independent controls.

Run the synthetic GB and Irish cases through the same entry point::

    lconrg portfolio samples/portfolio/shared-annual-costs.json --dcf --json

The 2028–2033 cost schedule is GBP 40 development, 200 capex, 132.5 and
267 operating and maintenance costs, 5 net decommissioning, and 3 from a
negative residual. Net output is 50 MWh in 2030 and 100 MWh in 2031. At a
2030 valuation year and a 5% real hurdle, discount each cost for its own
year and divide GBP 648.012374473599 by `50 + 100 / 1.05` MWh. The result
is GBP 4.461724545556 per MWh. Valuing the same costs at 10% gives GBP
650.013448534936. GB revenue PV is `180 + 370 / 1.10`, giving NPV of
GBP −133.649812171300. For Ireland, multiply the cost PV by the supplied
1.2 EUR per GBP in each cost year and value the EUR receipts separately
as `230 + 495 / 1.10`. Irish NPV is EUR −100.016138241923.

Adding GBP 30 to 2029 capex increases LCOE by
`30 × 1.05 / (50 + 100 / 1.05)` and lowers GBP NPV by `30 × 1.10`
and EUR NPV by `30 × 1.10 × 1.2`. Adding GBP 0.10 to the 2031 fuel
price costs GBP 20 that year for 200 thermal MWh. LCOE increases by
`(20 / 1.05) / (50 + 100 / 1.05)`. The GBP and EUR NPVs fall by
`20 / 1.10` and `20 × 1.2 / 1.10` respectively. The independent
regression checks use absolute tolerances of 1e-12 in the reported units.

Dated shared GBP costs
~~~~~~~~~~~~~~~~~~~~~~

Set ``shared_annual_costs.dcf_valuation_date`` and supply a
``financial.dated`` block with a CPI path. In this mode, integer schedule
keys label the year in which the financial period ends. Plant costs and
``dcf.revenue`` settle on that exact period-end date. Use aggregate nominal
GBP receipts or :ref:`named source-basis receipts <analyst-gross-revenue>`.
The DCF valuation date must fall in ``dcf.base_year`` and can differ from
the LCOE valuation date. Each measure accepts a real or nominal hurdle.
Dates supplied as schedule keys, cross-currency conversion, capacity quotes,
refresh comparisons and financing schedules are outside this workflow.

The shared cost schedule converts each real cost by the ratio of payment CPI
to its source-month CPI. A year-only real base means December. Nominal costs
and receipts pass through at face value. ``annual_project_costs`` shows the
source amounts and ``normalized_project_costs`` shows nominal GBP, net MWh
and exact payment date ordinals before discounting. Both valuations use the
normalized amounts. Use ``include_inflation_audit=True`` for the source and
payment months, CPI levels, historical or forecast origins, snapshot vintage
and applied factor on each nonzero cost line.

Each measure discounts from its own valuation date, using signed elapsed
days divided by 365.25. With a real hurdle, the dated LCOE also deflates
nominal payments by valuation-month CPI over payment-month CPI. The linked
tariff is stated in reporting-month GBP per net MWh. It multiplies each
payment by payment CPI over reporting CPI, independently of the discount
valuation date. The headline ``lcoe_gbp_per_mwh`` retains the existing
flat-tariff convention. The linked quote is
``result.tariffs.inflation_linked_gbp_per_mwh``.

Run the synthetic control from a development checkout::

    lconrg portfolio samples/portfolio/shared-dated-gbp.json --dcf --json \
        --dcf-csv dated-dcf.csv --inflation-audit-csv dated-cpi.csv
    lconrg portfolio samples/portfolio/shared-dated-gbp.json --measure project-npv --json

The control uses a 31 March year end, 1 April 2027 valuation and April 2027
reporting month. With July CPI 100 and final December CPI 104, the £100m
July-base capex becomes `£100m × 1.04 × 1.02^(3/12)`. The £9m December-base
fixed O&M payments use `1.02^(15/12)` and `1.02^(27/12)`. Add nominal fuel
of £6m and £8m to the operating payments. This gives three nominal cost
totals of £104,516,144.88, £15,225,559.71 and £17,410,070.91.

At the 11% nominal hurdle, apply `1.11^(-days/365.25)` for signed elapsed
days −1, 365 and 730. The cost PV is £132,396,134.96. Weight 500,000 net
MWh in each operating period by its discount factor and CPI relative to
April 2027. The resulting 880,304.696175 weighted MWh give a linked tariff
of £150.398079 per net MWh. Discount nominal receipts of £25m and £29m at
the same dates to obtain project NPV of −£86,331,590.25. The capex on the
day before valuation compounds forward by one day.

Save a portfolio run with ``--replay-manifest dated-replay.json`` and use
``lconrg replay dated-replay.json --json`` to reproduce it in the same
runtime. The snapshot includes the synthetic actuals and forecast. Apply
the usual new-file rules when exporting ledgers and audit CSVs.

.. _dated-real-project-npv:

Dated GBP project NPV at a real hurdle
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Keep ``dcf.cash_flow_basis`` as ``nominal``. For an explicit benchmark
set ``dcf.discount_rate`` and ``dcf.discount_rate_basis`` together, for
example ``0.07`` and ``real``. To inherit a basis-qualified plant or
financial hurdle, omit both rate fields. Supply pinned CPI actuals and
monthly forecast coverage where needed. The forecast takes effective annual
rates and applies their monthly equivalents from the last actual observation.

For payment date `t` and DCF valuation date `v`, let `d` be signed
elapsed days from `v` to `t`. Multiply `(1 + real hurdle)^(-d/365.25)`
by CPI in the valuation month divided by CPI in the payment month. The
result is ``nominal_discount_factor``, the weight on payment-date nominal
cash. Both factors are one on the valuation date. Their product with
``net_cash`` is ``valuation_month_pv``.

To report that PV in ``financial.dated.reporting_price_date`` prices,
multiply by reporting-month CPI divided by valuation-month CPI. This is
``reporting_rebase_factor``. The ledger's ``discount_factor`` includes
this rebase, so multiplying it by ``net_cash`` yields
``discounted_net_cash`` in reporting prices. NPV is their sum.
Use ``portfolio --measure project-npv --json`` for the payment ledger,
cost source-month conversions and receipt audit, or ``portfolio --dcf-csv``
and ``--inflation-audit-csv`` for separate CSVs. Use either workflow's
``--replay-manifest`` to pin original inputs for offline replay. CPI
snapshots remain the caller’s responsibility as of the valuation analysis.

The real rate applies to the existing fiscal payment dates. Earlier
payments use negative year fractions. Named market profit continues to
exclude the fuel and emissions costs it covers, including when the margin
is negative. The separate source bases of real receipts and costs govern
their one conversion to nominal cash. A nominal hurdle retains its
existing dated calculation and valuation-date reporting convention.


.. _dated-capacity-break-even:

Dated capacity break-even price
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use the existing dated GBP shared-cost DCF and named receipts, with at least
one source-basis revenue schedule. Run the quote from the command line or use
:func:`lconrg.calculate_measure` with the same arguments.

.. code-block:: sh

   uv run --locked lconrg portfolio samples/portfolio/dated-capacity/portfolio.json \
     --measure capacity-break-even --target contract --start-year 2028 \
     --term-years 2 --quote-basis indexed --json --replay-manifest dated-capacity-replay.json
   uv run --locked lconrg replay dated-capacity-replay.json --json

.. code-block:: python

   from lconrg import calculate_measure

   result = calculate_measure(
       "samples/portfolio/dated-capacity/portfolio.json",
       measure="capacity-break-even",
       target="contract",
       start_year=2028,
       term_years=2,
       quote_basis="indexed",
   )
   audit = result.quote.settlements
   original = result.base
   repriced = result.repriced

For dated capacity, the window is an inclusive start service year and a
positive number of service years. Capacity forecast values, quantities and
index multipliers are keyed by service year (the fiscal period label).
The optional ``settlement_dates`` object on each capacity stream maps
service years to ISO payment dates. Periods without an explicit date use the
configured fiscal period end. Forecasts in real source prices convert to
nominal cash using the settlement month's CPI. Different service years can
settle on the same date. The DCF ledger can repeat a year with a different
``payment_date`` and accumulates PV in payment-date order.

Only positive billed quantities inside the selected window are eligible for
replacement. Enter either ``billed_kw`` as effective billed kW-years or
contracted MW, de-rating (``eligibility_factor``), and ``paid_year_fraction``.
The calculated form multiplies these three terms and 1,000 once. Every
service year in the window needs a quantity, including explicit zeros.
Dated quotes require explicit contracted MW when calculating quantities.
The annual ``"contracted_mw": "plant"`` shortcut remains available for annual
quotes. The dated quote retains prices paid outside the window, cash in
zero-entitlement periods, other streams, costs, and residual proceeds. The
gross and net merchant energy conventions are the same as for project NPV.

The signed rate in GBP per billed kW-year is negative retained NPV divided
by the sum of billed kW-years times the applicable quote multiplier times
the DCF discount factor at each exact settlement date. A flat quote uses
one for each multiplier. An indexed quote uses the specified contract
reference and positive multipliers, which turn the quote into nominal
settlement prices. Quote multipliers and DCF CPI each apply once. With a
real hurdle the discount factor includes the DCF reporting-month rebase in
both the numerator and denominator. With a nominal hurdle both use the
nominal valuation-date convention.

The JSON includes quantities, eligibility, settlement dates, conversion
and discount evidence, per-period denominator weight, retained NPV,
replacement cash and PV, and the repriced ledger and NPV. A missing
replaceable forecast may leave base NPV unavailable. Missing retained
forecasts, missing or invalid required index data, ambiguous targets and
nonpositive weights fail with an error. The full rate is reapplied and the
absolute repriced NPV must be at most
``max(1e-12 * S, min(1e-7, 1e-4 * S))`` in reported currency, where
``S = abs(retained_npv)``. A zero retained NPV requires exact zero.
The saved replay embeds the source files, selected terms and calculation
audit. This format covers one payment per stream per service year.
UK-specific contract and CPI lag rules remain in issue #249.

.. _annual-metric-status:

Annual LCOE availability example
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

See :ref:`annual-sample-arithmetic` for the inputs, expected results and
independent arithmetic of ``samples/portfolio/annual-metric-status.json``.
The integration checks use an absolute tolerance of 1e-12 in the reported
units.

Annual project break-even tariffs
---------------------------------

.. autofunction:: lconrg.calculate_dcf_break_even_tariffs

.. autoclass:: lconrg.DCFBreakEvenTariffs

Use the annual single-currency, unlevered pre-tax DCF and include only
non-energy revenue in its revenue schedule. For each year, the required
cash is operating and investment outlays less residual value and non-energy
receipts. Discount this net amount to the DCF valuation year. Divide the
resulting PV by discounted net MWh for the flat tariff or by discounted
net MWh times the annual index multipliers for the indexed tariff. Apply
the indexed quote by multiplying it by the same factors before calculating
energy revenue. Add that revenue to the non-energy schedule to verify zero
NPV with ``calculate_dcf``. The caller supplies any index path and ensures
that the applied prices and cash flows use a consistent real or nominal basis.
The solver rejects numerical overflow or underflow that would make a
nonzero discounted production weight, strike or energy receipt unusable.
It also rejects receipts that round away when added to existing revenue
or leave an absolute repriced NPV above the permitted tolerance. The
tolerance is 1e-12 times the magnitude of the baseline NPV, with an
allowance for cancellation noise of up to the smaller of 1e-7 currency
units and 1e-4 times that magnitude.

For a GBP reference at 10%, take base-year capex of 100, year-one operating
cost of 22, and a year-two residual receipt of 11. Non-energy receipts are
33 and 55 in years one and two. The PV of net costs is 1220/11 and the
non-energy PV is 830/11, leaving 390/11 GBP to recover. With production of
10 and 20 MWh and index multipliers of 1.10 and 1.21, the flat and indexed
weights are 3100/121 and 30 MWh. The resulting strikes are 429/310 and
13/11 GBP/MWh. Each tariff offsets the baseline NPV of −390/11 GBP.
Adding 50 GBP to base-year revenue gives a residual of −160/11 GBP
and negative strikes of −88/155 and −16/33 GBP/MWh. The tests compare the
strikes, weights and repriced NPV with absolute tolerance of 1e-12.

With zero non-energy receipts the DCF tariffs agree with the legacy
``BreakEvenTariffs`` on compatible annual nominal assumptions. Match the
valuation year, effective nominal discount rate, annual nominal net cost
and generation schedules, and the index ratios from the quote's reporting
price base. The legacy dated pricing calculation uses its own payment-date
conventions. The DCF calculation uses annual periods and applies no
currency conversion, tax, financing or within-year timing.

Annual project break-even capacity rates
----------------------------------------

.. autofunction:: lconrg.calculate_dcf_break_even_capacity_rates

.. autoclass:: lconrg.DCFBreakEvenCapacityRates

.. list-table:: Inputs for a capacity quote
   :header-rows: 1
   :widths: 24 54 22

   * - Input
     - What to pass
     - Example
   * - ``project``
     - The full annual DCF, with the capacity receipt you are replacing
       excluded. Keep energy income, ancillary income and any other capacity
       contracts. If you used shared portfolio costs, use the resolved costs,
       not the cost-free DCF input object.
     - Annual cash flows in real 2026 GBP, with a real discount rate.
   * - ``billed_capacity_kw``
     - A year-to-kW schedule after de-rating and any contractual proration.
       Include only paid years. The project cash flows still cover the full
       project life.
     - ``{2030: 630_000}`` for 700 MW billed at 90% for one year.
   * - ``index_multiplier``
     - Optional positive scaling factor for the indexed quote, as a single
       value or a mapping with exactly the years supplied in
       ``billed_capacity_kw``. It does not change other receipts. The
       default is 1.0.
     - ``{2030: 1.02}`` for the one-year example above.

Available through **Python**. The released CLI exports project cash flows
but does not select this quote directly from a portfolio JSON.

Start with all project cash flows before the capacity stream being priced.
Keep achieved energy receipts and their costs, other receipts including
separate capacity payments, and residual value. If you already passed the
``total_revenue`` from ``calculate_annual_revenue`` to ``DCFProject``, it
already includes each revenue component in that total.

Supply annual billed capacity in kW after any de-rating. The denominator
uses the contract years with paid capacity. The numerator uses the full
project horizon, including cash flows before and after the contract. The
annual DCF discounts both to the same valuation year. Capacity payments
can accrue with zero dispatch. The flat rate uses the project's nominal or
common real cash-flow basis and the same discount basis. The indexed rate
uses the caller's index reference basis. Apply each year's dimensionless
multiplier to express that year's indexed rate in the cash-flow basis.
The model uses the supplied paid capacity schedule directly. Availability
deductions, tax, financing and within-year settlement are outside scope.

For a GBP example at a 25% nominal discount rate, suppose the project has
a base-year PV shortfall of GBP 30 million. The contract pays for 250,000 kW
in year one and 468,750 kW in year two. The discounted capacity is
250,000 × 0.8 + 468,750 × 0.64 = 500,000 kW-years, so the flat rate is
GBP 60/kW-year. For index multipliers 1.25 and 1.5625, the indexed
denominator is 250,000 + 468,750 = 718,750 index-weighted kW-years and the
rate is GBP 960/23 per kW-year in the index reference basis.

To reconcile, add each year's rate times billed kW to the existing
revenue schedule. For the indexed quote, multiply it by that year's index
factor first. The solver rejects receipts that overflow or round away when
added to existing revenue. Repricing must leave an absolute NPV within
1e-12 times the magnitude of the baseline NPV, with an allowance for
cancellation noise of up to the smaller of 1e-7 currency units and 1e-4
times that magnitude. A negative rate offsets an existing NPV surplus and
carries no bid-floor implication.

Named annual project measures
-----------------------------

The named measures below require a development checkout. Use
:func:`lconrg.calculate_dcf_break_even_capacity_rates` for the low-level
capacity solver available in v2026.12.19.1. That solver takes a project
with the target receipts already removed and a billed kW schedule. The
named measure selects the stream and window from a portfolio and removes
those receipts itself. It can report a flat replacement or use the target
stream's declared indexation.

.. autofunction:: lconrg.calculate_measure

.. autoclass:: lconrg.ProjectMeasure
   :members: npv, to_dict

.. autoclass:: lconrg.CapacityQuote

Project returns and payback
---------------------------

.. autofunction:: lconrg.calculate_returns

.. autoclass:: lconrg.ProjectReturns

.. autoclass:: lconrg.IRRResult
   :members: rate

The return and sensitivity examples run on the published v2026.12.19.1
Python package. To run them in an isolated Python session:

.. code-block:: console

   uv run --no-project --with 'lconrg-uk==2026.12.19.1' --python 3.12 python

For annual DCF, pass ``result.annual_cashflows["net_cash"].to_dict()`` with the
same valuation year and discount rate. For dated cash, pass a mapping from
``datetime.date`` to signed net cash. Aggregate same-day flows before calling.
NPV discounts earlier cash forward and later cash back to the valuation.
Use NPV to assess value in project currency at the chosen hurdle and use
simple or discounted payback to assess when cumulative cash first recovers
from a deficit. Review cash after that observation for later shortfalls.
Discounted payback treats a balance within eight machine epsilons of the
cumulative absolute discounted cash as zero.

Use the unique ``irr.rate``, when available, as the effective annual rate
at which NPV reaches zero. Review :class:`lconrg.IRRResult` diagnostics
along with NPV at the chosen hurdle when the result has multiple roots
or a root is unavailable. The solver returns ``indeterminate`` for
unresolved stationary cases, unrepresentable rates and schedules with
more than 32 cash sign changes (ignoring zeros). It flags
stationary residuals within ``1e-13`` of total absolute discounted cash.
Reported float rates must also reprice within that relative residual.

For the independent annual reference, GBP −100, +60 and +60 in 2030–2032
at 10% gives :math:`-100 + 60/1.1 + 60/1.1^2 = 500/121` GBP.
The IRR follows by solving :math:`100g^2-60g-60=0` for the positive growth
factor :math:`g=1+r`, giving about 13.0662386292%. Both paybacks occur in
2032. With 10 MWh in each operating year, PV generation is 2100/121 MWh
and levelised margin is 5/21 GBP/MWh.

For dated cash of −100 on 1 January 2024 and +121 on 1 July 2025, 547
elapsed days give :math:`r=1.21^{365/547}-1`, about 13.5640036533%.
NPV at 10% is about 4.8945791575. Both recoveries occur at the receipt.
The annual series −100, +230 and −132 factors to
:math:`-100(g-1.1)(g-1.2)` after multiplying by :math:`g^2`.
Its 10% and 20% IRRs are both returned. All-negative cash has no IRR
or payback. The following checks use the hand calculations above as targets
and include the first-recovery and diagnostic boundary cases.

.. code-block:: python

   from datetime import date
   from math import isclose

   from lconrg import calculate_returns

   def close(actual, expected):
       return isclose(actual, expected, rel_tol=0, abs_tol=1e-12)

   annual = calculate_returns(
       {2030: -100, 2031: 60, 2032: 60},
       discount_rate=0.10,
       net_generation={2031: 10, 2032: 10},
   )
   assert close(annual.npv, 500 / 121)
   assert annual.irr.status == "unique" and annual.irr.rate is not None
   assert close(annual.irr.rate, (3 + 69**0.5) / 10 - 1)
   assert annual.simple_payback == annual.discounted_payback == 2032
   assert close(annual.levelised_margin, 5 / 21)

   start, end = date(2024, 1, 1), date(2025, 7, 1)
   dated = calculate_returns({end: 121, start: -100}, discount_rate=0.10)
   assert close(dated.npv, 121 / 1.1 ** (547 / 365) - 100)
   assert close(dated.irr.rate, 1.21 ** (365 / 547) - 1)
   assert dated.simple_payback == dated.discounted_payback == end

   reversal = calculate_returns(
       {2030: -100, 2031: 230, 2032: -132}, discount_rate=0.10
   )
   assert reversal.irr.status == "multiple" and reversal.irr.rate is None
   assert len(reversal.irr.roots) == 2
   assert all(
       close(rate, expected)
       for rate, expected in zip(reversal.irr.roots, (0.1, 0.2), strict=True)
   )
   assert reversal.simple_payback == reversal.discounted_payback == 2031
   assert -100 + 230 - 132 < 0

   # £105 recovers £100 in cash terms, but has PV below £100 at 10%.
   recovery = calculate_returns({2030: -100, 2031: 105}, discount_rate=0.10)
   assert recovery.simple_payback == 2031 and recovery.discounted_payback is None
   assert recovery.levelised_margin is None

   for flows, status in (
       ((-100, -1, -2), "no_root"),
       ((0, 0, 0), "all_rates"),
       ((-100, 220, -121), "indeterminate"),  # A tangent at 10%.
   ):
       result = calculate_returns(dict(enumerate(flows, 2030)), discount_rate=0.10)
       assert result.irr.status == status and result.irr.rate is None

Portfolio calculations
----------------------

See :ref:`portfolio-batch` for manifest syntax and input precedence.

.. autofunction:: lconrg.load_portfolio

.. autofunction:: lconrg.calculate_portfolio

.. autoclass:: lconrg.PortfolioEntry

.. autoclass:: lconrg.PortfolioResult
   :members: hurdle_source

Calculation replay
------------------

See :doc:`architecture/calculation-replay` for a capture and offline replay.

.. autofunction:: lconrg.capture_replay

.. autofunction:: lconrg.capture_comparison_replay

.. autofunction:: lconrg.load_replay

.. autoclass:: lconrg.ReplayInputs

.. autoclass:: lconrg.ComparisonResult
   :members: to_dict, write_audit_csv

Case and market forecast files
------------------------------

See :ref:`shared-market-forecast` for a worked example using the same CSV in
a JSON case, Python and Streamlit.

.. autofunction:: lconrg.load_case

.. autofunction:: lconrg.parse_case

.. autofunction:: lconrg.load_json_without_duplicates

.. autofunction:: lconrg.calendar_year

Studio and other integrations may use the exported ``Profile`` and
``YearMapping`` types, ``MIN_YEAR`` and ``MAX_YEAR`` input bounds, and
``COST_LABELS``, ``LIFECYCLE_COSTS`` and ``MONETARY_INPUTS`` field metadata.

.. autoclass:: lconrg.Case

.. autofunction:: lconrg.load_market_profile

.. autoclass:: lconrg.MarketProfile
   :members: apply

Versioned project files
-----------------------

See :doc:`architecture/project-case` for the project format, compatibility
adapter and migration procedure.

.. autofunction:: lconrg.load_project

.. autoclass:: lconrg.ProjectCase
   :members: to_case, to_json

Monthly cash periods and dated discounting
--------------------------------------------

See :doc:`architecture/monthly-cash-periods` for the monthly fiscal calendar
and a receipt that settles in a later fiscal year.

.. autofunction:: lconrg.monthly_periods

.. autoclass:: lconrg.MonthlyPeriod
   :members: days

.. autoclass:: lconrg.CashflowDates
   :members: discount_factor

.. autofunction:: lconrg.act_365f

Dated foreign exchange
----------------------

See :doc:`architecture/dated-fx` for the quote conventions and worked examples.

.. autoclass:: lconrg.FxQuote

.. autoclass:: lconrg.FxCurrencies

.. autoclass:: lconrg.FxValuation

.. autoclass:: lconrg.FxRates
   :members: rate, convert, payment, closing_balance, remeasurement

Currency-specific curves
------------------------

See :doc:`architecture/currency-curves` for the CPI and hurdle conventions
and the real and nominal payment reconciliation.

.. autoclass:: lconrg.InflationCurve
   :members: factor

.. autoclass:: lconrg.DiscountCurve
   :members: factor

.. autoclass:: lconrg.PaymentAmount

.. autoclass:: lconrg.DiscountedPayment

.. autofunction:: lconrg.discount_payment

Dated cash reconciliation
-------------------------

See :doc:`architecture/cash-reconciliation` for the cash posting conventions
and a worked multi-currency roll-forward.

.. autoclass:: lconrg.CashAccount

.. autoclass:: lconrg.CashPosting

.. autoclass:: lconrg.CashBalance
   :members: closing_minor

.. autofunction:: lconrg.reconcile_cash

Financial reporting and comparisons
------------------------------------

Pass each result with the exact effective case used to calculate it.
The helpers read the ledger without recalculating the project.

.. autofunction:: lconrg.describe_finance

.. autoclass:: lconrg.FinanceDescription

.. autofunction:: lconrg.annualised_fixed_cost_breakdown

.. autoclass:: lconrg.AnnualisedFixedCostBreakdown

.. autofunction:: lconrg.compare_results

.. autoclass:: lconrg.ComparisonMeasure
   :members:

.. autoclass:: lconrg.ComparisonDecision

For example, compare indexed quotes at a common reporting period::

    from lconrg import ComparisonMeasure, compare_results

    decision = compare_results(
        case_a, result_a, case_b, result_b,
        measure=ComparisonMeasure.INDEXED_TARIFF,
    )
    if not decision.comparable:
        print(decision.reasons)

A single measure fixes both units. Blocking reasons include
``unknown_basis``, ``tariff_basis_mismatch``, ``reporting_period_mismatch``,
``valuation_date_mismatch``, ``delivery_period_mismatch`` and
``metric_unavailable``. Warnings distinguish ``discount_rate_difference``,
``discount_basis_difference`` and ``discount_source_difference``. A rate
difference does not reprice a case. Only describe a shared hurdle when
both cases have opted in and the applied rate and basis agree.

Flat nominal tariffs have no common price month requirement. Indexed
tariffs and real costs require matching reporting periods. For SRMC the
delivery year selects an actual operating interval. A different valuation
date gives a warning for that undiscounted interval. With no delivery year,
the discounted first six operating periods (or shorter lifetime) and
valuation date must match. No generation means no SRMC comparison.

Annual DCF comparisons and sensitivity
--------------------------------------

For annual project NPV, pass each result with a
:class:`~lconrg.DCFComparisonBasis` that describes the inputs used to value
it. Use the project's discount base year as the valuation year. Comparable
results have the same reporting currency, nominal or real price basis,
reference price year for real values, valuation year and full annual ledger
horizon. The comparison returns the right NPV minus the left NPV in the
common currency's major units. Incompatible results return no delta and list
the blocking reasons. The caller supplies cash flows and matching discount
assumptions. The comparison does no conversion, inflation adjustment or
repricing.

.. autoclass:: lconrg.DCFComparisonBasis

.. autoclass:: lconrg.DCFComparisonDecision

DCF sensitivity and switching values
------------------------------------

.. autoclass:: lconrg.DCFSensitivityAxis

.. autoclass:: lconrg.DCFSensitivityPoint

.. autofunction:: lconrg.calculate_dcf_sensitivity

.. autofunction:: lconrg.calculate_dcf_switching_value

Use a one-way sweep to see how NPV responds to a range of values for one
cash schedule. Use a two-way sweep to test combinations of two schedules,
such as revenue and operating costs. Use a switching value to find the
zero-NPV threshold for one schedule within a chosen factor range.
Choose that range using the sweep and the assumptions relevant to the
decision. The threshold applies to a fixed hurdle and the existing
annual schedules, so changing the hurdle or the baseline cash flows
requires a fresh calculation.

The following example uses nominal GBP and a 10% annual discount rate.
Capex of £100 falls in the 2025 valuation year. Revenue of £132 and
operating costs of £11 fall in 2026. Residual value of £12.10 falls in
2027. With revenue factor *r* and operating-cost factor *c*, project NPV
is ``-100 + (132*r - 11*c)/1.1 + 12.1/1.1**2 = 120*r - 10*c - 90``.
The baseline yields £20. With revenue factors 0, 1 and 2, the one-way
sweep gives −£100, £20 and £140. The two-way sweep with operating-cost
factors 1 and 2 gives the paired NPVs (−£100, −£110), (£20, £10) and
(£140, £130). The switching revenue factor at original costs is 5/6,
so a revenue reduction of one sixth gives £110 of annual revenue and
zero NPV.

.. code-block:: python

    from math import isclose

    from lconrg import (
        DCFProject,
        DCFSensitivityAxis,
        calculate_dcf_sensitivity,
        calculate_dcf_switching_value,
    )

    project = DCFProject(
        currency="GBP", base_year=2025, discount_rate=0.10,
        cash_flow_basis="nominal", discount_rate_basis="nominal",
        capex={2025: 100}, revenue={2026: 132},
        operating_costs={2026: 11}, residual_value={2027: 12.10},
    )
    revenue = DCFSensitivityAxis("revenue", (0, 1, 2))
    costs = DCFSensitivityAxis("operating_costs", (1, 2))
    one_way = calculate_dcf_sensitivity(project, revenue)
    two_way = calculate_dcf_sensitivity(project, revenue, costs)
    switch = calculate_dcf_switching_value(
        project, "revenue", lower_factor=0, upper_factor=2, npv_tolerance=1e-10,
    )
    assert all(
        isclose(point.npv, expected, rel_tol=0, abs_tol=1e-12)
        for point, expected in zip(one_way, (-100, 20, 140), strict=True)
    )
    assert [point.factors for point in two_way] == [
        (0, 1), (0, 2), (1, 1), (1, 2), (2, 1), (2, 2),
    ]
    assert all(
        isclose(point.npv, expected, rel_tol=0, abs_tol=1e-12)
        for point, expected in zip(two_way, (-100, -110, 20, 10, 140, 130), strict=True)
    )
    assert abs(switch.factors[0] - 5 / 6) <= 1e-11
    assert abs(switch.npv) <= 1e-10

For example, the bounds 1 and 2 give positive NPVs of £20 and £140 in the
revenue sweep. A switching request on that bracket raises ``ValueError``
because zero lies outside it. An empty maintenance schedule leaves the
NPV unchanged at both bounds and also raises ``ValueError``. The tolerance
sets the acceptable residual in pounds for this example.

Metered generation and monthly cash
-----------------------------------

Available in the development Python API. This feature is outside the
v2026.12.19.1 release and has no CLI command.

See :doc:`architecture/metered-settlement` for calendars, units and reference
cases.

.. autoclass:: lconrg.MeteredInterval

.. autoclass:: lconrg.IntervalSettlement

.. autoclass:: lconrg.MonthlyMeteredCash

.. autoclass:: lconrg.MeteredSettlement

.. autofunction:: lconrg.settle_metered_intervals


Power contracts and merchant sales
----------------------------------

See :doc:`architecture/power-contracts` for the development CLI and Python
walkthrough, commercial assumptions, applicable rules and reference cases.

.. autoclass:: lconrg.PowerPriceIndex

.. autoclass:: lconrg.PowerContract

.. autoclass:: lconrg.PowerContractInterval

.. autoclass:: lconrg.PowerAllocation

.. autoclass:: lconrg.PowerCashLine

.. autoclass:: lconrg.PowerIntervalSettlement

.. autoclass:: lconrg.PowerSettlement

.. autofunction:: lconrg.settle_power_contracts


Availability and throughput concessions
---------------------------------------

See :doc:`architecture/concessions` for contract and date conventions and
the water-service reference.

.. autoclass:: lconrg.ConcessionTerms

.. autoclass:: lconrg.ConcessionPeriod

.. autoclass:: lconrg.ConcessionCashLine

.. autoclass:: lconrg.ConcessionPeriodSettlement

.. autoclass:: lconrg.MonthlyConcessionCash

.. autoclass:: lconrg.ConcessionSettlement

.. autofunction:: lconrg.settle_concession


External generation and storage schedules
-----------------------------------------

``settle_generation_schedule`` evaluates external UTC dispatch for wind, solar,
thermal generation and storage at one shared AC connection. It returns a
physical ledger and a dated export ledger. Use
``ScheduleSettlement.export_observations`` to pass the export quantities to
``settle_power_contracts``. See :doc:`architecture/generation-schedules` for the
inputs, energy bases and worked checks.


Construction funding
--------------------

See :doc:`architecture/construction` for a draw-by-draw comparison of two
funding orders and a reconciliation of the commissioning shortfall.

.. autoclass:: lconrg.ConstructionTerms

.. autoclass:: lconrg.ConstructionSpend

.. autoclass:: lconrg.ConstructionDraw

.. autoclass:: lconrg.ConstructionFunding

.. autofunction:: lconrg.schedule_construction


Construction and term debt
--------------------------

Use :func:`lconrg.schedule_debt` with dated draws, rate terms and a payment
calendar. See :doc:`architecture/debt` for the calculation and the worked
reconciliation to the construction and cash schedules.

.. autoclass:: lconrg.DebtAmount

.. autoclass:: lconrg.FixedDebtRate

.. autoclass:: lconrg.DebtRateReset

.. autoclass:: lconrg.FloatingDebtRate

.. autoclass:: lconrg.DebtFacility

.. autoclass:: lconrg.DebtRefinancing

.. autoclass:: lconrg.DebtPeriod

.. autoclass:: lconrg.DebtFacilitySchedule

.. autoclass:: lconrg.DebtSchedule
   :members: postings, postings_with_construction

.. autofunction:: lconrg.schedule_debt


Cross-border debt service and dividends
---------------------------------------

See :doc:`architecture/cross-border` for the order of payments, quote
direction and an example using :func:`lconrg.schedule_debt`.

.. autoclass:: lconrg.FxForward

.. autoclass:: lconrg.CrossBorderPeriod

.. autoclass:: lconrg.CrossBorderSettlement
   :members:

.. autofunction:: lconrg.settle_cross_border

Project-company finance
-----------------------

See :doc:`architecture/project-waterfall` for the payment order and reference case.

.. autofunction:: lconrg.calculate_finance

.. autoclass:: lconrg.FinanceCashFlows

.. autoclass:: lconrg.FinanceFacility

.. autoclass:: lconrg.FinancePeriod

.. autoclass:: lconrg.FinanceReserve

.. autoclass:: lconrg.ReserveRequirement

.. autoclass:: lconrg.FinancePeriodResult
   :members:

.. autoclass:: lconrg.FinanceFacilityResult
   :members:

.. autoclass:: lconrg.FinanceReserveResult
   :members:

Financing coverage and equity returns
-------------------------------------

See :doc:`architecture/financing-returns` for the workbook example,
calculation conventions and independent annual and dated controls.

.. autofunction:: lconrg.calculate_financing_returns
.. autoclass:: lconrg.CoveragePeriod
.. autoclass:: lconrg.CoverageRatio
.. autoclass:: lconrg.CoverageAuditRow
.. autoclass:: lconrg.FinancingReturns

Annual debt sizing
------------------

See :doc:`architecture/debt-sizing` for the annual facility assumptions,
cash feedback, and synthetic gearing control.

.. autoclass:: lconrg.DebtSizingAdjustment
   :members:

.. autoclass:: lconrg.DebtSizingPeriod
   :members:

.. autoclass:: lconrg.DebtSizingResult
   :members:

.. autofunction:: lconrg.size_debt

Covenants and economic debt workout
-----------------------------------

See :doc:`architecture/debt-workout` for coverage, priorities, default
timing, post-default recoveries and the worked reconciliation.

.. autofunction:: lconrg.calculate_debt_workout
.. autoclass:: lconrg.WorkoutPolicy
.. autoclass:: lconrg.WorkoutPeriod
.. autoclass:: lconrg.WorkoutFacility
.. autoclass:: lconrg.WorkoutService
.. autoclass:: lconrg.WorkoutWriteDown
.. autoclass:: lconrg.WorkoutPeriodResult
   :members:
.. autoclass:: lconrg.WorkoutFacilityResult
   :members:

Frozen financing stress replay
------------------------------

See :doc:`architecture/frozen-financing` for the closing terms, scenario
inputs, supported scope and independently reconciled cash paths.

.. autofunction:: lconrg.freeze_financing
.. autofunction:: lconrg.replay_financing

.. autoclass:: lconrg.FrozenFinancing
   :members:

.. autoclass:: lconrg.FinancingCashPeriod
.. autoclass:: lconrg.FinancingStressPeriod
   :members:

.. autoclass:: lconrg.FinancingStressResult
   :members:
