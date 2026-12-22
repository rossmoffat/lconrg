CLI & JSON
==========

Run a project from a JSON file, save the annual ledgers and take them into
Excel. The :doc:`quick-start` shows how to run the commands and obtain the
worked case. If you are using its isolated environment, replace ``lconrg``
at the start of the released commands in the table with
``uvx --python 3.12 --from 'lconrg-uk==2026.12.19.1' lconrg``. Replace the
example filenames with your case paths and choose new filenames for exports.

For field descriptions, completions and diagnostics while editing inputs, see
:doc:`json-editor`.

What you can run
----------------

.. list-table::
   :header-rows: 1
   :widths: 24 40 36

   * - Task
     - Command or option
     - What comes back
   * - Run one plant
     - ``lconrg run plant.json``
     - Lifetime LCOE and its cost breakdown.
   * - Compare two plant cases
     - ``lconrg run base.json --compare alt.json``
     - LCOE results and a delta when the cases are comparable.
   * - Run LCOE and project DCF
     - ``lconrg portfolio portfolio.json --dcf``
     - LCOE where applicable, and project NPV where a DCF was requested.
   * - Export the annual ledgers
     - ``--csv lcoe.csv --dcf-csv project.csv`` on a portfolio run
     - LCOE workings and project cash flows in separate files.
   * - Find the project break-even capacity price
     - Python only in v2026.12.19.1.
     - See :func:`lconrg.calculate_dcf_break_even_capacity_rates`.

The development CLI also supports ``lconrg settle-power request.json``.
See :doc:`architecture/power-contracts` for the standalone versioned inputs
and the interval and monthly JSON ledger.

Use ``lconrg settle-concession request.json`` in the development CLI to
settle an availability and throughput concession. See
:doc:`architecture/concessions` for the versioned request and audit output.

A case JSON contains plant, scenario and financial assumptions. A
portfolio JSON names one or more cases, and can add separate project
revenues and shared costs. A referenced market file is required alongside
the JSON; paths are relative to the file in which they are declared.

Explain a fuel or carbon curve's price basis
--------------------------------------------

``calculate_lcoe(...).market_price_bases`` gives the effective source basis
by input field. The same mapping appears in the ``run --json`` and
``portfolio --json`` summaries. For example, a curve quoted in real July
2026 pounds with a legacy ``2025`` in one of the selected CSV rows has source
``market_csv``, month ``2026-07``, reason ``explicit_month`` and
``ignored_legacy_years: [2025]``. The explanation uses a source label without
a local file path.

A year-only CSV uses December of its stated year in dated calculations
(``year_to_december``). Inline real prices without their own base use the
financial default (``inherited_default``). Nominal prices have no
purchasing-power month or CPI uplift (``nominal_no_uplift``). The
``pricing_metadata`` object separately gives the dated reporting price
month and valuation date.

Use ``--inflation-audit-csv audit.csv`` on a dated case to compare input
and payment CPI levels. The ``base_cpi_source`` and ``payment_cpi_source``
columns identify actual and forecast CPI. For a row with market costs,
the appended ``market_price_bases`` column contains the corresponding
input explanations as JSON. A replay manifest captures the original
market file so the explanation is available on offline replay.

.. toctree::
   :maxdepth: 2

   usage

.. _project-dcf-csv:

Reconcile the project CSV
-------------------------

From the development checkout named in :ref:`named-capacity-measures`,
export the illustrative CCGT's base forecast to a new CSV:

.. code-block:: sh

   uv run --locked lconrg portfolio samples/portfolio/named-capacity.json \
     --dcf --dcf-csv ccgt-dcf.csv

The export is the annual **project** ledger, separate from the LCOE
ledger produced by ``--csv``. In Excel, filter to ``case=ccgt`` and
``currency=GBP`` before reconciling. Compare the ``net_cash`` and
``discounted_net_cash`` columns for each payment year:

* Net cash is revenue less operating costs, capex, maintenance,
  decommissioning and any development costs, plus residual proceeds.
  ``lifecycle_costs`` is the sum of the maintenance and decommissioning
  columns. Use either the subtotal or its two components when reconciling.
* Use ``(1 + rate)^(valuation_year - year)`` for each discount factor.
  For the CCGT the 2028 capex of £200 million compounds to a £216 million
  discounted outflow in the 2029 valuation. The 2030 net cash of
  £58,993,188 discounts to £54,623,322.22.
* Sum ``discounted_net_cash`` across all 2028–2055 rows for that case or
  read its 2055 ``cumulative_discounted_cash``. In a filtered Excel table,
  use ``SUBTOTAL(109, ...)`` to sum only visible rows. The cash is already
  discounted. Both checks give £122,518,603.98 in real 2026 GBP. Keep the
  manifest's 8% real rate and 2029 valuation year with the CSV.

This is the valuation of the original forecast. The named capacity quote
uses a replacement rate for the chosen term and is reported separately.

.. _named-capacity-measures:

Value a project or quote a named capacity contract
--------------------------------------------------

Run from a development checkout containing the example. The worked output
below uses commit ``b9f43c3e2f14c2a4461b31b991da67654b60537e``. The named
measure commands and manifest block require a compatible checkout and are
unavailable in v2026.12.19 and v2026.12.19.1.

.. code-block:: sh

   uv run --locked lconrg portfolio samples/portfolio/named-capacity.json --measure project-npv --json
   uv run --locked lconrg portfolio samples/portfolio/named-capacity.json --measure capacity-break-even \
     --target capacity-contract --start-year 2030 --term-years 15 --json

Use ``--case`` when the manifest contains multiple members. ``--target`` can
be omitted when exactly one capacity stream exists. The start and positive
term are required. The start year is inclusive. The JSON reports the unrounded
quote and each input stream's forecast cash by payment year.
Use ``portfolio --dcf`` for the DCF CSV workflow. Measure mode also supports
saving and replaying the complete request.
See :ref:`ccgt-python-dcf` for the same annual case in Python and
:ref:`dated-capacity-break-even` for service-year selection and exact dates.

Add ``annual_receipts`` to a portfolio member with a ``dcf`` section. Set
``schema_version`` to 1 and declare the project ``currency`` and
``cash_flow_basis``. Use one currency (GBP, EUR or USD) across the DCF.
For real cash supply the common purchasing-power ``price_base_year`` in
the receipts block. For nominal cash omit that field. For shared real costs,
this year must match ``shared_annual_costs.dcf_real_price_base_year``.
The real price year and the discount valuation year can differ.

Use a stable identifier for each stream and supply its ``kind`` and
nonblank ``source``.

* An ``energy`` stream takes annual ``cash`` in project currency or
  ``achieved_price_per_mwh`` applied to shared-cost net MWh. A scalar price
  repeats across the plant's operating years. A schedule must cover each
  operating year. Use one energy stream, so the model applies net output once.
* An ``ancillary`` or ``other`` stream takes signed annual ``cash``. Use
  payment years, including when they differ from the accrual years.
* A ``capacity`` stream uses one of two quantity forms. Supply an annual
  ``billed_kw`` schedule after eligibility and proration, or provide all of
  ``contracted_mw``, ``eligibility_factor`` and ``paid_year_fraction``.
  The calculated form multiplies contracted MW by 1,000, eligibility
  and the paid fraction for each year. The ``paid_year_fraction``
  schedule declares the contract's forecast years, including any zero
  years. Both fractions must be between zero and one. Contracted MW
  must be nonnegative. Contracted MW and eligibility can each be a
  scalar or a schedule covering exactly those years. Use
  ``"contracted_mw": "plant"`` to explicitly contract the plant's nameplate
  MW. Billed capacity remains independent of generation.
* Both forms accept an optional scalar or annual ``price_per_kw_year``
  in project currency. Supply quantities for every year in the requested
  term, using zero for an unpaid year. Use an explicit zero price for no
  forecast receipt in a billed year. An omitted price for positive billed
  capacity in the replacement window leaves base NPV unavailable while
  allowing the quote. Zero billed kW needs no price. Supply prices for
  positive billed quantities outside that window and in other contracts.

The JSON and Python receipt audit report each capacity stream's effective
``billed_kw`` over its whole schedule, including unpaid years. The quote's
``billed_kw`` covers only the selected term. For example, 100 contracted MW
at 80% eligibility paid for half a year contributes 40,000 billed kW
equivalent for that year.

For a legacy case, reconcile the proposed separate receipts to the old total
in each payment year before removing ``dcf.revenue``. The manifest rejects
combining the total with named streams. A capacity quote needs the named
capacity quantities and receipts.

Choose a flat or indexed rate
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For capacity replacement, the default ``--quote-basis flat`` uses a
constant rate in the project cash-flow basis. Use ``--quote-basis indexed``
or ``quote_basis="indexed"``
to quote at the target stream's index reference. Add an ``indexation``
object with a nonblank, printable ``name``, an integer ``reference_year`` from 1 to
9999, and a ``multipliers`` schedule of finite, strictly positive factors
for exactly the capacity forecast years. These are supplied factors per
unit of the reference rate. They convert the quoted rate into each
payment year's rate in the declared project cash basis. The index
reference year describes the factor schedule. For real projects, the
separate ``price_base_year`` still identifies the purchasing power of
the modelled cash flows.

Use ``indexed_price_per_kw_year`` for a forecast stated as one rate at the
same index reference. Forecast cash then equals that rate times the
year's multiplier times its billed kW. Alternatively, use
``price_per_kw_year`` for forecast rates already in the project cash-flow
basis. An indexed quote reports a forecast rate and signed difference
only when the forecast explicitly uses the quoted index terms. A flat
quote compares only with a constant forecast in the cash-flow basis.

The solver excludes only the selected capacity stream inside the window.
It divides the residual cost PV by discounted billed kW-years, also
weighted by the index factors for an indexed quote. The output reports
the quote basis, index reference and selected multipliers alongside
the project currency and cash-flow basis. The solver puts unrounded
replacement receipts back into the same annual ledger, including
forecast receipts before and after the window.

Capture and replay the measure
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: sh

   uv run --locked lconrg portfolio samples/portfolio/named-capacity.json --measure capacity-break-even \
     --target capacity-contract --start-year 2030 --term-years 15 \
     --quote-basis indexed --replay-manifest capacity-replay.json --json
   uv run --locked lconrg replay capacity-replay.json --json

.. code-block:: python

   from pathlib import Path
   from lconrg import capture_replay, load_replay

   inputs, document = capture_replay(
       "samples/portfolio/named-capacity.json",
       portfolio=True,
       measure_request={
           "measure": "capacity-break-even",
           "target": "capacity-contract",
           "start_year": 2030,
           "term_years": 15,
           "quote_basis": "indexed",
       },
   )
   with Path("capacity-python-replay.json").open("x", encoding="utf-8") as output:
       output.write(document)
   assert load_replay("capacity-python-replay.json").measure.to_dict() == inputs.measure.to_dict()

The snapshot records the resolved case, target, term, quantities, index,
source files and result. Replay verifies these inputs and reproduces the
annual cash lines and quote on the recorded runtime from the embedded source
files. The same workflow captures project NPV and flat quotes. Measure
capture and replay use terminal output and reject the legacy CSV options.

Arithmetic check
~~~~~~~~~~~~~~~~

The CCGT produces 3,348,072 net MWh each operating year from 700 MW,
8,760 hours, 91% availability and 60% load. At £85/MWh, energy receipts
are £284,586,120. The sample contracts the plant's 700 MW at 90%
eligibility and a full paid year. The resulting 630,000 billed kW earn
£15,750,000 at £25 per kW-year, for £300,336,120 total annual receipts.
Fuel, carbon and O&M cost £241,342,932 a year. Discount the annual net operating cash and
the dated capex, maintenance and decommissioning payments at 8% real
to 2029. The base NPV is £122,518,603.98 in real 2026 GBP. Replacing
the 2030–2044 capacity receipts gives £2.27969405 per billed kW-year.
Replacing 2030–2054 gives £6.78191551. The shorter term keeps the £25
forecast for 2045–2054.

For the indexed run the sample supplies 1.00 in 2030, increasing by
0.01 per year to 1.24 in 2054. In 2030–2044, the indexed weight is
5,694,151.256077 discounted billed kW-years and the required rate is
£2.15891444 per billed kW-year at the 2030 index reference. The
2030–2054 rate is £6.26647410. Both apply the multipliers to produce
real 2026 GBP payments.

The separate synthetic control sets annual operating costs equal to the
£300,336,120 forecast receipts and adds £9,218,000 of 2029 capex. Its
base NPV is −£9,218,000. The 2030–2054 discounted weight is
6,725,108.998811 billed kW-years. At £25 the revised rate is
£25 + £9,218,000 / 6,725,108.998811 = £26.37068410 per billed kW-year.
For both cases, the solver reinserts the unrounded annual replacement
receipts and checks the resulting NPV. The reference tests allow £0.01
of absolute NPV error and £0.000000001 per kW-year of rate error.


Reconcile an external generation and storage schedule
-----------------------------------------------------

Run ``lconrg settle-schedule REQUEST.json`` from a development installation to
reconcile scheduled plant output, battery flows, connection imports and exports
and dated export cash. See :doc:`architecture/generation-schedules` for the
versioned request and reproducible case.
