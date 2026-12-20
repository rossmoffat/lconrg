Compare annual project measures
===============================

Use the same named project on both sides of a comparison. The result includes
each requested measure and the annual results behind it. The examples require an installed
development build that includes the refresh API and the repository sample files.

Command line
------------

From the repository root, run each alternative against the same base:

.. code-block:: sh

   lconrg portfolio samples/portfolio/named-capacity.json \
       --overrides samples/portfolio/refresh/fuel.json \
       --measure lcoe --measure project-npv --measure capacity-break-even \
       --target capacity-contract --start-year 2030 --term-years 15 \
       --quote-basis indexed --audit-csv fuel-audit.csv --json
   lconrg portfolio samples/portfolio/named-capacity.json \
       --overrides samples/portfolio/refresh/capex.json \
       --measure lcoe --measure project-npv --measure capacity-break-even \
       --target capacity-contract --start-year 2030 --term-years 15 \
       --quote-basis indexed --audit-csv capex-audit.csv --json

Use ``--compare updated.json`` for a complete alternative manifest. Omit
``--json`` to display the two values for each measure and the change or its
blocking reasons. Repeat ``--measure`` to request several distinct measures.
The default is ``project-npv``. A capacity quote requires a start year and
positive term. Select a target stream or let each scenario select its sole
capacity stream. The default quote basis is flat. Pass ``--quote-basis indexed``
to request the stream's index convention. If the base has several members,
pass ``--case NAME``. The alternative must contain that same ID. Choose one
alternative mode. ``--audit-csv`` writes a comparison audit to a new path.
Use ``--replay-manifest`` to save the comparison inputs and resolved result
for offline use. The standalone portfolio CSV flags apply to their existing workflows.

Python
------

.. code-block:: python

   from lconrg import compare_measures

   base = "samples/portfolio/named-capacity.json"
   for filename in ("fuel.json", "capex.json"):
       result = compare_measures(
           base,
           overrides=f"samples/portfolio/refresh/{filename}",
           measures=["lcoe", "project-npv", "capacity-break-even"],
           target="capacity-contract",
           start_year=2030,
           term_years=15,
           quote_basis="indexed",
           audit_csv=f"{filename.removesuffix('.json')}-audit.csv",
       )
       for measure, change in result["measures"].items():
           print(measure, change["base"], change["alternative"], change["delta"])
           print(change["reasons"])

Use ``compare="updated.json"`` for a complete alternative and ``case="ccgt"``
to select a member. The Python dictionary contains the same data as the CLI
JSON. Each scenario includes its annual cash flows, named receipts, applicable
billed kW, valuation basis and input source labels. The ``lcoe`` record
includes GBP cost lines, generation, discount factors and financial settings.
The ``quote`` record includes the selected terms, discount weight and repriced
NPV. For sparse edits
``assumptions_changed`` records the declarations before and after the edit,
including whether the base explicitly supplied the field. For complete
manifests the list compares declarations from the selected member, its case
file, shared financial settings and the selected market reference. It records
each declaring file, additions and omissions, and the resolved paths of changed
references. It also reports differences in the resolved prices and basis of
market CSVs within the operating window. The path array identifies each field
even when a stable stream ID contains punctuation. Changed declarations can
include inputs shadowed by a higher-priority layer.

Override fields and source paths
--------------------------------

In the overlay use the same field names as in the manifest. Put per-case
fields under ``cases`` and the selected ID. For named receipts put edits inside
``annual_receipts.streams`` under an existing stream ID. Shared financial
edits go under the top-level ``financial`` section. Edit the selected named
market's reference under the top-level ``markets`` section. Keep the original
case file, project model and receipt identities. When requesting project NPV
or a capacity quote, plant, operating, financial and market edits require
shared annual costs. LCOE alone also supports plant-only cases.

Omitting a field inherits it. A supplied schedule replaces the entire schedule.
A supplied scalar can replace a profile where the field accepts a scalar.
Zero is an input. Empty sparse outlay schedules remove the scheduled outlays.
Required operating and receipt profiles must include their applicable years.
Duplicate keys, unknown IDs or fields and ambiguous sources cause an error.
Null is accepted only for supported optional scalar or configuration fields.

Member financial fields take precedence over shared ones, which take precedence
over case-file fields. Edit an already shadowed field in the member section.
Relative CSV paths resolve against the directory of the case file, manifest or
overlay that declares them. A replacement CSV must carry the original market
columns and cover the applicable operating years. Unchanged references retain
their original source. CSV prices still undergo the normal basis and provenance
checks. The comparison reads the source files and returns results in memory.

Annual audit CSV
----------------

The audit has paired base and alternative columns. Each row identifies the
case, valuation view, year, metric and applicable named stream. Values carry
their units, valuation date or year, price basis and reference period. The
project rows cover annual output, capex, operating and lifecycle cash, aggregate
receipts, discount factors and discounted cash. Separate named receipt and billed
kW rows tie back to the project totals. Add either aggregate or individual receipt
cash when reconciling a total, since both describe the same receipts. The LCOE
view shows the cost and generation lines used in the ratio.

Each view uses its valuation comparison rules before reporting annual changes.
A blank delta comes with a reason. A missing year or an unspecified billed
quantity stays blank. Within the project calendar a sparse receipt year with
no event has zero cash, whereas a missing forecast price stays blank. If
capacity repricing succeeded with an incomplete forecast, the audit can still
show costs, generation and discounting for that case. Forecast revenue and
discounted net cash stay blank.

Python and CLI generate the same CSV. Choose a new path for each run. The
export preserves existing files and links, including the input files. If an
audit cannot be completed, the destination does not receive a partial file.

Replay a saved comparison
-------------------------

Capture the comparison by appending ``--replay-manifest fuel-replay.json``
to the first command. Copy the manifest to a directory with the matching
installed runtime. Regenerate the report and annual audit there:

.. code-block:: sh

   lconrg replay fuel-replay.json --json --audit-csv replay-audit.csv

Python can capture a comparison with
:func:`lconrg.capture_comparison_replay`. It accepts the same case, alternative
and measure options as the comparison and returns the resolved replay inputs
and manifest JSON. :func:`lconrg.load_replay` verifies a saved manifest entirely
from its embedded inputs. Use ``inputs.comparison.to_dict()`` to obtain the
report or ``inputs.comparison.write_audit_csv("replay-audit.csv")`` to export
the audit to a new file. See :doc:`architecture/calculation-replay` for the
runtime requirements and how the inputs and result are verified.

Reconcile the examples
----------------------

The annual real GBP values use 2026 prices and an 8% real hurdle to 2029.
The fuel example replaces £24/MWh of fuel with a full £25/MWh forecast for
2030–2054. Net output remains 3,348,072 MWh per operating year. At 55%
efficiency the fuel increase adds approximately £6,087,403.64 to each year's
cost and reduces project NPV by £64,981,671.39, from £122,518,603.98 to
£57,536,932.59. LCOE increases from £86.27613945 to £88.09432127 per net
MWh. The indexed replacement rises from £2.15891444 to £13.57091747 per
billed kW-year for 2030–2044. The quote retains the capacity forecast for
2045–2054.

The capex example moves the two investments from 2028 and 2029 to 2029 and
2030. Total capex stays at £480m. Discounted to 2029 the costs are
``£200m × 1.08 + £280m = £496m`` and
``£200m + £280m / 1.08 = £459.259259m``. The capital payment in 2028
disappears. The example reports both values for each measure and withholds
the deltas because the alternative ledger starts in 2029. To declare a
common horizon for all three measures, set ``"development_cost_gbp": {"2028": 0}``
in the base case's ``shared_annual_costs`` so the inherited zero outlay anchors
both scenarios. The matched-horizon NPV increase is £36,740,740.74. LCOE
falls by £1.02800290 per net MWh and the indexed quote falls by £6.45236473
per billed kW-year.

The comparison withholds deltas when the currency, cash-flow basis, real
price year, valuation year, hurdle, cash horizon, cost model or named receipt
scope differ, or when a required basis is unspecified. LCOE also checks the
operating periods and preserves the comparison warnings. Capacity additionally
checks the stream ID, positive paid years, explicit paid-year fractions when
applicable, and the index name and reference year. Eligibility, contracted
capacity and forecast factors under the same index reference can vary without
changing the declared term. A forecast price missing inside the replacement
window can leave NPV unavailable while the replacement itself still compares.
Missing retained forecasts prevent repricing. These are annual pre-tax
unlevered measures. The comparison exports JSON and an optional annual audit
CSV and can be captured for offline replay. The independent analyst checkpoint
follows completion of the comparison workflow.
