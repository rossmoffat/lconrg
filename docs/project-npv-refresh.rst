Compare an annual project NPV
=============================

Use the same named project on both sides of a comparison. The result includes
each NPV and the annual cash flows behind it. The examples require an installed
development build that includes the refresh API and the repository sample files.

Command line
------------

From the repository root, run each alternative against the same base:

.. code-block:: sh

   lconrg portfolio samples/portfolio/named-capacity.json \
       --overrides samples/portfolio/refresh/fuel.json --json
   lconrg portfolio samples/portfolio/named-capacity.json \
       --overrides samples/portfolio/refresh/capex.json --json

Use ``--compare updated.json`` for a complete alternative manifest. Omit
``--json`` to display the two NPVs and the change or its blocking reasons. The
comparison defaults to ``--measure project-npv``. If the base has several
members, pass ``--case NAME``. The alternative must contain that same ID.
Choose exactly one alternative mode. Comparison cannot be combined with
capacity quote, portfolio DCF, CSV or replay options.

Python
------

.. code-block:: python

   from lconrg import compare_measures

   base = "samples/portfolio/named-capacity.json"
   for filename in ("fuel.json", "capex.json"):
       result = compare_measures(
           base, overrides=f"samples/portfolio/refresh/{filename}"
       )
       change = result["measures"]["project-npv"]
       print(change["base"], change["alternative"], change["delta"], change["reasons"])

Use ``compare="updated.json"`` for a complete alternative and ``case="ccgt"``
to select a member. The Python dictionary contains the same data as the CLI
JSON. Each scenario includes its annual cash flows, named receipts, applicable
billed kW, valuation basis and input source labels. For sparse edits
``assumptions_changed`` records the declarations before and after the edit,
including whether the base explicitly supplied the field. For complete
manifests this field is null. Use the scenario records to inspect both results.

Override fields and source paths
--------------------------------

In the overlay use the same field names as in the manifest. Put per-case
fields under ``cases`` and the selected ID. For named receipts put edits inside
``annual_receipts.streams`` under an existing stream ID. Shared financial
edits go under the top-level ``financial`` section. Edit the selected named
market's reference under the top-level ``markets`` section. Keep the original
case file, project model and receipt identities. Plant, operating, financial and market
edits require shared annual costs.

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

Reconcile the examples
----------------------

The annual real GBP values use 2026 prices and an 8% real hurdle to 2029.
The fuel example replaces £24/MWh of fuel with a full £25/MWh forecast for
2030–2054. Net output remains 3,348,072 MWh per operating year. At 55%
efficiency the fuel increase adds approximately £6,087,403.64 to each year's
cost and reduces project NPV by £64,981,671.39, from £122,518,603.98 to
£57,536,932.59.

The capex example moves the two investments from 2028 and 2029 to 2029 and
2030. Total capex stays at £480m. Discounted to 2029 the costs are
``£200m × 1.08 + £280m = £496m`` and
``£200m + £280m / 1.08 = £459.259259m``. The capital payment in 2028
disappears. The example reports both NPVs but withholds the delta because
the alternative ledger starts in 2029. To declare a common horizon, add a
named ``other`` receipt with an explicit ``"cash": {"2028": 0}`` to the base
so the unchanged receipt anchors both scenarios. The matched-horizon NPV
increase is £36,740,740.74.

The comparison withholds deltas when the currency, cash-flow basis, real
price year, valuation year, hurdle, cash horizon, cost model or named receipt
scope differ, or when a required basis is unspecified. This is annual pre-tax
unlevered NPV. LCOE, capacity quote comparison, component-level audit CSV
and the independent analyst checkpoint are later parts of the workflow.
