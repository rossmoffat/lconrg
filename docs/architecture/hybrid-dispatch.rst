Hybrid dispatch, settlement and risk
=====================================

Use :class:`lconrg.HybridPlant` with :func:`lconrg.optimise_dispatch` and
:func:`lconrg.settle_hybrid_dispatch` to reconcile a renewable generator and a
co-located battery. Run the Python example with the optional dispatch extra.

.. code-block:: console

   uv run --locked --extra dispatch python docs/examples/dispatch/hybrid_dispatch.py

Physical and commercial boundary
--------------------------------

Supply available renewable AC MWh by UTC delivery start. The profile is fixed
and assumed known throughout planning. Each delivery first exports the smaller
of this quantity and the site MW limit times elapsed hours. Only site surplus
can charge the battery, and discharge can use only the headroom left by direct
renewable export. Unused renewable surplus is curtailed. Direct export remains
protected at negative prices. There is no grid charging.

``Battery.import_limit_mw`` and ``Battery.export_limit_mw`` specify the
battery's internal AC charge and discharge limits. The plant also observes
cell-side efficiencies, standing losses, capacity fade, scheduled augmentation
and replacements, and the opening and terminal state from the battery model.
Battery action ``import_mwh`` and ``export_mwh`` are the internal charge and
discharge. The parent interval reports eligible direct export, curtailment,
metered export and the carried battery state. Energy removed during replacement
and losses appear separately. Under this policy only one battery direction can
be available in any interval.

Supply the existing ``power_price_per_mwh`` forecast observations to the
rolling solver. At each cutoff it chooses battery flows using the prices
published by then and commits the first interval. Surplus has zero acquisition
cost, so the objective is incremental battery sale cash plus any inventory
value, less scheduled battery event costs. Set a nominal
``rolling_inventory_value_per_mwh`` if you want to value stored energy at
the ends of truncated look-ahead windows. The ordinary battery terminal
target and terminal value apply at the end of the actual run. Inventory
values guide dispatch and do not enter settled cash. A short horizon can
leave a scheduled terminal target infeasible.

Pass one ``HybridPrice`` with achieved price and scheduled market payment
date per completed delivery, in order. ``HybridSettlementTerms`` uses the
existing GB or IE local-day grid, 15/30/60-minute intervals, GBP or EUR and
the existing contract terms. Contract eligibility is direct renewable export.
The battery's metered discharge is sold at the achieved market price. The
power ledger already includes the underlying sales associated with a
financial difference contract. Use the ledger's monthly cash once. Net
operating cash deducts supplied augmentation and replacement costs on their
local delivery dates. A failed or inconsistent dispatch cannot be settled.

Alternatively, use :func:`lconrg.settle_hybrid_schedule` with one
``HybridFlow`` per interval. It validates the same connection, cell and
terminal rules, carries state across the full run, and does not invoke a solver.
The prescribed-flow tolerance is 1e-9 MWh at physical bounds and at the
terminal target. Solver flows may be trimmed to physical bounds within the
solver's 1e-6 tolerance and are then independently checked during settlement.
Use :func:`lconrg.perfect_foresight_dispatch` for a separately labelled
retrospective run with outturn in the objective.

The model covers one aggregate renewable profile and one battery behind a
fixed site export limit. Direct priority is an operating instruction, so the
solver does not shift contracted direct output or react to contract rates and
suspension rules. Use an upstream model for resource and forecast vintage
changes, plant conversion losses, hybrids with thermal or multiple storage
units, or site constraints that require grid charging, reserve, economic
renewable curtailment or joint contract optimization. Metered cash is before
tax and financing. The caller supplies remaining costs and finance assumptions.

Worked reference
----------------

Four active hours span 31 January and 1 February 2030. Other hours on the
two GB local days have zero renewable and zero market price. At 22:00, the
3 MWh renewable supply delivers 2 MWh directly and charges the battery
with the remaining 1 MWh. Charge efficiency of 0.8 leaves 0.8 MWh stored.
The following 2 MWh all exports directly. No battery discharge can fit
behind either January hour. The £1 per stored MWh truncated-window value
incentivizes charging even when the first two-hour window cannot sell it.

January's 4 MWh sell at £10 and £30/MWh for £80. A synthetic two-way £50
strike on direct renewable output adds 2 × £40 plus 2 × £20, giving £200.
The opening February forecast is £80 then £20. A 23:45 revision swaps
the prices on the spike path. The 00:00 decision now waits until 01:00.
Discharging the 0.8 stored MWh at 0.625 efficiency delivers 0.5 MWh for
£40. If the revision arrives at 00:15, the battery has already delivered
0.5 MWh for £10 at 00:00. Conversion losses are 0.2 + 0.3 = 0.5 MWh.
Renewable generation of 5 MWh reconciles to 4.5 MWh of site exports and
those losses. Curtailment and closing SOC are zero.

.. list-table::
   :header-rows: 1

   * - Outturn at Feb 01:00
     - Rolling cash Jan / Feb
     - Precomputed cash Jan / Feb
     - Hindsight cash Jan / Feb
   * - £80/MWh
     - £200 / £40
     - £200 / £10
     - £200 / £40
   * - £10/MWh
     - £200 / £10
     - £200 / £10
     - £200 / £10
   * - −£80/MWh (stress)
     - £200 / £10
     - £200 / £10
     - £200 / £10

The precomputed schedule commits to the first February hour using the early
forecast and is reused across the three achieved paths. The spike path loses
£30 relative to rolling, or 12.5% of £240, while the other paths match.
The absolute export-volume difference is zero on each path. With 60/40
weights on the spike and dip paths, expected cash is £228 rolling and
£210 fixed, a £18 shortfall. The stress has no probability weight. Hindsight
is a separate diagnostic on the same physical policy and outturn. A rolling
revision after the first February commitment earns the same £210 as the
precomputed schedule on the spike path. This particular fixed schedule's
error depends on timing and prices and cannot be extrapolated to other assets
or paths.

M5 replay
---------

The example maps each M5 price path into the hourly case inside the
``SimulationInputs.build_cash`` callback. It converts the signed monthly
payment cash to pence at the single financing close. The £220 zero-coupon
commitment defaults on the dip and stress in rolling mode. Observed default
mass is 2/5. The frozen approximation defaults on both weighted paths and
the stress for observed default mass one. Replay uses the original
``SimulationInputs`` and saved manifest to re-evaluate the selected draw.
For project use, keep the original asset-risk-to-availability mapping,
external hourly forecasts, schedules, contracts, solver configuration and
case inputs alongside the manifest. Version the scenario ID whenever these
or the cash mapping change. The example has zero residual resource risk and
uses a synthetic daily binding for the differing February hourly price.
The callback can use conditional draws to supply renewable availability
or other deterministic physical assumptions on each path.
