Thermal unit commitment
=======================

`Issue #179 <https://github.com/rossmoffat/lconrg/issues/179>`_ supplies a
single-unit thermal model for the :doc:`rolling-dispatch` API. Import
``ThermalUnit`` and ``ThermalState`` from ``lconrg``, and pass the unit as
``model`` to ``optimise_dispatch``. The existing ``dispatch`` extra installs the
optional local HiGHS backend. A caller may supply a compatible MILP solver
through the existing solver interface.

Physical and price inputs
-------------------------

The model accepts an ordered curve of ``(net MW, MWh of fuel per hour)``
points. Its first and last points set the minimum online and nameplate
output. A one-point curve fixes the online output. Adjacent points are
interpolated linearly, with one segment selected while online. This retains
the supplied curve when its slopes decrease or fuel prices are negative.
An offline unit has zero electrical output and fuel use.

Each forecast vintage supplies a complete row in one currency and on
one consistent fuel energy basis.

* ``power_price_per_mwh`` is the price per net exported MWh.
* ``fuel_price_per_mwh`` is the price per MWh of fuel.
* ``carbon_price_per_t`` is the price per tonne of emissions.
* ``available_mw`` is the available net capacity between zero and nameplate
  inclusive. Zero is a full outage. Capacity below minimum forces the unit
  off even if the resulting model is infeasible.

Signed prices are allowed. The action reports generation, fuel and
emissions separately. Multiply scheduled MW and hourly fuel burn by
elapsed delivery hours, then multiply fuel by the supplied tonnes per fuel
MWh for emissions. Cash margin is electricity revenue less fuel, carbon,
variable operating cost and any fixed startup or shutdown cost. Transition
costs are charged once at the beginning of the interval where status changes.
Use ``ThermalAction.margin`` with outturn prices to value already committed
actions. An outturn outage is a physical forecast error requiring separate
reconciliation. Pricing an action does not change its delivered quantities.

Timing and feasibility
----------------------

Use contiguous delivery intervals. UTC elapsed time handles changing
interval lengths and clock changes. The commitment is constant throughout
each interval, and MW is the scheduled average for calculating energy.
When adjacent intervals are online, the change in scheduled MW is limited
by the corresponding ramp rate times the current interval's hours. The
opening MW supplies the prior scheduled level at the first interval.
A startup limits the new online MW and a shutdown limits the preceding
online MW through separate configurable caps. Omitted ramp limits and
transition caps permit the full nameplate change. The model does not
resolve trajectories inside an interval.

The opening state supplies status, scheduled MW and the elapsed duration
in that status. Minimum on and off requirements use elapsed timedeltas,
with equality allowing a transition at the next interval boundary.
Every committed step returns a state carrying the new clock, scheduled MW
and delivery end. Pass that state directly to continue on the next
contiguous interval. Minimum durations may extend past the last modeled
interval. There is no forced terminal shutdown, terminal credit or
restriction on a late start beyond the modeled window. Use sufficient
look-ahead and retain the returned state when continuing a run.

Each rolling solve uses only rows published at or before that decision,
including for outages. A newly visible future outage can make a later
solve infeasible if minimum run or shutdown limits bind. Infeasibility
preserves the committed prefix and makes no new action. An outage never
waives minimum run or transition limits. The separate
``perfect_foresight_dispatch`` API solves using the complete realised path
and labels the result as hindsight.

Coverage includes one unit, supplied market prices and availability,
constant emissions per fuel MWh, and one currency. Startup fuel or
emissions, ancillary revenue, market bidding, settlement and coordination
with other units are outside this model. Cash results and MW are subject
to the selected solver's numerical tolerances. Thermal problems disable
local HiGHS presolve because older versions misclassified some feasible
schedules or chose suboptimal loads with presolve enabled. This can make
large windows more expensive to solve. The independent checks use short
synthetic horizons.

Worked reference
-----------------

Run ``uv run --locked --extra dispatch python docs/examples/dispatch/thermal_dispatch.py``.
The three one-hour periods have power prices £100, £10 and £200/MWh.
When online the 1 MW unit uses 2 MWh of fuel at £10/MWh-fuel and emits
0.5 t at £20/t, for £30 of variable cash per hour. The unit starts off,
must stay on for two hours after a start, and is unavailable in period
three. With instantaneous transitions and no shutdown charge, the only
feasible schedules are off throughout and on/on/off. The second hour
contributes a negative £20 spread. At a £40 startup cost the on/on/off
schedule yields £10 against £0 for remaining off. A £60 startup cost
changes its value to −£10, making remaining off optimal. The example
checks the schedules and margins through both entry points at absolute
tolerances of 1e-8 MW and GBP.
