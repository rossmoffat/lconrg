Rolling dispatch and solver boundary
====================================

``lconrg.optimise_dispatch`` replans at each decision and commits the first
action. Pass the delivery intervals, timestamped forecasts, a horizon counted
in delivery intervals, the initial asset state and a ``DispatchModel``. The
last windows shorten to the remaining delivery intervals. The result is
labelled ``rolling`` and holds committed actions, ending states and one
solver outcome for each attempted window.

Decision-time information
-------------------------

``DispatchInterval`` has a delivery start, delivery end and decision cutoff.
All timestamps require a time zone and are converted to UTC. Delivery
intervals must be ordered and non-overlapping, and decision cutoffs must
strictly increase and fall at or before their delivery starts. Gaps and
unequal durations are allowed. Use ``interval.hours`` to convert a constant
MW rate to MWh over the elapsed delivery time.

``DispatchForecast`` keys a complete snapshot by delivery start and
publication timestamp. For each delivery interval in a planning window,
the planner uses its latest snapshot published at or before the **first
decision's cutoff** for that window. A price may apply to delivery within
the planning horizon but still arrive too late for that decision. The
window receives only the chosen snapshots. Duplicate delivery/publication
pairs and a missing eligible row raise ``ValueError``. Publication timestamps
are supplied by the caller. Correctly recording when information became
available is essential for historical tests.

For an ex-post study, ``lconrg.perfect_foresight_dispatch`` takes one realised
market row per interval, solves the full timeline once and labels the result
``perfect_foresight``. The same model and initial state can be used in both
runs. Any comparison should value committed actions against the same
outturn prices outside the planner. The rolling API takes forecast rows
and produces actions and state, with no outturn settlement in the solve.

Model and solver
----------------

The model owns variables, units, physics and terminal conditions.
``formulate(window, state)`` receives a tuple of intervals, corresponding
read-only market mappings and a flag indicating whether the window reaches
the end of delivery. It returns a ``DispatchProblem`` with linear profit
coefficients to maximize, continuous or integer variables, variable bounds
and sparse two-sided linear rows. ``apply(interval, state, values, position)``
decodes one action and returns the new state. The rolling planner calls it
with position zero. The benchmark uses successive positions of the same
solution. A model should return independent state values, avoid changing
earlier states in place and use only its supplied window inputs. The
planner carries state implied by committed actions, so stochastic outturn
feedback belongs to the asset layer.

Install ``lconrg-uk[dispatch]`` to use the default local HiGHS backend through
`SciPy milp <https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.milp.html>`_.
Core installs can pass any callable that takes a ``DispatchProblem`` and
returns a ``DispatchSolve``. Use ``functools.partial(solve_highs, time_limit=...)``
or set a non-negative 32-bit ``node_limit`` for a per-window budget. The backend requests a zero
relative MIP gap and retains the SciPy status code and native diagnostic when
available. Confirmed infeasibility is distinguished from backend model errors
that share the same SciPy code. Optimality is the solver's status under its numerical rules.
The planner checks returned variable bounds, integrality and sparse rows
at an absolute tolerance of ``1e-6`` in the model's units. Choose scales
accordingly. Selection among tied optima is solver-dependent.

Terminations are ``optimal``, ``limit``, ``infeasible``, ``unbounded`` and
``solver_error``. On a non-optimal solve the planner returns the previously
committed prefix and the attempted solve's outcome. It applies no incumbent
from the failed or limited window. Invalid inputs and exceptions raised by
a custom model or solver propagate to the caller.

This boundary covers deterministic linear formulation and state carry.
Thermal unit rules, battery operating and degradation models, hybrids and
monthly settlement are delivered separately. Model feasibility over a
truncated horizon depends on the terminal policy supplied by the model.

Synthetic information-timing control
------------------------------------

Run the reference from a checkout with the dispatch extra installed::

   uv run --locked --extra dispatch python docs/examples/dispatch/rolling_dispatch.py

The reference adapter uses two one-hour delivery intervals, a lossless 1 MWh
store, 1 MW charge/discharge, and zero starting and ending energy. The
adapter prevents simultaneous charging and discharging. With one MWh bought
and sold, the gross margin is the sale price less the purchase price. The
first decision sees GBP 10 and GBP 6 per MWh, so buying would lose GBP 4.
A revision for the second interval is published after the first decision
and before the second, even though the second delivery is already inside
the first horizon. Rolling dispatch idles and earns GBP 0 whether the second
outturn is GBP 30 or GBP 80. Full hindsight charges and discharges one MWh
and earns GBP 20 or GBP 70, respectively.

When the initial window sees GBP 10 and GBP 30, rolling dispatch buys one
MWh and carries it into the next solve. A second outturn of GBP 20 settles
the committed actions at GBP 10, while the original plan implied GBP 20.
With two 30-minute intervals the 1 MW cap limits each leg to 0.5 MWh for
GBP 5 cash. Action, energy and cash are checked against these values at
absolute tolerance ``1e-8``. Two 15-minute intervals can discharge at most
0.5 MWh. Starting at 1 MWh with terminal zero is therefore infeasible and
no action is applied.
