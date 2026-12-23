Battery dispatch
================

Import ``Battery``, ``BatteryState``, ``BatteryMaintenance`` and
``BatteryReserve`` from ``lconrg``. Pass the model and opening state to
``optimise_dispatch`` or to the separately labelled
``perfect_foresight_dispatch`` benchmark. The optional ``dispatch`` extra
provides the local HiGHS solver. The forecast field
``power_price_per_mwh`` is a signed AC price in one caller-chosen currency.
The same price prices either grid flow. Use the delivery's actual price
with the returned action's ``margin`` method to reconcile cash. Rolling
decisions use the latest forecast published by the decision cutoff and
commit one interval per solve.

Energy and capacity
-------------------

Inputs give AC import and export limits in MW, separate efficiencies,
and opening stored and usable energy in MWh. The model multiplies power
limits by actual elapsed delivery hours and selects one flow direction.
Charging adds AC import times charge efficiency to cell energy. Discharging
removes AC export divided by discharge efficiency. Delivery intervals must
be contiguous. Each committed action carries both the energy and usable
capacity to the next decision. Save the returned state to continue a run.

Scheduled maintenance applies at the delivery start. Augmentation adds
empty capacity. Full replacement retires all the existing capacity and
discards any stored energy before adding the new empty capacity. The model
books the supplied cost once on the maintenance action. On the remaining
opening inventory, hourly standing retention compounds over elapsed hours.
Calendar fade is a linear MWh deduction per hour. Cycling fade is a linear
capacity deduction per MWh of cell-side throughput, counting both charge
and discharge. End energy is bounded by remaining usable capacity. Fade
beyond the available capacity is infeasible. Losses and capacity deductions
are separately reported, with numerical accuracy subject to solver
tolerances. Optional loss and fade coefficients model idealized zero loss
or zero fade when left at their defaults.

One fixed availability commitment can be supplied per delivery start.
Positive MW reserves export and negative MW reserves import. The scheduled
flow may only use the same direction, with its MW plus the commitment
within the grid limit. Export reserve needs enough final cell energy
for full activation. Import reserve needs enough residual capacity for
full activation and the additional cycling fade it would cause. The
activation duration can be shorter than delivery. Availability cash
is the contracted price per MW-hour times absolute committed MW times
elapsed delivery hours. The audit tracks scheduled energy and reserve
separately. It assumes zero actual activation.

Terminal policy and boundaries
------------------------------

The optional equality ``terminal_energy_mwh`` and signed
``terminal_value_per_mwh`` apply when the solve includes the final
delivery. Windows ending earlier have a free end state. The value is per
stored MWh and can be calculated separately using ``terminal_value`` on a
completed result. Realised margin includes the energy transaction, reserve
availability and any event cost. A short look-ahead can leave a later
target or commitment infeasible. Solver failures return their status and
the committed prefix. Battery solves disable local HiGHS presolve as in the
thermal adapter. Numerical and runtime performance on long horizons are
unmeasured.

These rules cover an aggregate battery with fixed maintenance and reserve
schedules known at the start of a run. They do not estimate degradation,
choose investment dates, model actual activation, or represent concurrent
bidirectional commitments, intra-interval trajectories, or a shared
connection with other assets. The example coefficients are synthetic.
Portfolio settlement and risk integration sit outside this API.

Worked reference
----------------

Run ``uv run --locked --extra dispatch python docs/examples/dispatch/battery_dispatch.py``.
Two half-hour prices are £8 then £40/MWh. Charging at the 2 MW import
limit buys 1 MWh for £8 and stores 0.8 MWh. Remaining cell energy is worth
£20/MWh, while second-period export earns £30 per withdrawn cell MWh
at 75% discharge efficiency. Export at the 0.6 MW limit sells 0.3 MWh
for £12, drawing 0.4 MWh from the cell. The other 0.4 MWh is worth £8.
Grid cash is £4 and the terminal value is £8. In the second period,
charging costs £50 per stored MWh, above its terminal value. These
marginal returns and limits give the £12 optimum.
