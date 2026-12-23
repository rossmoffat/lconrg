Financed project simulation
===========================

Use :func:`lconrg.simulate` with :class:`lconrg.SimulationInputs` to
evaluate one financed asset against supplied joint market paths. Load the
market file with :func:`lconrg.load_market_paths` or restore a market capture.
Supply an :class:`lconrg.AssetRiskModel` with its conditional demand or
weather bindings and retain the original :class:`lconrg.FrozenFinancing`.
The project's deterministic cash mapping receives a whole market path and a
conditional risk draw. It returns :class:`lconrg.SimulationCash` with dated
CFADS, direct FX quotes, future rate fixings and any explicit cures or
recoveries. Use the same mapping to supply :func:`lconrg.replay_financing`
for a single deterministic scenario. Both routes use the same frozen-debt
calculation. Draws cannot resize the debt or change its committed schedule.

.. code-block:: python

   from lconrg import replay_simulation_draw, simulate

   result = simulate(
       inputs,
       seed=175,
       draws_per_path=3,
       method="latin-hypercube",
       batch_size=3,
       workers=2,
   )
   draw = replay_simulation_draw(
       inputs, result, path_id="calm", draw_index=1,
   )

The runnable control supplies ``inputs`` and uses only the public Python API.

.. code-block:: console

   uv run --locked python docs/examples/risk/financed_simulation.py

Sampling and weights
--------------------

Both methods hold the complete joint market path fixed. Every path receives
the same caller-specified number of conditional draws, including unweighted
stresses and paths with explicit zero weight. A weighted draw receives exactly
the original decimal path weight divided by draws per path, represented as a
rational number. A stress has weight ``None``. The engine neither estimates
the path weights nor samples individual market series.

The default Monte Carlo method uses the existing PCG64 normal sampling.
Latin hypercube sampling assigns an independently shuffled stratum per
market path and independent period-factor innovation dimension. Each stratum
is jittered once, then converted through the inverse standard normal CDF.
The same correlation, AR(1), marginal distributions and conditional quantity
rules apply to both methods. Latin hypercube stratification applies before
dependence and marginal transforms. Individual Latin hypercube draws are
dependent. For a sampling-error estimate use independently seeded complete
designs, holding the external path weights fixed. This interface reports raw
draws and accounted probability mass.

An unsigned 128-bit run seed produces one seed per path ID and one seed per
zero-based draw index within each path. A draw's identity is its
``(path_id, draw_index)`` within the saved design. Path order, batch size,
and worker count leave the design and reported order unchanged. Threads
evaluate batches on one machine. The cash and weather mappings must be
deterministic, thread-safe with multiple workers, independent of execution
order, and use immutable external inputs. The API holds all results in
memory and retains the current path's full Latin hypercube design. A single
Latin hypercube replay rebuilds that path's permutations and evaluates only
the requested draw. Throughput depends on the mapping, the workload and
the Python runtime.

Failure and replay
------------------

Each draw finishes with a result, including any economic default, or a
failure stage and exception class. A failed draw receives neither a
replacement sample nor a synthetic cash result. The full weight survives
in ``failed_weight``. ``economic_default_weight`` is the observed default mass.
If positive-weight draws failed, the true default mass under this design
lies between the observed default mass and that mass plus failed weight.
Inspect the failed records before calculating unconditional estimates.
System interruption and memory exhaustion abort the run.

Store ``result.manifest`` as UTF-8 JSON without editing its canonical text.
It binds the design, market metadata and fingerprints, model, financing,
bindings, runtime settings and caller-supplied scenario ID. Keep the
original inputs and mappings separately. Version the scenario ID whenever
code, cash assumptions, or external dependencies used by either mapping
change. Use the same environment and numeric settings for replay. The
checksum detects accidental changes. The manifest contains identifiers and
source metadata, so treat it as project data.

When the original result is available, pass it to
:func:`lconrg.replay_simulation_draw` to validate the entire draw set before
replaying one draw. This checks every planned identity, the exact path and
conditional draw weights, each draw's association with the original manifest
and scenario, and whether each draw originally failed. To replay a saved plan
without the outcomes, pass the original manifest string and matching inputs.
Manifest-only replay verifies the supplied inputs and runtime against that
plan. For example, two manifests for different draw counts can both be valid
for the same inputs. Use the result form to detect substitution in a set of
outcomes.

This API uses the existing single-facility frozen-financing perimeter. The
caller supplies the deterministic project cash conversion, including the
timing and financial effect of asset-risk increments. No market forecasts,
calibration, portfolio dependence, or probability weights for stress paths
are inferred. Cross-platform bitwise replay, calibrated risk estimates and
lender approval require separate evidence.

Independent calculation
-----------------------

The worked input closes one sterling facility at 100 pence of principal
with zero coupon and no opening cash or reserves. The contract requires
100 pence at maturity and defaults after one unpaid close. The synthetic
windy path supplies 125 pence of CFADS. It pays 100 pence, leaves 25 pence
before distributions, and has coverage of 1.25. The calm path supplies
75 pence, pays 75 pence, defaults and retains 25 pence of unpaid principal.
The high-gas stress supplies nothing and defaults with the full 100 pence
unpaid. The scheduled payment remains 100 pence in every path.

The windy and calm paths have weights 3/4 and 1/4. Expected cash available
for service is 112.5 pence. Expected principal paid is 93.75 pence and
unpaid is 6.25 pence. Observed default mass is exactly 1/4. The stress
appears in the audit without contributing to probability mass. Tests use
zero-penny tolerance and exact fractions. The failure control uses one
failed project-cash mapping on a windy draw out of 17, leaving an exact
failed weight of 3/68 and the same observed default mass. It replays that
draw and separate calculated defaults by path ID and draw index.
