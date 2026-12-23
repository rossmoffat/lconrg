Conditional risk reporting
==========================

Use :func:`lconrg.summarize_simulation_risk` on a financed simulation. Supply
a project return measure with one name and unit across all draws. Its mapping
owns the valuation assumptions, the sign and basis, and can return ``None``
for an undefined result such as an IRR with no unique root. Optionally supply
named scalar driver mappings. The report uses one project and financing
currency. Run separate reports for different bases or currencies.

Probability accounting
----------------------

Original joint market weights multiply the conditional draw weights. The
report requires one row for every planned path and draw index. It checks the
original manifest and scenario, path and draw seeds, exact per-draw and path
weights, and the original failure recorded for each row. The weighted mass
sums to one. Zero-weight paths and named unweighted stresses are required
audit rows and contribute no probability mass. Every economic default with a
computed ledger counts as a calculated draw. A computational failure has
unknown loss and event status.

Use the result returned by the engine. In-memory reconstruction is supported
with its original manifest and complete tuple of original draw objects,
including reordering that tuple. The engine sorts the audit rows by path ID
and draw index. Combining different designs, dropping rows or modifying
weights or failure outcomes raises a validation error before the project return
and driver mappings run. The same checks reject a substituted asset-risk
result or financing ledger. The checks use in-memory source metadata to
detect inconsistencies. They provide no authentication of externally supplied
data and do not recompute the asset risk, project cash or financing ledger.
The scenario ID is caller-supplied. Reusing it for changed callbacks or other
unrecorded assumptions can give distinct outcomes the same manifest. For a
saved design, keep the manifest and original versioned inputs and rerun the
simulation to recover results.

The lower bound for unconditional default or first covenant breach is the
observed event mass. The upper bound adds all failed mass. Timing reports
the first-event mass on each close with positive observed mass, along with
its cumulative bounds through that close. The calculated-only probability
divides the observed mass by the calculated weight for the event. Monetary and return summaries divide by
their own measured mass. The report exposes the denominator and the
additional unavailable mass attributable to an undefined return.

Without a caller allowance, any missing positive mass suppresses estimated
aggregates. A caller can set an absolute probability mass tolerance in
``[0, 1)``. Aggregates are suppressed when missing mass exceeds that
tolerance, or when there is no measured mass. Exactly at the tolerance,
calculated-only estimates are available and still labelled with their actual
denominator. Observed masses, unconditional bounds and individual audit rows
remain visible. An allowed threshold controls disclosure of estimates. It
provides no bound on the omitted monetary or return outcomes.

Measures and statistical conventions
------------------------------------

The lender loss measure is terminal unpaid principal plus unpaid interest
at the last modelled close, plus principal and interest written down over
the ledger. It is in undiscounted financing-currency minor units and measures
exposure remaining at the supplied horizon. It includes recoveries already
applied in that ledger. Peak closing liquidity deficit is the largest sum,
at one close, of negative unrestricted cash, remaining reserve target
shortfall and outstanding due service (including accelerated debt). It is
a residual close deficit after recorded funding, with the first date at
which a positive peak occurs. Neither measure projects future recoveries or
intraperiod funding.

The weighted percentile is the smallest observed value with cumulative
measured weight at least the requested percentile times the denominator.
The percentile endpoints return the minimum and maximum measured values.
The accompanying strict exceedance is the measured weight of strictly
larger values divided by the denominator. Thus a percentile and its
exceedance can differ from complementary probabilities when outcomes tie.
Expected shortfall averages the largest lender losses over the requested
upper tail, splitting the boundary observation's weight as needed. It
includes zero and positive lender losses across all measured draws.

For return, loss and liquidity distributions, the driver summary splits
weighted population variance into variance of calculated path means and
mean within-path variance. Both components use measured path mass. Supplied driver scores
are within-path centered weighted correlations with the outcome. An
undefined correlation is reported when the within-path variance of either
term is zero. This decomposition and the driver associations describe
the calculated sample. A score gives no causal allocation or estimate of
market-path likelihood.

Diagnostics report positive-weight draw counts, Kish effective count of the
measured weights and, where valid, the stratified Monte Carlo variance
estimate for the full-design mean. The latter is the sum over paths of
squared original path weights times sample variance divided by path draw
count. It requires the original complete design and at least two equally
weighted conditional draws per positive-weight market path. It applies separately to
the return, loss, liquidity and event means or probabilities. Quantiles, tail
means and driver scores have no reported standard errors. Latin hypercube
draws are dependent within a design. For their sampling error compare
independent complete designs with separate seeds and identical market
weights. These diagnostics exclude uncertainty in market weights, data,
valuation assumptions or model calibration.

Analyst example
---------------

From the repository root run the synthetic example.

.. code-block:: console

   uv run --locked python docs/examples/risk/conditional_risk_report.py

For an installed wheel, copy both example Python scripts and the market JSON
and CSV to one directory and run ``python conditional_risk_report.py``
with that wheel's Python. Use the Python API for conditional risk reporting.
The CLI continues to support deterministic project valuation.

Calm has original weight 0.70, of which 0.35 has no lender loss and
0.35 has a 10p terminal unpaid amount without economic default. Windy has
weight 0.30, split into three 0.10 masses. One has a 20p loss without
economic default. One misses two closes and defaults with 60p unpaid.
One fails, with unknown loss and default status. The unweighted stress has
1,000p of lender loss and appears in the audit.

Calculated mass is 0.90 and observed default mass is 0.10. The
calculated-only default probability is 1/9 and the unconditional bounds
are [0.10, 0.20]. At the explicit tolerance of 0.10 the worst 20% of
calculated mass is 0.18. It includes all 0.10 at 60p and 0.08 of the
0.10 at 20p. Expected shortfall is (6 + 1.6)/0.18, or exactly 380/9
pence. The default tolerance of zero suppresses this estimate.
