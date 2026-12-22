Conditional asset risk
======================

:func:`lconrg.sample_asset_risk` samples one asset on one path imported by
:func:`lconrg.load_market_paths` or :func:`lconrg.replay_market_paths`. The
market path stays fixed. Its weight or unweighted stress status, dates,
source vintage, as-of date and file hashes retain the original meanings.
The sampler has no market marginal for price, weather, FX, rates, inflation
or aggregate demand.

Assumptions and outputs
-----------------------

Give :class:`lconrg.AssetRiskModel` an assumption ID, ordered factors, a
latent correlation matrix in that order and a shared persistence coefficient.
Use one factor per kind. :class:`lconrg.UniformRisk` specifies two finite
bounds, which may coincide. :class:`lconrg.BernoulliRisk` specifies a
probability and severity for a draw of zero or that severity. Probabilities
of zero and one and zero severities are supported. The model supplies no
default distributions or calibrated parameters. Each draw uses the
following units.

.. list-table::
   :header-rows: 1

   * - Kind
     - Interpretation
   * - ``construction_cost``
     - Nonnegative fractional cost increment over a supplied construction
       cost basis.
   * - ``construction_delay``
     - A Bernoulli delay in nonnegative whole calendar periods of the path.
   * - ``outage``
     - Fraction of exposed operating quantity lost in the period, in [0, 1].
   * - ``degradation``
     - Fractional period loss of performance, in [0, 1].
   * - ``maintenance``
     - Nonnegative fractional increment over a supplied maintenance cost.
   * - ``counterparty``
     - Fraction of exposed receivables lost in the period, in [0, 1].
   * - ``demand_residual``
     - Fractional change to the supplied period demand MWh, with lower
       support of −1.
   * - ``resource_residual``
     - Fractional change to deterministic resource potential MWh, with lower
       support of −1.

Use the externally supplied demand series directly. For resource potential,
pass the IDs of the conditioning weather series and a deterministic function
that maps those values and the observation date to period MWh. The response
receives only the selected weather fields. It should encapsulate the analyst's
resource conversion and avoid drawing additional uncertainty. The sampler
records the deterministic and conditional quantities side by side. The
conditional quantity is the baseline times one plus the residual draw.
With an absent or zero residual, it returns the baseline exactly.

Any declared demand or resource residual requires the corresponding baseline
and an explicit ``residual_scope="excluded-from-market-path"`` declaration.
Use that declaration only after establishing that the supplied series and
resource response omit the proposed residual. Apply the same reasoning to
conditional construction, outage and other asset assumptions. For example,
an outage increment must exclude production losses already included in the
weather response. The API can check bindings and support. Establishing
residual scope, estimating parameters and selecting path-dependent assumptions
require project evidence from the caller. There are no probabilities or
effects for an exposure that has not been supplied.

Draws are period-level technical inputs. The current scope covers a common
daily, monthly or annual grid and one asset. Application to sequential
construction spend, outage durations, cumulative degradation, maintenance
schedules, absorbing default, recovery and financed cash flows requires an
explicit downstream contract or engineering model. Cross-asset copulas,
different persistence by factor, time-varying marginals within one call and
unlisted distributions are outside this interface. Callback errors, invalid
inputs and nonfinite quantities raise before any path result is returned.

Dependence and numerical rules
------------------------------

The latent first period has standard normal marginals and correlation
``C``. Subsequent periods use the previous latent vector times ``phi``,
plus an independent vector with correlation ``C`` times
``sqrt((1 - phi) * (1 + phi))``. The latent cross-factor correlation at
lag ``h`` is ``C[i, j] * phi**abs(h)``. A coefficient of one repeats
the latent vector and minus one alternates its sign. The transformations from
normal quantile to exposure are monotone. Pearson correlation of resulting
draws depends on their marginals.

The matrix must be symmetric with unit diagonal and bounded entries.
Singular positive semidefinite matrices are supported. Exact ±1 entries
require matching signed correlation rows and enforce that relationship in
the factorization. Negative eigenvalues below the roundoff bound
``-8 * eps(float64) * size * max(1, largest_eigenvalue)`` raise. Negative
eigenvalues within that bound are assigned zero and the largest adjustment
is reported as ``correlation_roundoff``. Quantities and marginal draws
have no automatic clipping or fallback distribution.

Replay and example
------------------

The return value records the exact unsigned 128-bit seed, factor order,
model assumptions, algorithm identifier and NumPy version. Save the market
snapshot, model inputs and deterministic weather response revision with
their environment. The same seed and inputs replay in the same numerical
environment. Different NumPy or linear-algebra builds can produce variation
in factorization. The same seed deliberately reuses the random input when
comparing assumptions or market paths, so supply distinct seeds for
independent draws. Worker management and financed simulation replay are
tracked separately in #175.

Using the synthetic observations in :doc:`market-paths`::

    from lconrg import (
        AssetRiskFactor, AssetRiskKind, AssetRiskModel, UniformRisk,
        load_market_paths, sample_asset_risk,
    )

    market = load_market_paths("docs/examples/risk/market_paths.json")
    model = AssetRiskModel(
        "synthetic-zero-residual",
        (AssetRiskFactor(AssetRiskKind.RESOURCE_RESIDUAL, UniformRisk(0, 0)),),
        ((1.0,),),
        residual_scope="excluded-from-market-path",
    )
    result = sample_asset_risk(
        market, "windy", model, seed=1701, demand_series="gb-demand",
        weather_series=("wind",),
        weather_resource=lambda row: row.values["wind"] ** 2 / 8,
    )
    assert [row.resource_mwh for row in result.periods] == [24.5, 45.125]
    assert [row.demand_mwh for row in result.periods] == [104, 98]

The illustrative resource function simply squares 14 and 19 and divides by
eight. It supplies a control for preserving the deterministic weather
response. It carries no calibration for an actual asset.

.. autofunction:: lconrg.sample_asset_risk
.. autoclass:: lconrg.AssetRiskKind
.. autoclass:: lconrg.AssetRiskFactor
.. autoclass:: lconrg.AssetRiskModel
.. autoclass:: lconrg.UniformRisk
.. autoclass:: lconrg.BernoulliRisk
.. autoclass:: lconrg.ConditionalAssetRisk
.. autoclass:: lconrg.AssetRiskPeriod
