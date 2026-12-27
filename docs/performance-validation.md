# Performance, replay and packaging evidence

This report covers the synthetic public API workloads for [#189](https://github.com/rossmoffat/lconrg/issues/189). The measured library came from a clean installed `lconrg-uk 2026.12.22.1` wheel built from master `091a0716d51b9dfe1685f03252b2a35fb50ff04d`. The benchmark and regression tests add no runtime code or dependencies.

## Measured workloads

| Workload | Initial target | Median wall time | Wall-time range | Highest peak RSS |
| --- | ---: | ---: | ---: | ---: |
| Annual DCF | 100 ms | 11.52 ms | 8.86–13.52 ms | 131.4 MiB |
| Monthly finance, 360 closes | 500 ms | 4.66 ms | 3.42–5.66 ms | 121.5 MiB |
| 10,000 annual risk draws | 60 s | 14.14 s | 12.51–15.28 s | 331.4 MiB |
| 10,000 monthly risk draws | 10 min | 40.50 s | 37.78–41.64 s | 830.9 MiB |
| Hourly battery dispatch, 8,760 intervals | 10 s | 4.56 s | 4.37–5.16 s | 491.2 MiB |

On 27 December 2026, one fresh process per observation, three observations per workload, executed sequentially. The timer covers the public API call, including result allocation and the battery solver's lazy import. It excludes fixture setup, package imports performed before the call, output checks, replay and JSON writing. Peak RSS is the process high-water mark through the end of the timed call and includes input and import memory. These are observed local results, sensitive to hardware and process scheduling.

The Cloud runner used an Intel Xeon Platinum 8573C (x86-64), five visible logical CPUs with a four-CPU cgroup quota, 16 GiB memory limit and no swap. Debian 13, Linux 6.18.64, glibc 2.41, CPython 3.12.14, uv 0.13.9, Click 8.5.1, NumPy 2.5.5, pandas 3.1.2, Rich 15.0.0, SciPy 1.18.1 (bundled HiGHS 1.12.0) and PyArrow 25.0.1. BLAS and OpenMP thread environment settings were set to one. The simulation used one worker. Other validation ran on the same host during some observations.

## Independent controls and limits

- `calculate_dcf` uses £10m outlay and £1m net cash annually for 30 years at 7%. The annuity formula gives £2,409,041.18350586 NPV with a £0.005 absolute tolerance.
- `calculate_finance` settles 125p receipts, 25p costs, 80p senior debt service and 5p distributions in each of 360 months. Cash increases by exactly 15p each month to 5,400p with zero senior arrears. This measures the dated cash waterfall for supplied inputs.
- `simulate` uses one unit-weight market path, seed 189, 10,000 Latin-hypercube draws and a 25% chance of a 50% outage at each observation. Each annual draw samples 30 observations and each monthly draw samples 360. Both replay 30 **annual** contractual financing closes. `FrozenFinancing` requires annual anniversaries through maturity. The monthly case measures monthly risk and cash aggregation, so performance of 360 contractual debt closes remains unmeasured.
- Every observation column has exactly 2,500 outages. Before default, cumulative cash is cumulative CFADS less scheduled principal. CFADS at a close is 100p per observation less 50p per outage. The first negative balance gives the independently checked first-default date. The measured economic-default weights were 2,743/5,000 annual and 893/5,000 monthly, with zero failed weight in both. First and last draws replay exactly in the same environment. The Latin-hypercube draws share strata, so an IID binomial confidence interval would be inappropriate.
- `perfect_foresight_dispatch` optimises all 8,760 UTC hours of 2030 in one solve. The lossless battery starts empty with 1 MWh capacity and 1 MW import and export limits. Each day has £10/MWh, £40/MWh and 22 hours at £25/MWh. At the £25 reference level the middle hours contribute zero to the spread. Moving 1 MWh from low to high achieves the £30/day upper bound and £10,950 total margin within £0.00001. The script checks interval power and state conservation and empty terminal storage within 1e-8 MWh. The public default uses SciPy's HiGHS mixed-integer solver with presolve disabled by the battery formulation, zero configured relative MIP gap and no time or node limit. The timings apply to this price path and solve configuration. Rolling dispatch, degradation, reserve products and paths with a different solver search are outside the performance sample.

Every observed repeat met its initial runtime target. The initial targets remain the reference budgets for these fixtures.

Independent GPT-6.2 Sol medium review derived the DCF, waterfall, outage and dispatch controls separately. Review added absolute tolerances, severity checks and per-draw CFADS and default reconciliation. These workloads are synthetic technical evidence under the M8 scope.

## Reproduce

Run from the repository root on Linux or macOS. Use a fresh scratch directory and an installed wheel.

```sh
repo=$PWD
work=$(mktemp -d)
uv build --no-sources --out-dir "$work/dist"
uv export --locked --no-default-groups --no-emit-workspace \
  --extra dispatch --extra parquet --format requirements-txt \
  --output-file "$work/runtime.txt" --quiet
uv venv --python 3.12.14 "$work/venv"
uv pip sync --python "$work/venv/bin/python" --require-hashes "$work/runtime.txt"
uv pip install --python "$work/venv/bin/python" --no-deps "$work"/dist/*.whl
uv pip check --python "$work/venv/bin/python"
cd "$work"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for workload in annual-dcf monthly-finance annual-draws monthly-draws hourly-battery; do
  for repeat in 1 2 3; do
    "$work/venv/bin/python" -I "$repo/docs/examples/validation/performance.py" "$workload"
  done
done
```

Each JSON record reports elapsed seconds, peak RSS in MiB, package versions, the initial runtime target and checked outcomes. Run the workloads serially on the same hardware and compare ranges as well as medians.

## Build and dependency audit

The wheel declares Python 3.11 through 3.13. On the timed runtime the locked core resolved Click 8.5.1, NumPy 2.5.5, pandas 3.1.2 and Rich 15.0.0. Its transitive packages were markdown-it-py 4.3.0, mdurl 0.1.2, Pygments 2.21.0, python-dateutil 3.0.0, six 1.17.0 and tzdata 2026.6.

| Install | Additional runtime dependency | Installed-wheel check |
| --- | --- | --- |
| Core | None | CLI and CSV paths run headlessly. Parquet and the default HiGHS solver give their extra-specific diagnostics. |
| `[parquet]` | PyArrow 25.0.1 | Typed Parquet and CSV inputs give equal weighted and stress paths. |
| `[dispatch]` | SciPy 1.18.1 | Installed battery example gives £4 grid cash, £8 terminal value and £12 total. |
| Both extras | PyArrow and SciPy | Full benchmark and library suite. |

The extras were installed separately and together in fresh environments. `uv pip check` passed all four installs. The core omits SciPy, PyArrow and Streamlit. Each single extra omits the other. The workspace's Studio group is outside the wheel audit.

A PyPI advisory scan with pip-audit 2.10.1 found no known vulnerabilities in the 12 pinned runtime dependencies installed with both extras on CPython 3.12.14. The scan covered those exact dependency versions and excluded the local wheel, development and Studio groups, and the rest of the supported version ranges.

The source distribution produced byte-identical wheels under all three tested CPython minors using `uv build --wheel --no-sources --python VERSION DIST.tar.gz`. The matrix ran `python -I -m pytest -q tests` against each installed wheel with both extras. The locked dependencies select earlier NumPy and SciPy versions on Python 3.11. The pandas 2 environment adds its resolved pytz dependency.

| CPython | NumPy | SciPy | pandas 3.1.2 | pandas 2.3.3 |
| --- | --- | --- | ---: | ---: |
| 3.11.18 | 2.4.6 | 1.17.1 | 1,343 passed | 1,343 passed |
| 3.12.14 | 2.5.5 | 1.18.1 | 1,343 passed | 1,343 passed |
| 3.13.18 | 2.5.5 | 1.18.1 | 1,343 passed | 1,343 passed |

The suite includes the 12,000-draw independent moment and lag controls, deterministic replay and failure-weight checks, DCF numeric-range rejection and the £1 cancellation control between signed flows of magnitude £1e22. The [benchmark fixture regressions](../tests/test_performance_example.py) also exercise outage probabilities 0, 0.25 and 1 at both frequencies, an invalid probability above 1, independent CFADS and first-default controls and exact same-runtime replay. The bounded regression tests run independently of the full-size timing harness.

## Release and M7 compatibility

The hash-checked published v2026.12.19 wheel reproduced [all six pinned captures](baseline-2026.12.19.md). The candidate, published v2026.12.22.1 and [accepted M7 revision](https://github.com/rossmoffat/lconrg/tree/d78368422a0b38dde5ec7f778d1182d7e1277189) matched the six legacy captures and standalone central GB CCGT CLI JSON byte for byte using the same inputs and locked runtime. Three installed M7 group examples also matched the candidate outputs. Comparing the candidate directly to the v2026.12.19 captures gave three identical captures and three differences limited to the existing additive `market_price_bases` provenance in portfolio JSON, CLI JSON and the CPI audit CSV. All original values, rows and columns agreed. The v2026.12.19 comparison covers its published interfaces. M7 and the later release provide the comparison for the newer surfaces they expose.
