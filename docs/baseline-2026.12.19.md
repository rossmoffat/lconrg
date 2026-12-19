# LCONRG 2026.12.19 regression baseline

The published `lconrg-uk==2026.12.19` wheel has SHA-256
`2ed630871c866072daae6e6f4d18d74a10d9d8a22c718e54ec5c8ac9f04e391b`.
All 13 files in its `lconrg/` package match the corresponding files at tag
`v2026.12.19`, commit `3b9079a58c316b97a24758416077be1e63102229`, byte for
byte. [PyPI release](https://pypi.org/project/lconrg-uk/2026.12.19/) ·
[Source tag](https://github.com/rossmoffat/lconrg/tree/v2026.12.19)

The wheel capture used Linux x86-64, CPython 3.12.14 and uv 0.13.9 with the
tag's locked runtime dependencies. The principal versions were Click 8.5.1,
NumPy 2.5.5, pandas 3.1.2 and Rich 15.0.0. The independent locked library
suites on the tag archive and the clean source checkout each passed 165
tests before these fixtures were added. The six new regression checks pass
against the source checkout.

## Covered interfaces

| Fixture | Recorded behavior |
| --- | --- |
| `desnz.json` | `load_case` and `calculate_lcoe` on all 30 checked-in DESNZ JSON cases, including inputs backed by market CSVs. Captures lifetime LCOE, generation, annualised fixed cost and signed cost components. |
| `portfolio.json` | `calculate_portfolio` and `lconrg portfolio --json` on the ten-technology portfolio. Captures member order, financial outputs, effective finance and CLI provenance. |
| `cli-json.json` | `lconrg run --compare … --json` comparing the DESNZ central gas CCGT and the dated stub. Captures each full JSON summary. |
| `dated-tariffs.json` | `calculate_lcoe` for the dated stub. Captures the flat nominal and inflation-linked tariffs, discount weights and reporting price date. |
| `audit.csv` | `lconrg run --inflation-audit-csv` for the dated stub. Captures columns, line order and CPI conversion inputs and factors. |
| `undated-audit.json` | The same audit request on an undated case. Captures exit status 1, the validation diagnostic and the absence of JSON and either requested CSV. |

The six checks confirm v2026.12.19 compatibility on these interfaces and
inputs. They compare numeric values within relative and absolute tolerances
of `1e-12`. The portfolio's market CSV paths are relative to the input
checkout in the fixtures, and audit CSV line endings are normalised to LF.
Coverage is limited to the listed outputs. The 2030 DESNZ inputs are
reconstructions with the conventions and limitations documented with the
samples. [2030 portfolio input notes](../samples/desnz/2025/2030-portfolio/README.md)

## Reproduce

From the repository root with the release tag available locally, run the
capture into a new directory and compare it with the checked-in fixtures.
The script downloads and verifies the wheel, installs it into a temporary
environment alongside the release's locked runtime dependencies, and runs
with isolated Python outside the checkout. It reads the sample cases from
the tag archive and checks that the imported package is inside the new
environment.

```bash
captured=$(mktemp -d)
bash scripts/baseline-2026.12.19.sh "$captured"
diff -ru tests/fixtures/baseline-2026.12.19 "$captured"
uv run --locked pytest -q tests/test_baseline_2026_12_19.py
```

For a single case from the source checkout, run the central CCGT example
below. The JSON's `Base.lcoe_gbp_per_mwh` is approximately £141.2039 per net
MWh in real 2024 prices.

```bash
uv run --locked lconrg run \
  samples/desnz/2025/2030-portfolio/gas-ccgt__2030-central.json --json
```
