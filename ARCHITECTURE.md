# LCONRG architecture

One Git repository, one uv lockfile, two packages:

| Part | Location | Distribution and lifecycle |
| --- | --- | --- |
| Calculation and case I/O | `src/lconrg/` | Published as `lconrg-uk`; imported as `lconrg`. Owns the annual cashflow ledger and calculation conventions. |
| Command line | `src/lconrg/cli.py` | Same wheel as the library. A plain `pip install lconrg-uk` still installs the `lconrg` command. |
| Browser app | [`apps/studio/`](apps/studio/) | Separate workspace member and deployment for Classic and opt-in Studio. Uses the library's public API; not published with the library. |

The root `streamlit_app.py` is the compatibility entry point. Run the
[documented app command](apps/studio/README.md) from the repository root.
Library and CLI documentation is built from [`docs/`](docs/); Studio
guides and benchmark evidence live with the app under
[`apps/studio/docs/`](apps/studio/docs/). The [DESNZ samples](samples/desnz/)
are shared inputs, so a change can affect both the app and library users.

Library releases keep the existing version/tag check and PyPI Trusted
Publishing workflow. App changes do not require a PyPI release. The
[Studio rollout decision](https://github.com/rossmoffat/lconrg/issues/79)
is separate from the workspace layout: Classic remains the default.

## Calculation and presentation boundaries

`calculate_lcoe` orchestrates a single evaluation. Market CSV loading applies
metadata only to supplied columns. The private pricing module selects the
hurdle and resolves price periods. The ledger module validates active inputs,
builds annual quantities and applies monetary conversion and discounting.
Calendar dates and CPI levels belong to `dated`. The tariff solver uses
discounted generation and index weights from that same ledger.

Callers pair a result with its effective case when calling `describe_finance`
or `compare_results`. These functions never run the engine. A confirmed
reporting basis permits comparisons across different source dates.
`annualised_fixed_cost_breakdown` shares its discounted kW-year denominator
with the headline. Studio presenters construct display data separately from
widget callbacks, revisions and session state.

A frozen Brief can be replayed strictly on the same engine or opened as a
read-only historical record. Only an explicit draft import starts a new
calculation from archived inputs. See [migration](docs/legacy-migration.md)
and [Studio rollout](apps/studio/docs/rollout-review.md).
