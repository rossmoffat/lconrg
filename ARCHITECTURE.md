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
