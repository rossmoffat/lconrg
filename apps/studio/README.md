# LCONRG Studio app

The app uses the published LCONRG calculation library but has its own
dependencies and deployment. Installing `lconrg-uk` installs the Python API
and CLI, not this Streamlit app.

Run from the repository root:

```sh
uv run --locked --group app streamlit run streamlit_app.py
```

Classic opens by default. Choose **Try Focus preview** to opt into Studio,
or turn it off to return to Classic. Changing modes does not transfer working
assumptions.

- [Studio guide](docs/studio-preview.md): Focus, Matrix, Brief and data imports.
- [Assurance and rollout](docs/studio-preview-qa.md): checks, performance and rollback.
- [DESNZ validation](docs/studio-desnz-validation.md): reconciliation and its limits.
- [Architecture](../../ARCHITECTURE.md): boundaries and release policy.

## Classic: building and comparing cases

Start from the example plant, adjust the base and comparison cases, and
review their LCOE and cost components. You can upload year-by-year
operating profiles from a CSV template, and download either case's annual
cashflows.

For a market forecast, set the plant's operating window and upload the same
file under **Market forecast CSV** in the base case. Review the selected
years, units and monetary basis. To compare different operating assumptions,
turn off **Use base operating assumptions** and select **Use base market
forecast**. Clear that selection to upload a separate comparison forecast.
The existing **Annual profile CSV** accepts load factor and hours. Give
each market price a single source when using both upload controls.

For dated maintenance, decommissioning and residual values, use Classic's
**Whole-life costs** editor.
