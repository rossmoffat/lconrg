# Acceptance evidence

Run these checks from the repository root. Use the full applicable matrix in
.github/workflows/tests.yml before merging, including Studio compatibility checks
when library changes affect it.

```sh
python -m unittest discover -s .github/scripts
uv run --locked pytest tests
uv run --locked --group lint ruff check . .github/scripts
uv run --locked --group lint ruff format --check . .github/scripts
uv run --locked --group quality mypy src noxfile.py docs/conf.py
```

Record commit, package and dependency versions, command, fixture source, timing,
expected and observed results, tolerances and exceptions. Verify clean installed
wheel behaviour without importing the checkout. Keep release regressions separate
from independent financial validation. Never regenerate expected values to clear CI.

For material changes, derive a hand or spreadsheet reference independently, cite
applicable dated rules and record the review. Test boundaries, sign and unit errors,
zero production, negative prices, irregular dates and missing inputs as applicable.
Reconcile sources and uses, volume, cash, debt, restricted balances and tax pools
per entity, period and currency. Record solver convergence and infeasible cases.
For stochastic changes, report seeds, replay, sampling error and failed probability
weight separately from economic defaults. Compare benchmarks on matched hardware.

Document discrepancies, resolution and exclusions. Require external specialist
review of applicable legal and tax interpretations and independent validation
before any lender suitability claim. Agent review alone is insufficient.

The [M0 international reference cases](international-reference-cases.rst) exercise
annual LCOE, dated FX and CPI, discounting, GBP/EUR/USD cash reconciliation and
GB annual replay. The examples document the independent arithmetic and tolerances.


The [M2 power contract reference](architecture/power-contracts.rst) reconciles
eligible and sold MWh, separate PPA, CfD and merchant cash, contract expiry,
index lag and delayed payments. It records the scope of the versioned GB and
Irish hourly rules and the acceptance tolerances.


The [M2 water-service concession reference](architecture/concessions.rst)
reconciles a capped outage deduction, an explicitly relieved take-or-pay
minimum, a capped delivery penalty, and payment across reporting months.


The [M2 external schedule reference](architecture/generation-schedules.rst)
reconciles synthetic fuel, losses, shared connection limits and delayed export
cash through the Python API and the CLI.

The [M2 commercial settlement walkthrough](architecture/commercial-settlement.rst)
ties synthetic metered and service quantities to invoices, adjustments and
payment-month cash. It bridges the GB example to named annual receipts and
reprices one paid capacity year. The example gives reproduction commands,
independent arithmetic, tolerances and the scope of the prior analyst checkpoint.

The [M3 construction reference](architecture/construction.rst) checks both
funding orders against independently calculated draws in pence. It reconciles
the six-month delay, contingency usage and cash shortfall at commissioning.

The [M3 debt reference](architecture/debt.rst) reconciles a synthetic sterling
facility and its construction cash to the penny. It checks the stub accrued at
two floating fixings, capitalisation, fees and the maturity balloon. The
runnable example gives the exact Python entry point and zero-pence tolerance.
Companion checks reconcile a two-payment annuity and a partial refinancing
with separate cash and principal movements for both facilities.

The [M3 UK tax reference](architecture/uk-tax.rst) checks allowance pools
and losses in pence across 1 April 2026 and reconciles liability to cash.
The July–June hybrid checks upward rounding even when nearest rounding
would give a different result. The reference records scope exclusions and
the human specialist gate.


The [gross CCGT revenue reference](analyst-guide.rst#analyst-gross-revenue)
uses synthetic analyst inputs in one shared-basis file or separate files.
The two-year independent receipt and NPV controls use a half-penny absolute
tolerance. The annual capacity quote excludes only the selected payment
and reconciles to zero NPV with the full returned rate. The dated NPV
control uses actual December CPI of 100, annualized forecast growth of
2%, and discount powers of 365/365.25 and 731/365.25. It yields
−£643,846.50 at the same operating cash amounts. Tests also compare Python
and CLI and replay with the original files moved.

The [net market profit reference](analyst-guide.rst#analyst-market-profit)
reconciles three signed input forms to gross merchant energy less fuel and
carbon emissions. The independent half-year control gives 100,000 net MWh,
100 installed MW-years and a separate 50,000 billed kW-years. The annual
control uses a 100 MW plant for a full operating year. Its £26/billed
kW-year replacement reconciles to zero NPV at half-penny
absolute tolerance. The dated case uses 183/366 operating days and signed
elapsed days divided by 365.25 for discounting. The tests confirm identical
LCOE, the retained CO₂ transport and storage deduction, annual and dated
CLI/Python parity, and replay after the CSVs are moved.

The [M3 Irish tax reference](architecture/irish-tax.rst) checks separate
actual and unlevered loss vintages, ordinary original-cost plant allowances,
dated CT and withholding payments, two-month VAT and the terminal Part 35D
restriction and allowance add-back in EUR cents. It records
the independent technical arithmetic, scope exclusions and pending specialist
acceptance for #164.
