# Concessions, financing and country coverage

Technical evidence for [M8.02 (#188)](https://github.com/rossmoffat/lconrg/issues/188).
The independent reference uses synthetic inputs, published tax sources for
the two pinned profiles, and terms supplied by the analyst for the other
schedules. The scenarios are component checks. Each schedule uses its own
inputs and cash accounts.

On 27 December 2026 at 22:53 UK time, the roadmap owner chose independent
technical validation only for #188 and the forward M8 scope. Qualified
specialist assurance remains unverified for every row and is deferred to
[#308](https://github.com/rossmoffat/lconrg/issues/308), outside the M8 gate.
The evidence supports the tested components and versions. Claims about
contract or statutory interpretation, production tax use, lender suitability
and statutory reporting require separate substantiation.

## Validation register

The synthetic terms and scenarios are revision 1 of the
[reference inputs](examples/validation/finance_coverage.py). Dates refer to
the modelled event or profile applicability. Tax sources were checked on
27 December 2026. The architecture pages index the sources for the broader
profiles, including interpretations outside these examples.

| Coverage and public entry point | Source version and applicable dates | Checked scope | Outstanding specialist confirmation and exclusions |
| --- | --- | --- | --- |
| Availability, `settle_concession` and `lconrg settle-concession` | Synthetic strict JSON schema v1 and [concession terms](architecture/concessions.rst), 20 Jan–29 Feb 2028 service, 5 Apr 2028 payment | Availability entitlement, capped outage deduction, leap-day accrual and delayed payment | Concession commercial/legal reviewer to reconcile the measurement protocol, outage definitions and contractual penalty interactions against a dated agreement. Indexation, proration and other deductions require resolved inputs. |
| Volume, same Python and CLI entry points | Same revision and dates, separately evidenced tariff, relief, delivery target and cap inputs | Physical delivery, tariff, relief, billed top-up and separate delivery penalty | Concession commercial/legal reviewer to confirm relief and minimum definitions, whether charges stack and how any carry-forward or make-up rights operate. Invoicing, tax, FX, rounding conventions and reconciliation to actual receipts are excluded. |
| UK tax, `calculate_tax` | `uk-ct-2025-26-v1`; [UK methodology and sources](architecture/uk-tax.rst). Full 12-month periods wholly within 1 Apr 2025–31 Mar 2027. [Finance Act 2026 c.11 s.28 as enacted](https://www.legislation.gov.uk/ukpga/2026/11/section/28/made) changes the CT main-pool writing-down rate on 1 Apr 2026. The optional withholding window starts 6 Apr 2025. | Calendar 2026 WDA, trading profit on both bases, day allocation and actual CT cash. Separate review checks the band and interest-capacity boundaries. | Independent UK tax specialist to reconcile pool eligibility, hybrid rounding, disposals, loss streaming and restrictions, CIR capacity/reactivation, payment regime and instalments, VAT clawback/restoration and withholding within any scope they sign. Group, other jurisdictions, periods outside the profile and comprehensive filings are excluded. |
| Irish tax, `calculate_tax` | `ie-ct-2025-26-v1`, full calendar 2025 and/or 2026. [Irish methodology and sources](architecture/irish-tax.rst), TCA 1997 ss.284 and 396 as amended, Finance Act 2021 s.31, Revenue TDM 35D-01-01 (January 2024 update) and TDM 41A-07-02 (October 2025 review). Revenue's [ordinary plant allowance guidance](https://www.revenue.ie/en/companies-and-charities/corporation-tax-for-companies/corporation-tax/basis-of-charge/capital-allowances-and-deductions.aspx) was published 16 October 2026. | Same-trade losses for both bases, original-cost plant allowance, actual 90/10 ROS cash and distinct actual/unlevered tax accrual. Separate review checks the Part 35D de minimis boundary and an ordinary 30% restriction. | Independent Irish tax specialist to reconcile both years and bases, plant qualification and loss interaction, Part 35D and restricted-balance treatment, and the dated CT, s.239/s.246 and VAT cash for any covered ancillary modules. This vignette excludes VAT and withholding. Group relief, accelerated allowances, future restricted-interest use, and comprehensive filing are outside the documented profile. |
| Sculpted debt, `size_debt` | [Annual debt sizing](architecture/debt-sizing.rst), synthetic opening and two end-of-year service dates | Annual fixed-rate service and gearing capacity, changing CFADS and zero residual principal | Project finance specialist to review CFADS eligibility, DSCR and gearing definitions, timing, sculpting constraints and feasibility under lender terms. Dated or multicurrency sizing, lender approvals and bankability are excluded. |
| Covenant failure, `calculate_debt_workout` | [Economic debt workout](architecture/debt-workout.rst), synthetic monthly closes Jan–Apr 2027, two unpaid closes trigger default | Exact DSCR boundary, distribution lock, arrears, acceleration and recovery in one currency | Credit/workout specialist and legal specialist as applicable to verify default, cure, waiver, acceleration and recovery priorities under dated documents. Enforcement outcomes and an integrated foreign-debt post-default path are excluded. |
| USD hedges, `schedule_debt` and `settle_cross_border` | [Cross-border schedule](architecture/cross-border.rst), synthetic USD/EUR quotes with 1 Jan 2026 open and 1 Jan 2027 maturity and settlement | Contractual USD debt, negative swap cash, forward and spot purchase, collateral, gross distribution cap, supplied withholding and noncash FX loss | Treasury/derivatives specialist to reconcile signed confirmations, FX directions, dates, collateral and liquidity, and validate statutory tax separately if claimed. Market valuation, hedge accounting, margin model, counterparty exposure and integrated post-default settlement are excluded. |
| International consolidation, `consolidate_portfolio` | [Group cash consolidation](architecture/consolidation.rst), synthetic 75% Irish interest with sole control, 1–6 Feb 2027 settlement and reporting | GBP/EUR legal balances, dated cash translation, paired eliminations, external withholding, restricted cash and noncontrolling attribution | Consolidation/accounting specialist to confirm perimeter, translations, eliminations and ownership under applicable reporting policy. Local tax and legal repatriation permissions require evidence for the supplied payments. Statutory financial statements and noncash accounting are excluded. |

The [M3 technical decision](https://github.com/rossmoffat/lconrg/issues/167#issuecomment-7961765376)
explicitly carries both independent human tax reviews into #188 and excludes
integrated cross-border post-default reconciliation. The
[M7 technical decision](https://github.com/rossmoffat/lconrg/issues/186#issuecomment-8125274189)
covers documented ownership, funding, ring-fenced cash and synthetic financed
stress with supplied inputs. It leaves statutory accounting, specialist assurance
and lender suitability outside its scope.

The deferred follow-up records what an assurance claim in each area would
require from a qualified independent specialist. Record the decision, reviewed
commit and rule or contract versions, effective dates, independent reconciliation
and tolerances, exclusions, and disposition of material differences. Obtain
separate attestations for the UK and Irish profiles. Public evidence can
reference an attestation by role and date while protecting private identities
and restricted documents.

## Independent arithmetic

The reference compares exact dates, signs, quantities and metadata. Cash is
checked exactly in the benchmark's major units for concessions and in integer
minor units for tax, workout and hedge settlement. The consolidation compares
exact fractions of a reporting minor unit. Sculpting permits absolute errors of
`1e-8` in GBP major units and `1e-12` for DSCR.

**Availability and volume.** The stub accrues on 29 February. Capacity of 25
at €2 gives €50. An outage of 20 at €3 costs €60 before the separate €42 cap.
Physical delivery of 18 earns €72. Relief of 10 reduces the minimum from 35
to 25, so only seven units are billed as take-or-pay at €4. The 40-unit target
still leaves 22 units short, or €44 before the €38 cap. Net accrual and cash
are €70 each, in February and April respectively. The installed CLI emits the
same audited lines and monthly bridge as the Python API.

**UK tax.** Applying `(90 × 18% + 275 × 14%) / 365` and rounding upward gives
14.99%. The £100,000 opening pool gives £14,990 allowance and £85,010 carried
forward. Trading profit of £314,990 falls to £300,000 before finance and
£280,000 after £20,000 of eligible interest. At 25% the unlevered liability
is £75,000 and the actual liability is £70,000. Only actual tax posts to cash
on 30 September 2027, before the 1 October ordinary due date.

**Irish tax.** Original cost of €80,000 yields €10,000 each year. Include
€2,000 operating profit and €4,000 interest in 2025 to get €8,000 unlevered loss
and €12,000 actual loss. In 2026, €100,000 operating profit less allowance,
€16,000 interest on the actual basis and the respective loss vintage gives
€82,000 unlevered and €62,000 actual taxable profit. Revenue's
[trading rate](https://www.revenue.ie/en/companies-and-charities/corporation-tax-for-companies/corporation-tax/basis-of-charge.aspx)
and [small-company current-year preliminary option](https://www.revenue.ie/en/companies-and-charities/corporation-tax-for-companies/corporation-tax-payment-and-filing/preliminary-ct.aspx)
give €10,250 unlevered and €7,750 actual CT. Actual settlements of €6,975
and €775 fall on 20 November 2026 and 20 September 2027, before their
respective 23rd-day ROS deadlines.

**Sculpted debt.** Annual CFADS £72 and £108 at 1.20× permit £60 and £90
of service. At 10% their opening PV is £128.92561983. A 50% gearing limit
on £220 caps debt at £110. Scaling the two ceilings by £110 divided by the
unconstrained PV preserves full amortisation. First interest is £11, and
second interest is 10% of the remaining principal. The reference checks
service, coverage, both principal payments and zero balance at maturity.

**Covenant failure.** A 24p first close against 20p service gives exactly
1.20×. It pays 20p service and distributes 4p. At the next two closes, 8p
and 0p operating cash leave 12p and 32p unpaid principal respectively. The
second miss accelerates another 40p, making all 72p outstanding due.
A 30p recovery reduces the unpaid claim to 42p. No recovery cash is
distributed and no new scheduled claim is counted after acceleration.

**USD hedge.** In USD cents, 10,000 principal and 1,000 interest plus a
100-cent swap payment require 11,100. The forward covers 4,000 cents at
1.04 and the remaining 7,100 cost 8,520 EUR cents at 1.20. Combined cost
is 12,680 EUR cents against 13,200 unhedged. Remeasuring the opening USD
principal from 0.95 to 1.20 gives 2,500 EUR cents of noncash expense. From
20,000 EUR cents operating cash, deduct 12,680 service, 500 collateral
and 3,000 gross dividend to close at 3,820. Withholding of 300 leaves
2,700 for the shareholder.

**International consolidation.** In GBP, opening cash is £26. External
settled flows are £8.50 receipt less £0.27 withholding and £0.90 outside
dividend, or £7.33 net. Paired draw, internal net dividend and reserve
deposit cancel. Closing cash is £10 sterling plus €28.70 at 0.95, or
£37.265. The cash FX bridge is £3.935. Group unrestricted cash is £31.565
and £17.315 is already at the parent. Closing Irish cash is €21 including
€6 restricted. The 25% noncontrolling share at closing FX is £4.9875.
The €15 loan eliminates at £14.25.

## Reproduction and observed results

Build the wheel in the repository, install it with the locked runtime
set in a fresh environment, then run the public entry points outside
the checkout:

```sh
repo="$PWD"
work="$(mktemp -d)"
uv build --wheel --out-dir "$work/wheels"
uv export --locked --no-dev --no-emit-project --no-hashes --output-file "$work/runtime.txt"
uv venv --python 3.12 "$work/installed"
uv pip install --python "$work/installed/bin/python" -r "$work/runtime.txt"
uv pip install --python "$work/installed/bin/python" --no-deps "$work"/wheels/*.whl
cd "$work"
"$work/installed/bin/python" -I "$repo/docs/examples/validation/finance_coverage.py"
```

The seven controls passed on the isolated `lconrg-uk 2026.12.22.1` development
wheel built from the pre-change application revision
[`ad7bcf26`](https://github.com/rossmoffat/lconrg/tree/ad7bcf26f1d123c51d28817931c1656d76541b69).
The locked run used CPython 3.12.14, uv 0.13.9, NumPy 2.5.5 and pandas 3.1.2.
The same reference passed on NumPy 2.0.0 and pandas 2.2.2 with CPython 3.12.14.
The locked suite passed 1,303 tests with 17 skipped and 12 coordinator tests
passed. [Exact pre-change master CI](https://github.com/rossmoffat/lconrg/actions/runs/52164341610)
passed all 14 jobs, including its supported Python and pandas 2 lanes.

A separate GPT-6.3 Astra high technical reviewer built its own controls before
comparing outputs from the same installed application revision. The seven
coverage areas reconciled, including concession CLI parity, both tax bases,
interest-limit boundaries, debt interest capacity, divergence of covenant
breach and payment default, hedged cash, and noncontrolling interest. Its
additional 1,535 deterministic cases passed: 91 UK band/date cases, 64 Irish
allowance and rounding cases, 324 concession cap and volume cases, 180 annual
sizing cases with a separate feasibility bound, 147 covenant cases, 675 USD
settlement cases and 54 consolidation cases. The reviewer used exact
comparisons except for a `1e-10` absolute sizing tolerance. The independent calculations exposed two arithmetic errors in the
reviewer's initial scratch expectations, which were resolved by reconciling
the principal and restricted-cash bridges. No product discrepancy remained
in the executed controls. This technical review is separate from the
specialist confirmations recorded as outstanding in the register.

The hash-checked published [v2026.12.19 baseline](baseline-2026.12.19.md) wheel
reproduced all six pinned files byte for byte. The candidate wheel, clean
pre-change master wheel and published v2026.12.22.1 wheel produced the same six
captures and standalone central GB CCGT CLI JSON byte for byte under identical
locked runtime dependencies and tag inputs. Compared with v2026.12.19, three
files also matched byte for byte. The other three matched exactly after
projecting away the documented additive `market_price_bases` JSON field and
audit CSV column. The candidate and pre-change wheel archives were byte-identical.
