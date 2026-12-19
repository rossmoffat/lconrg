# Studio rollout review

Classic remains the entry point for the full plant and capital schedule editor.
Studio can inspect the complete imported assumptions and edit gas, carbon and
load profiles. Changing capacity, efficiency, CAPEX or the financial assumptions
in Studio requires preparing and importing an updated case.

| Workflow | Classic | Studio |
| --- | --- | --- |
| Build a case interactively | Enter plant, schedule and financial assumptions in the form | Start with an example or import a complete case |
| Upload annual inputs | Load an annual profile CSV and optionally a market forecast CSV in the form | Import Case JSON and attach market forecasts through intake |
| Compare scenarios | Add a second case with shared plant and finance assumptions and optional separate operating inputs and discount rate | Select among loaded cases, pin a benchmark and rank comparable cases by measure |
| Inspect cash flows | View the annual ledger and download CSV for the base or comparison case | Open the selected revision's evidence to view and download its ledger, and export a Brief or working draft |

Before changing the default entry point, exercise these workflows with the same
input case and reconcile the selected headline and ledger against the core
result. Include a dated case and a comparison where the selected SRMC delivery
windows differ. The latter should withhold the SRMC delta while preserving
eligible whole-life comparisons.

## Decision for the current candidate

Keep **Classic** as the default and Focus behind the existing preview toggle.
Switching off “Try Focus preview” returns to Classic. Save a working draft
before switching contexts and check the normal entry point again on reload.

| Analyst workflow | Disposition for a default switch |
| --- | --- |
| Exact, slider and annual profile changes | Focus supports gas, carbon and load edits. Review exact ranges and slider behaviour with analysts. |
| Annual profile CSV and market forecasts | Direct annual CSV intake remains a gap. Importing JSON plus a market CSV covers a different workflow. |
| Plant, hurdle and financial period changes | Blocked by missing interactive editors. |
| Capital timing and lifecycle schedules | Blocked by reliance on external case editing. |
| Negative values and second case | Exercise negative cases alongside a pinned comparator with a known monetary basis. |
| Ledger and audit downloads | Ledger export is available. Confirm whether the CLI-only CPI audit is acceptable to analysts. |
| Saved decisions | Test historical viewing and explicit import as a new working draft across engine versions. |
| Accessibility and responsiveness | Real iPhone Safari, manual screen-reader checks and the active metric p95 target remain rollout gates. |

A maintainer must accept any deferrals and approve the default switch separately.
No default change accompanies this package candidate.
