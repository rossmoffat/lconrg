# LCONRG Studio preview

Studio is an opt-in workspace for comparing levelised costs, testing assumptions
and recording a decision. It uses LCONRG's existing calculation engine. The
Classic app remains the default.

## Run it

From the repository root:

```bash
uv run --locked --group app streamlit run streamlit_app.py
```

Choose **Try Focus preview**. To return to Classic, turn that option off.
The same browser can refresh the active view and recover committed edits,
the pricing baseline and undo history while the running server retains the
draft. Use **Save or reopen a working draft** for a durable local copy; the
automatic recovery is not a shared or permanent account workspace.

## Try the worked example

1. Open **Focus**. Select the CCGT in the Reference scenario. In **Case options**,
   set it as the comparison benchmark. The synthetic base case is **£86.79/MWh**.
2. Choose **Edit assumptions** below the LCOE headline. Select **Gas price**
   and **All years**, enter **+25** in **All-year shift (%)**, and apply. This increases the locked baseline gas
   curve by 25% for the two fuelled cases in Reference, not for wind or other
   scenarios. The CCGT moves to **£98.53/MWh**.
3. Select **Load factor**, enter **-20** in **All-year shift (%)**,
   and apply. This moves the CCGT from 60% to 48% of available hours without
   changing the other cases. Its LCOE moves to **£102.90/MWh** while the pinned
   peer stays at **£86.79/MWh**.
4. Read the **What moved?** summary. Open its details to see gas and load
   contributions reconcile to the change from the locked pricing baseline. Check the gas curve,
   cost breakdown and annual ledger for the supporting figures. Discounted costs fell from approximately
   £3.10bn to £2.94bn after both edits, but discounted generation fell further
   from 35.74 to 28.59 TWh. That is why LCOE rose.
5. In **Matrix**, choose the metric and scenario to see a single sorted
   comparison of baseline, working result and change. Inspect a technology
   or open the full scenario grid for more detail. An absent sample case
   does not change the working case or erase comparable rows.
6. In **Brief**, enter the decision rationale and freeze the current revision
   together. The printable brief is the handoff; replay JSON, CLI case and
   ledger are technical exports. Working edits do not alter a frozen
   revision. If the current case has changed, freeze it afresh or explicitly
   download the older frozen result.

## Load DESNZ or use your own data

Open **Data & sources → Load DESNZ sample data** to open 15 runnable cases across seven
technologies from the 2025 release. The costs are in real 2024 GBP. These are
reconstructions from the source assumptions, not copied published LCOE
outputs. **Model Inputs & Calculation Basis** shows the selected case's inputs
and where they came from. Use **Theme** in **Case options** to choose a palette
or set readable corporate accents.

For your own data, open **Import portfolio** and upload case JSON in the existing LCONRG case
format. Name a case `technology__scenario.json` to prefill its editable IDs, or
assign them yourself. If a JSON refers to a market CSV, upload the CSV and bind
it to the case explicitly; Studio does not read paths supplied in uploads. Mark
the cases that should respond to scenario gas edits. Choose **Stage import**,
review the diagnostics, and select the clean cases before choosing **Load
selected cases**. An imported case never silently overwrites a loaded pair.

Appending non-overlapping cases keeps the existing working inputs, pricing
baseline and undo history. The new cases start at their uploaded assumptions;
previous scenario edits are not replayed onto them. Replacing an edited
portfolio is separate and requires confirmation.

Use comparable units and monetary bases. When results lack a confirmed basis,
do not infer a numeric delta. LCOE is the cost per unit of generation; a lower
figure does not establish equal dispatchability, capacity value or investment
merit. The shipped examples are synthetic, not market forecasts.

## Preview boundaries

Use Classic to build a case in the browser, change plant or finance inputs,
retime capital spend, edit lifecycle schedules, or upload an annual-profile
CSV without first preparing a case JSON. Its independently editable second case
is still available. Focus can compare several already-defined cases and adjust
gas, carbon and load, but neither mode copies its working assumptions into the
other. See the [parity and rollout checks](studio-preview-qa.md#classic-parity-and-rollout-decision).
Download material before closing Studio. Check the exposed revision and input convention before
using a result outside the workspace. Do not upload files to a deployment you
do not trust to process them.

Focus keeps the single Streamlit Components v2 widget for its live readout and
charts. The annual editor and wide interactive grids are native Streamlit
canvases, so their cells follow the host Streamlit light/dark preference even
when the surrounding Studio palette is light. Static Studio tables, controls
and charts use the selected Studio palette.

## Focus cost metrics, edits and drafts

The Focus readout reports three distinct costs:

* Whole-life LCOE is discounted lifetime cost divided by discounted net MWh.
* Dispatch SRMC uses modeled fuel, carbon, carbon transport and storage, and
  variable O&M per net MWh in the delivery year. The default covers the first
  six operating years (or fewer for a shorter plant) and weights by discounted
  net generation. A period with no modeled generation has no SRMC readout.
  The estimate holds efficiency constant and excludes start-up and no-load costs.
* Annualised fixed cost divides discounted CAPEX and fixed O&M by discounted
  installed kW-years. This is the engine's fixed-cost metric, not a firm capacity
  charge.

An all-year shift applies a signed percentage to each year of the locked
pricing baseline. Enter 35 for a 35% increase, or -10 for a 10% decrease. This
replaces earlier year-specific changes for that assumption. Use the annual
table to edit or paste several values, or the year range to apply a flat value
or percentage shift. Each Apply is one undoable action. Price edits apply to
eligible fuelled cases in the selected scenario; exact shared prices require
matching input conventions. Load-factor edits affect only the selected
technology/scenario. Undo also works after rebasing or resetting. The comparison
benchmark is independent of the locked pricing baseline.

**What moved?** shows the bridge from that baseline to the working case. Changes
are applied in gas, carbon and load order. Interactions go to the later driver
and displayed contributions reconcile to the displayed change.

The URL remembers the preview and view. With browser cookies available, a
short-lived, browser-bound in-memory draft can restore committed assumptions,
the pricing baseline, Undo and selection after refresh. Updating the app,
restarting the server, changing browsers or losing the draft can still clear
this recovery. Always use **Save or reopen a working draft** to keep a durable
local JSON copy. The portable file includes inputs, dataset provenance, view
context and theme, but not undo history or frozen Briefs. Keep frozen records via their own download.
Drafts contain assumptions; share them only with people authorised to see them.
