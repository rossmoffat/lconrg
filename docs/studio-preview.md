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
Save or download work you want to keep before changing modes or closing the tab.
Studio's working state is not a shared or durable account workspace.

## Try the worked example

1. Open **Focus**. Select the CCGT in the Reference scenario and pin it as the
   comparator. The synthetic base case is **£86.79/MWh**.
2. Under **Edit assumptions**, select **Gas price**, enter **+25** in
   **All-year shift (%)**, and apply. This increases the locked baseline gas
   curve by 25% for the two fuelled cases in Reference, not for wind or other
   scenarios. The CCGT moves to **£98.53/MWh**.
3. Select **Load factor**, enter **-20** in **All-year shift (%)**,
   and apply. This moves the CCGT from 60% to 48% of available hours without
   changing the other cases. Its LCOE moves to **£102.90/MWh** while the pinned
   peer stays at **£86.79/MWh**.
4. Open the evidence below the comparison to check the gas curve, cost
   breakdown and annual ledger. Discounted costs fell from approximately
   £3.10bn to £2.94bn after both edits, but discounted generation fell further
   from 35.74 to 28.59 TWh. That is why LCOE rose.
5. In **Matrix**, review the wider technology and scenario comparisons without
   recreating the cases. Use the single-scenario view on smaller screens.
6. In **Brief**, choose **Freeze this revision**. Download a printable HTML
   brief to share, a replay snapshot to reproduce the result, the effective
   CLI case, or the frozen ledger. Subsequent working edits do not change
   the frozen revision.

## Use your own data

Open **Import portfolio** and upload case JSON in the existing LCONRG case
format. Name a case `technology__scenario.json` to prefill its editable IDs, or
assign them yourself. If a JSON refers to a market CSV, upload the CSV and bind
it to the case explicitly; Studio does not read paths supplied in uploads. Mark
the cases that should respond to scenario gas edits. Choose **Stage import**,
review the diagnostics, and select the clean cases before choosing **Load
selected cases**. An imported case never silently overwrites a loaded pair.

Appending adds to the loaded baseline, not to its working edits. Freeze or
download results to keep before loading a changed portfolio.

Use comparable units and monetary bases. When results lack a confirmed basis,
do not infer a numeric delta. LCOE is the cost per unit of generation; a lower
figure does not establish equal dispatchability, capacity value or investment
merit. The shipped examples are synthetic, not market forecasts.

## Preview boundaries

Keep Classic for any workflow still missing in Studio. Download material
before closing Studio. Check the exposed revision and input convention before
using a result outside the workspace. Do not upload files to a deployment you
do not trust to process them.
