"""Render a frozen Studio briefing as standalone, accessible print HTML."""

from html import escape
from math import isclose
from typing import Any

import pandas as pd

from lconrg import FinancialAssumptions, PlantSpec

from .focus_attribution import display_delta
from .focus_metrics import _dispatch_cost
from .snapshot import FOCUS_SCHEMA_VERSION, Snapshot, _compatible
from .studio_finance import discount_label, inflation_label, valuation_label

_STYLE = """
*{box-sizing:border-box}
body{margin:0;background:#edece5;color:#152c24;font:16px/1.42 system-ui,sans-serif}
main{max-width:810px;margin:32px auto;padding:40px 48px;background:#fffdf7;
  overflow-wrap:anywhere}
header{border-top:8px solid #124a3a;padding:14px 0 0}
small,.eyebrow,footer{font-size:.78rem;letter-spacing:.035em;color:#39564a}
.eyebrow{font-weight:700;text-transform:uppercase}
h1,h2,p{margin:0}h1{font:normal 2.35rem/1.04 Georgia,serif;margin:.3rem 0 .65rem}
h2{font-size:1.04rem;margin:0 0 .35rem}
p+p{margin-top:.36rem}
section,figure{margin:1.05rem 0 0}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:.65rem}
.card{padding:.72rem .9rem;border:1px solid #a9b9ac;border-radius:9px}
.headline{font-weight:750;font-size:2.15rem;line-height:1.12}
.context{white-space:pre-wrap;overflow-wrap:anywhere}
dl{display:grid;grid-template-columns:1fr 1fr;gap:.42rem .8rem;margin:.25rem 0}
dt{color:#39564a;font-size:.77rem}dd{margin:0;font-size:.9rem;font-weight:620}
table{border-collapse:collapse;width:100%;font-size:.87rem}
caption{text-align:left;font-weight:700}
th,td{text-align:left;padding:.23rem .2rem;border-bottom:1px solid #a9b9ac}
th+td,th+th,td+td{text-align:right}table td:last-child{text-align:right}
svg{display:block;width:100%;height:auto;margin-top:.25rem}
figcaption{font-size:.8rem}
footer{margin-top:1.1rem;padding-top:.55rem;border-top:1px solid #a9b9ac;
  overflow-wrap:anywhere}
.note{font-size:.8rem} code{font-size:.78rem}
@media(max-width:590px){
  main{margin:0;padding:22px 18px}.grid{grid-template-columns:1fr}
  h1{font-size:1.82rem}.headline{font-size:1.72rem}
}
@page{size:A4 portrait;margin:12mm}
@media print{
  body,main{background:#fff;color:#000;margin:0}
  main{max-width:none;padding:0;font-size:9.5pt;line-height:1.26}
  h1{font-size:24pt}.headline{font-size:20pt}h2,table{font-size:9pt}
  header{border-color:#000}small,.eyebrow,footer,dt{color:#000}
  section,figure,footer{break-inside:avoid;margin-top:8pt}
  .grid{grid-template-columns:1fr 1fr}
  .card{border-color:#888}.chart svg{max-height:94pt}
}
"""


def _s(value: object) -> str:
    return escape(str(value), quote=True)


def _money(value: float) -> str:
    return f"£{value:,.2f}"


def _percent(value: float) -> str:
    return f"{value:.1%}"


def _year_values(value: dict[str, int | float]) -> list[tuple[int, float]]:
    return sorted((int(year), float(amount)) for year, amount in value.items())


def _assumption(value: int | float | dict[str, int | float], fmt: str) -> str:
    values = (
        [float(value)]
        if not isinstance(value, dict)
        else [v for _, v in _year_values(value)]
    )
    if not values:
        return "Not specified"
    low, high = min(values), max(values)
    return (
        format(low, fmt)
        if isclose(low, high)
        else f"{format(low, fmt)}–{format(high, fmt)}"
    )


def _basis(line: dict[str, Any]) -> str:
    fin = line["inputs"]["financial"]
    if (dated := fin.get("dated")) is not None:
        nominal = (
            dated.get("inflation_actuals") is not None
            or dated.get("inflation_forecast") is not None
        )
        basis = "Flat nominal" if nominal else f"Real {dated['reporting_price_date']}"
        return f"{basis} GBP/net MWh · valuation date {dated['valuation_date']}"
    if fin["inflation_rate"] is None:
        if (year := fin.get("reporting_price_base_year")) is not None:
            return f"Real {year} GBP/net MWh · discount base {fin['base_year']}"
        if (
            fin["price_basis"] == "real"
            and fin["price_base_year"] is not None
            and fin["discount_rate_basis"] == "real"
            and set(fin["price_basis_overrides"].values()) <= {"real"}
        ):
            return (
                f"Real {fin['price_base_year']} GBP/net MWh · "
                f"discount base {fin['base_year']}"
            )
        return f"GBP/net MWh · inflation not applied · discount base {fin['base_year']}"
    return f"Flat nominal GBP/net MWh · discount base {fin['base_year']}"


def _discount(line: dict[str, Any]) -> str:
    inputs = line["inputs"]
    return discount_label(
        PlantSpec(**inputs["plant"]), FinancialAssumptions(**inputs["financial"])
    )


def _comparison(active: dict[str, Any], pin: dict[str, Any] | None, mode: str) -> str:
    if pin is None:
        return '<div class="card"><h2>Comparator</h2><p>None frozen.</p></div>'
    if mode == "comparable":
        difference = active["result"]["lcoe"] - pin["result"]["lcoe"]
        detail = f"<p><b>{difference:+,.2f} £/net MWh</b> vs comparison benchmark.</p>"
    else:
        detail = (
            "<p><b>Delta withheld.</b> Monetary or discount-date conventions "
            "are not confirmed as comparable.</p>"
        )
    return (
        '<div class="card"><h2>Comparison benchmark</h2>'
        f"<p>{_s(pin['label'])} · {_money(pin['result']['lcoe'])}/net MWh</p>"
        f"<p class='note'>{_s(_basis(pin))} · discount rate {_s(_discount(pin))}.</p>"
        f"<p class='note'>Operating role: {_s(pin['role'])}.</p>{detail}</div>"
    )


def _gas_chart(profile: int | float | dict[str, int | float]) -> str:
    if not isinstance(profile, dict) or len(profile) < 2:
        return (
            f"<p>Gas input: {_s(_assumption(profile, ',.2f'))} GBP/MWh fuel (HHV). "
            "No annual curve supplied.</p>"
        )
    values = _year_values(profile)
    low, high = min(v for _, v in values), max(v for _, v in values)
    y0, y1 = low, high
    if y1 == y0:
        padding = max(1.0, abs(y0) * 0.04)
        y0, y1 = y0 - padding, y1 + padding
    span = y1 - y0
    first, last = values[0][0], values[-1][0]
    points = " ".join(
        (
            f"{68 + (yr - first) * 470 / (last - first):.1f},"
            f"{89 - (value - y0) * 66 / span:.1f}"
        )
        for yr, value in values
    )
    return (
        '<figure class="chart"><svg viewBox="0 0 550 122" role="img" '
        'aria-labelledby="gas-title gas-desc">'
        '<title id="gas-title">Annual gas price assumption</title>'
        '<desc id="gas-desc">'
        f"From {first} to {last}, ranging from {low:,.2f} to {high:,.2f} "
        "pounds per megawatt hour of fuel.</desc>"
        '<path d="M68 16 V90 H538 M68 23 H538" stroke="#7c8d85" fill="none"/>'
        f'<polyline points="{points}" fill="none" stroke="#152c24" stroke-width="2.5"/>'
        '<g font-size="12" fill="#243d33" font-family="system-ui,sans-serif">'
        f'<text x="60" y="27" text-anchor="end">{y1:,.2f}</text>'
        f'<text x="60" y="92" text-anchor="end">{y0:,.2f}</text>'
        f'<text x="68" y="111">{first}</text>'
        f'<text x="538" y="111" text-anchor="end">{last}</text></g></svg>'
        f"<figcaption>{first}: {values[0][1]:,.2f} · {last}: {values[-1][1]:,.2f} "
        "GBP/MWh fuel (HHV).</figcaption>"
        "</figure>"
    )


def _assumptions(active: dict[str, Any]) -> str:
    data = active["inputs"]
    plant, scenario, fin = data["plant"], data["scenario"], data["financial"]
    finance = FinancialAssumptions(**fin)
    start = plant["start_year"]
    details: tuple[tuple[str, str], ...] = (
        ("Net capacity", f"{plant['capacity_mw']:,.1f} MW"),
        ("Operating years", f"{start}–{start + plant['lifetime_years'] - 1}"),
        (
            "Operating load (of available hours)",
            _assumption(scenario["load_factor"], ".1%"),
        ),
        (
            "Availability · HHV efficiency",
            f"{_assumption(plant['availability'], '.1%')} · "
            f"{_percent(plant['efficiency'])}",
        ),
        (
            "Carbon price",
            f"£{_assumption(scenario['carbon_price_gbp_per_tonne'], ',.2f')}/tCO₂",
        ),
        ("Discount rate", _discount(active)),
        ("Valuation date", valuation_label(finance)),
        (
            "Default financial input basis · base year",
            f"{finance.price_basis} · {finance.price_base_year or 'not declared'}",
        ),
        ("Inflation", inflation_label(finance)),
    )
    if dated := finance.dated:
        details += (
            ("Financial year end", dated.get("year_end", "12-31")),
            ("Reporting price month", dated["reporting_price_date"]),
        )
    return (
        "<dl>"
        + "".join(f"<div><dt>{_s(k)}</dt><dd>{_s(v)}</dd></div>" for k, v in details)
        + "</dl>"
    )


def _ledger(active: dict[str, Any]) -> str:
    ledger = active["result"]["ledger"]
    cols, rows = ledger["columns"], ledger["rows"]
    cost = sum(row[cols.index("discounted_cost_gbp")] for row in rows)
    gen = sum(row[cols.index("discounted_generation_mwh")] for row in rows)
    return (
        "<table><caption>Ledger reconciliation</caption>"
        '<thead><tr><th scope="col">Measure</th>'
        '<th scope="col">Frozen result</th></tr></thead>'
        "<tbody>"
        f'<tr><th scope="row">Discounted lifetime cost</th>'
        f"<td>£{cost / 1e6:,.2f}m</td></tr>"
        f'<tr><th scope="row">Discounted net generation</th>'
        f"<td>{gen / 1e3:,.2f} GWh</td></tr>"
        f'<tr><th scope="row">Cost ÷ net generation</th>'
        f"<td>{_money(cost / gen)}/net MWh</td></tr>"
        '</tbody></table><p class="note">Full unrounded ledger supplied separately.</p>'
    )


def _dispatch_from_snapshot(case: dict[str, Any], year: int | None) -> float | None:
    plant = case["inputs"]["plant"]
    start = plant["start_year"]
    years = range(start, start + plant["lifetime_years"])
    frozen = case["result"]["ledger"]
    ledger = pd.DataFrame(frozen["rows"], columns=frozen["columns"]).set_index("year")
    parts = _dispatch_cost(ledger, years, year)
    return sum(parts.values()) if parts else None


def frozen_cost_table(
    data: dict[str, Any],
) -> tuple[str, list[tuple[str, str, str, str]]] | None:
    """Reconcile the three costs against the frozen pricing baseline."""
    if data["schema"] != FOCUS_SCHEMA_VERSION:
        return None
    active, anchor, year = (
        data["active"],
        data["pricing_baseline"],
        data["delivery_year"],
    )
    plant = active["inputs"]["plant"]
    start = plant["start_year"]
    last = start + min(plant["lifetime_years"], 6) - 1
    period = f"{start}–{last} weighted average" if year is None else str(year)
    basis_ok = _compatible(active, anchor)
    rows = []
    for measure, prefix, a, b in (
        (
            "Whole-life cost · LCOE",
            "MWh",
            active["result"]["lcoe"],
            anchor["result"]["lcoe"],
        ),
        (
            "Dispatch cost · SRMC",
            "MWh",
            _dispatch_from_snapshot(active, year),
            _dispatch_from_snapshot(anchor, year),
        ),
        (
            "Annualised fixed cost",
            "kW/year",
            active["result"]["annualised_fixed_cost"],
            anchor["result"]["annualised_fixed_cost"],
        ),
    ):
        delta = "Withheld"
        if basis_ok and a is not None and b is not None:
            change = display_delta(a, b)
            delta = "Unchanged" if not change else f"{change:+,.2f} £/{prefix}"
        rows.append(
            (
                measure,
                "Not available" if b is None else f"{_money(b)}/{prefix}",
                "Not available" if a is None else f"{_money(a)}/{prefix}",
                delta,
            )
        )
    return (
        f"Dispatch delivery: {period} · "
        f"Locked pricing baseline R{data['pricing_revision']:02d}",
        rows,
    )


def _pricing(data: dict[str, Any]) -> str:
    table = frozen_cost_table(data)
    if table is None:
        return ""
    context, rows = table
    rendered_rows = "".join(
        f'<tr><th scope="row">{_s(metric)}</th><td>{_s(base)}</td>'
        f"<td>{_s(working)}</td><td>{_s(delta)}</td></tr>"
        for metric, base, working, delta in rows
    )
    return (
        f"<section><table><caption>Frozen cost readout</caption><thead><tr>"
        '<th scope="col">Measure</th><th scope="col">Pricing baseline</th>'
        '<th scope="col">Frozen</th><th scope="col">Change</th></tr></thead>'
        f"<tbody>{rendered_rows}</tbody></table>"
        f'<p class="note">{_s(context)}.</p></section>'
    )


def _tariffs(active: dict[str, Any]) -> str:
    if (pair := active["result"].get("tariffs")) is None:
        return ""
    return (
        f"<p>Flat nominal: {_money(pair['flat_nominal'])}/net MWh · "
        f"Inflation-linked: {_money(pair['inflation_linked'])}/net MWh "
        f"({_s(pair['reporting_price_date'])} prices).</p>"
    )


def render_brief(snapshot: Snapshot) -> str:
    """Build a private-to-the-browser HTML document without external resources."""
    data = snapshot.details()
    active = data["active"]
    gas = active["inputs"]["scenario"]["fuel_price_gbp_per_mwh"]
    context = (
        (
            "<section class='context'><h2>Decision context</h2>"
            f"<p>{_s(data['context'])}</p></section>"
        )
        if data["context"]
        else ""
    )
    return f"""<!doctype html>
<html lang="en-GB"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>LCONRG · Frozen decision brief</title><style>{_STYLE}</style></head>
<body><main><header><p class="eyebrow">LCONRG / Frozen decision brief</p>
<h1>{_s(active["label"])}</h1><p>{_s(_basis(active))}.</p></header>
<section class="grid" aria-label="Decision metrics"><div class="card">
<h2>Levelised cost</h2><p class="headline">{_money(active["result"]["lcoe"])}</p>
<p>per net MWh · operating role: {_s(active["role"])}.</p>{_tariffs(active)}</div>
{_comparison(active, data["comparator"], data["comparison"])}</section>
<p class="note" style="margin-top:.52rem">LCOE compares cost, not equivalent
system services or operating roles.</p>
{context}
{_pricing(data)}
<section><h2>Key effective assumptions</h2>{_assumptions(active)}</section>
<section><h2>Gas price assumption</h2>{_gas_chart(gas)}</section>
<section>{_ledger(active)}</section>
<footer>Frozen R{data["revision"]:02d} · {_s(data["created_utc"])}
 · engine {_s(data["engine"]["version"])}
<br>SHA-256 <code>{_s(snapshot.content_hash)}</code></footer>
</main></body></html>"""
