// Only presentation and input events live here. Prices come from Python.
const sessions = new WeakMap();
const fmt = new Intl.NumberFormat("en-GB", {
  minimumFractionDigits: 2, maximumFractionDigits: 2,
});
const money = (v) => fmt.format(Object.is(v, -0) ? 0 : v);

function node(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) el.setAttribute(key, value);
  el.append(...children.filter(child => child !== null));
  return el;
}
function focusKey(el, key) { el.dataset.focus = key; return el; }
function button(text, key, click) {
  const el = focusKey(node("button", {type: "button"}, text), key);
  el.addEventListener("click", click);
  return el;
}
function details(key, title, open, ...children) {
  const el = node("details", {"data-detail": key}, focusKey(node("summary", {}, title), key),
    ...children);
  el.open = open.has(key);
  return el;
}
function dropdown(name, key, rows, selected, onChange) {
  const select = focusKey(node("select", {"aria-label": name}), key);
  for (const [value, label] of rows) select.append(node("option", {value}, label));
  select.value = selected;
  if (onChange) select.addEventListener("change", () => onChange(select.value));
  return select;
}
function folds(q, index, open) {
  const palette = ["#13654f", "#718d7f", "#b2c7b6", "#aac567", "#d8e5d9", "#c8d8ad"];
  const total = q.parts.reduce((acc, [, value]) => acc + value, 0);
  const stack = index === 0 && total > 0 && q.parts.every(([, v]) => v >= 0);
  const legend = node("dl", {class: "breakdown"});
  const bar = node("div", {class: "stack", "aria-hidden": "true"});
  q.parts.forEach(([label, value], i) => {
    const swatch = stack ? node("i", {"aria-hidden": "true"}) : null;
    if (swatch) {
      swatch.style.background = palette[i % palette.length];
      const part = node("i");
      part.style.background = swatch.style.background;
      part.style.flexBasis = `${100 * value / total}%`;
      bar.append(part);
    }
    legend.append(node("div", {}, node("dt", {}, swatch, label),
      node("dd", {}, money(value))));
  });
  return details(`quote-${index}`, q.fold, open,
    q.parts.length ? node("p", {class: "quiet"}, q.basis) : null,
    stack ? bar : null, q.parts.length ? legend : null,
    q.note ? node("p", {class: "quiet note"}, q.note) : null);
}
function readout(data, open, send) {
  const quotes = data.quotes.map((q, index) => {
    const text = q.value === null ? "Not available" : money(q.value);
    const accessible = q.value === null ? text : `£${text}/${q.unit.replace("£/", "")}`;
    const value = node("div", {class: "studio-quote-number", role: "group",
      "aria-label": accessible, "data-value": accessible},
      node("strong", {"aria-hidden": "true"}, text),
      q.value === null ? null : node("span", {"aria-hidden": "true"}, q.unit));
    const changed = q.delta !== null && Math.abs(q.delta) >= 0.005;
    const movement = q.delta === null ? "No comparable pricing baseline"
      : !changed ? "Matches baseline"
      : `${q.delta > 0 ? "+" : ""}${money(q.delta)} ${q.unit} vs pricing baseline`;
    const context = node("div", {class: "quote-context quiet"}, q.context);
    if (index === 1) {
      const first = data.years[0], last = data.years[Math.min(data.years.length, 6) - 1];
      const options = [["average", first === last ? String(first)
        : `${first}–${String(last).slice(-2)} avg.`],
      ...data.years.map(y => [y, String(y)])];
      const help = "Average for the first six operating years, weighted by discounted net generation.";
      context.append(node("label", {}, "Delivery period ",
        dropdown(`Delivery period`, "delivery", options,
          data.year ?? "average", selected => send("delivery", {
            year: selected === "average" ? null : Number(selected),
          }))));
      context.querySelector("select").title = help;
    }
    return node("section", {class: `quote ${index === 0 ? "hero" : ""}`},
      node("h2", {class: "eyebrow"}, q.label), value,
      node("p", {class: `movement ${changed && q.delta > 0 ? "up" : "quiet"}`}, movement),
      context, folds(q, index, open));
  });
  return node("div", {class: "studio-readout", "aria-label": "Pricing results"}, ...quotes);
}
function svgNode(tag, attrs, text) {
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, value] of Object.entries(attrs)) el.setAttribute(key, value);
  if (text !== undefined) el.textContent = text;
  return el;
}
function plot(driver) {
  const rows = driver.rows;
  const values = rows.flatMap(([, before, after]) => [before, after]);
  const min = Math.min(...values), max = Math.max(...values);
  const margin = Math.max((max - min) * .1, Math.abs(max) * .02, .03);
  const lo = min - margin, hi = max + margin;
  const first = rows[0][0], last = rows.at(-1)[0];
  const x = year => first === last ? 230 : 53 + (year - first) * 395 / (last - first);
  const y = amount => 110 - (amount - lo) * 93 / (hi - lo);
  const svg = svgNode("svg", {viewBox: "0 0 465 140", role: "img",
    "aria-label": `${driver.label} working and pricing baseline curves; data table below`});
  for (const amount of [lo, (lo + hi) / 2, hi]) {
    const yy = y(amount);
    svg.append(svgNode("line", {x1: 53, y1: yy, x2: 448, y2: yy, class: "axis"}),
      svgNode("text", {x: 48, y: yy + 4, "text-anchor": "end"}, money(amount)));
  }
  for (const year of [...new Set([first, Math.round((first + last) / 2), last])]) {
    svg.append(svgNode("text", {x: x(year), y: 129, "text-anchor": "middle"}, year));
  }
  for (const [index, cls] of [[1, "base-line"], [2, "working-line"]]) {
    if (rows.length === 1) {
      svg.append(svgNode("circle", {cx: x(first), cy: y(rows[0][index]), r: 3, class: cls}));
    } else {
      svg.append(svgNode("polyline", {
        points: rows.map(row => `${x(row[0])},${y(row[index])}`).join(" "),
        class: cls,
      }));
    }
  }
  return node("figure", {}, node("figcaption", {class: "quiet"}, driver.unit),
    svg, node("p", {class: "quiet chart-key"}, "Solid: working · Dashed: pricing baseline"));
}
function annualTable(driver, open) {
  const table = node("table", {}, node("thead", {}, node("tr", {},
    ...["Year", "Pricing baseline", "Working"].map(s => node("th", {scope: "col"}, s)))),
  node("tbody", {}, ...driver.rows.map(([year, base, value]) => node("tr", {},
    node("th", {scope: "row"}, String(year)), node("td", {}, money(base)),
    node("td", {}, money(value))))));
  return details("annual", "Annual values table", open,
    node("div", {class: "table-scroll", tabindex: "0"}, table));
}
function editor(data, open, send, savedYear, savedShift) {
  const driver = data.drivers[data.driver];
  const panel = node("section", {class: "studio-editor", "aria-labelledby": "assumptions"},
    node("div", {class: "editor-head"}, node("h2", {id: "assumptions"}, "Edit assumptions"),
      node("div", {class: "editor-actions"},
        node("span", {class: "pending-message", "data-pending": "", "aria-hidden": "true"},
          "Updating…"),
        button("Undo last edit", "undo", () => send("undo")))));
  panel.querySelector("button").disabled = !data.undo;
  if (data.error) panel.append(node("p", {role: "alert", class: "error"}, data.error));
  if (!driver) return panel;
  const radios = node("div", {class: "drivers", role: "radiogroup", "aria-label": "Assumption"});
  for (const [kind, item] of Object.entries(data.drivers)) {
    const input = focusKey(node("input", {name: "driver", type: "radio", value: kind}), kind);
    input.checked = kind === data.driver;
    input.onchange = () => send("driver", {driver: kind});
    const values = item.rows.map(row => row[2]);
    const min = Math.min(...values), max = Math.max(...values);
    const show = min === max ? money(min) : `${money(min)}–${money(max)}`;
    radios.append(node("label", {}, input, node("span", {}, item.label),
      node("strong", {"aria-hidden": "true"}, show)));
  }
  panel.append(radios);
  const shiftName = `All-year shift (%) · ${driver.label}`;
  const shift = focusKey(node("input", {type: "text", inputmode: "decimal",
    maxlength: 64, placeholder: "e.g. +10 or -15", "aria-label": shiftName,
    required: ""}), "shift");
  shift.value = savedShift ?? "";
  const apply = focusKey(node("button", {type: "submit", class: "primary"}, "Apply"), "apply");
  const form = node("form", {class: "shift"}, node("label", {}, shiftName, shift), apply);
  form.onsubmit = e => {
    e.preventDefault();
    if (shift.value.trim()) send("shift", {driver: data.driver, value: shift.value});
  };
  const row = driver.rows.find(([y]) => y === savedYear) ?? driver.rows[0];
  const exactName = `Exact year value (${driver.unit})`;
  const exactValue = focusKey(node("input", {type: "text", inputmode: "decimal",
    maxlength: 64, "aria-label": exactName, required: ""}), "exact");
  exactValue.value = row[2];
  const year = dropdown("Operating year", "year", driver.rows.map(([y]) => [y, String(y)]),
    row[0], val => { exactValue.value = driver.rows.find(([y]) => y === Number(val))[2]; });
  const exactForm = node("form", {class: "exact-form"}, node("label", {}, "Operating year", year),
    node("label", {}, exactName, exactValue),
    focusKey(node("button", {type: "submit", class: "primary"}, "Apply selected year"), "apply-year"));
  exactForm.onsubmit = e => {
    e.preventDefault();
    if (exactValue.value.trim()) send("year", {driver: data.driver, year: Number(year.value), value: exactValue.value});
  };
  panel.append(node("div", {class: "editor-grid"},
    node("div", {}, node("p", {class: "scope"}, driver.scope),
      driver.terms ? node("p", {class: "quiet note"}, `${driver.terms} · Exact edits affect the selected year.`) : null,
      form, node("p", {class: "quiet note"},
        "% versus the locked pricing baseline. Replaces exact-year overrides.")),
    plot(driver)), details("edit-exact", "Edit individual years", open, exactForm),
    annualTable(driver, open));
  return panel;
}
function comparison(data) {
  const field = node("section", {class: "studio-field"},
    node("p", {class: "quiet"}, `${data.scenario} scenario`),
    node("h2", {"aria-label": `Generation cost · ${data.scenario}`},
      "Generation cost ", node("small", {}, "£/MWh")));
  const list = node("ul");
  const values = data.comparison.map(row => row[1]).filter(v => v !== null);
  const ceiling = Math.max(1, ...values);
  const bars = values.every(value => value >= 0);
  for (const [label, value, status] of data.comparison) {
    const active = status === "Selected";
    const track = bars && value !== null ? node("span", {class: "track", "aria-hidden": "true"}, node("i"))
      : node("span", {"aria-hidden": "true"});
    if (track.firstChild) track.firstChild.style.width = `${100 * value / ceiling}%`;
    list.append(node("li", {class: active ? "selected" : ""}, node("span", {}, label,
      active ? node("small", {}, " · Selected") : null), track,
    node("strong", {}, value === null ? status : money(value))));
  }
  field.append(list, node("p", {class: "quiet note"}, "Different operating roles are not capacity-equivalent."));
  return field;
}
export default function render({data, parentElement, setTriggerValue}) {
  const root = parentElement.querySelector(".focus-widget");
  if (!root || !data) return;
  const prev = sessions.get(root) ?? {};
  const sameCase = prev.identity === JSON.stringify(data.context.slice(0, 3));
  const keepFields = sameCase && prev.driver === data.driver;
  const open = new Set(sameCase ? [...root.querySelectorAll("details[open]")]
    .map(el => el.dataset.detail) : []);
  const active = root.getRootNode().activeElement;
  const activeKey = root.contains(active) ? active.dataset.focus : prev.pending?.focus;
  const typedShift = keepFields && (prev.rev === data.context[3] || data.error)
    ? root.querySelector('[data-focus="shift"]')?.value : "";
  const year = keepFields ? Number(root.querySelector('[data-focus="year"]')?.value) : null;
  const pending = prev.pending?.nonce !== data.ack ? prev.pending : null;
  const state = {identity: JSON.stringify(data.context.slice(0,3)), driver: data.driver,
    rev: data.context[3], pending: sameCase ? pending : null};
  sessions.set(root, state);
  const send = (kind, details = {}) => {
    if (state.pending) return;
    const nonce = `${Date.now()}-${Math.random()}`;
    state.pending = {nonce, kind, focus: root.getRootNode().activeElement?.dataset?.focus};
    root.setAttribute("aria-busy", "true");
    for (const control of root.querySelectorAll("button, select, input[type=radio]")) {
      control.disabled = true;
    }
    setTriggerValue("action", {nonce, kind, context: data.context, ...details});
  };
  const delta = node("div", {class: "bridge"});
  if (data.movement.length) delta.append(node("section", {role: "status"},
    node("h2", {}, "What moved?"), ...data.movement.map(text => node("p", {class: "quiet"}, text))));
  delta.append(button("Inspect in Matrix", "matrix", () => send("matrix")));
  root.replaceChildren(...[
    data.quotes.length ? readout(data, open, send) : null, delta,
    node("div", {class: "workspace"}, editor(data, open, send, year, typedShift), comparison(data)),
  ].filter(el => el !== null));
  root.setAttribute("aria-busy", state.pending ? "true" : "false");
  const live = parentElement.querySelector(".focus-announcement");
  if (!sameCase && live) live.textContent = "";
  if (sameCase && live && prev.pending && prev.pending.nonce === data.ack
      && !data.error && ["shift", "year", "undo"].includes(prev.pending.kind)) {
    const quote = data.quotes[0];
    live.textContent = quote
      ? `Working revision ${data.context[3]}. Whole-life cost ${money(quote.value)} pounds per megawatt-hour.`
      : `Working revision ${data.context[3]}.`;
  }
  if (activeKey && (active === document.body || root.contains(active) || !active || active.isConnected === false)) {
    [...root.querySelectorAll("[data-focus]")].find(el => el.dataset.focus === activeKey)
      ?.focus({preventScroll: true});
  }
}
