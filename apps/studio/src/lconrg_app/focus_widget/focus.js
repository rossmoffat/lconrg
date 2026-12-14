// Only presentation and input events live here. Prices come from Python.
const sessions = new WeakMap();
const fmt = new Intl.NumberFormat("en-GB", {
  minimumFractionDigits: 2, maximumFractionDigits: 2,
});
const money = (v) => fmt.format(Object.is(v, -0) ? 0 : v);
const axisNumber = new Intl.NumberFormat("en-GB", {maximumFractionDigits: 2});
const compactNumber = new Intl.NumberFormat("en-GB", {
  notation: "compact", maximumFractionDigits: 1,
});
const themeMap = {
  canvas_bg: "--chalk", card_bg: "--paper", border_color: "--rule",
  text_primary: "--ink", text_muted: "--muted", brand_primary: "--pine",
  chart_secondary: "--baseline", pill_bg: "--pill",
  delta_increase_bg: "--delta-up-bg", delta_increase_text: "--delta-up-text",
  delta_decrease_bg: "--delta-down-bg", delta_decrease_text: "--delta-down-text",
  warning_bg: "--warning-bg", warning_text: "--warm",
};

function applyTheme(root, theme) {
  for (const [key, name] of Object.entries(themeMap)) {
    const value = theme?.[key];
    if (typeof value === "string" && /^#[0-9a-f]{6}$/i.test(value)) {
      root.style.setProperty(name, value);
    } else root.style.removeProperty(name);
  }
  const primary = theme?.brand_primary;
  if (typeof primary !== "string" || !/^#[0-9a-f]{6}$/i.test(primary)) {
    root.style.removeProperty("--on-brand");
    return;
  }
  const [r, g, b] = primary.slice(1).match(/../g).map(hex => {
    const c = parseInt(hex, 16) / 255;
    return c <= .04045 ? c / 12.92 : Math.pow((c + .055) / 1.055, 2.4);
  });
  root.style.setProperty("--on-brand",
    .2126 * r + .7152 * g + .0722 * b > .179 ? "#000000" : "#ffffff");
}

function node(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) el.setAttribute(key, value);
  el.append(...children.filter(child => child !== null));
  return el;
}
function focusKey(el, key) { el.dataset.focus = key; return el; }
function jump(target) {
  if (!target) return;
  target.focus({preventScroll: true});
  target.scrollIntoView({block: "start", behavior: "auto"});
}
function compactBasis(value) {
  if (!value) return "";
  return value.replace(/^Flat nominal/i, "Nominal").replace(/ per net MWh$/i, "");
}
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
  const palette = ["var(--pine)", "var(--baseline)", "var(--swatch-3)",
    "var(--swatch-4)", "var(--swatch-5)", "var(--swatch-6)"];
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
function readout(data, open, send, toEditor) {
  const quotes = data.quotes.map((q, index) => {
    const text = q.value === null ? "Not available" : money(q.value);
    const accessible = q.value === null ? text : `£${text}/${q.unit.replace("£/", "")}`;
    const value = node("div", {class: "studio-quote-number", role: "group",
      "aria-label": accessible, "data-value": accessible},
      node("strong", {"aria-hidden": "true"}, text),
      q.value === null ? null : node("span", {"aria-hidden": "true"}, q.unit));
    const changed = q.delta !== null && Math.abs(q.delta) >= 0.005;
    const direction = !changed ? "neutral" : q.delta > 0 ? "increase" : "decrease";
    const movement = q.delta === null ? "No comparable pricing baseline"
      : !changed ? "Matches baseline"
      : `${q.delta > 0 ? "▲ +£" : "▼ −£"}${money(Math.abs(q.delta))}${q.unit.slice(1)} vs pricing baseline`;
    const basis = index === 0 ? compactBasis(data.price_basis_short || data.price_basis) : "";
    const context = node("div", {class: "quote-context quiet"},
      [q.context, basis].filter(Boolean).join(" · "));
    const edit = index === 0 && Object.keys(data.drivers).length
      ? button("Edit assumptions", "edit-jump", toEditor) : null;
    if (edit) edit.className = "edit-jump";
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
      node("h2", {class: "eyebrow", ...(index === 0
        ? {id: "focus-result", tabindex: "-1"} : {})}, q.label), value,
      node("p", {class: `movement delta-pill studio-delta-${direction}`}, movement),
      context, edit, folds(q, index, open));
  });
  return node("div", {class: "studio-readout", "aria-label": "Pricing results"}, ...quotes);
}
function svgNode(tag, attrs, text) {
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, value] of Object.entries(attrs)) el.setAttribute(key, value);
  if (text !== undefined) el.textContent = text;
  return el;
}
export function axisBounds(kind, values) {
  if (kind === "load") return [0, 100];
  const low = Math.min(0, ...values), high = Math.max(0, ...values);
  if (low === 0 && high === 0) return [0, 1];
  const headroom = value => Math.min(Number.MAX_VALUE, Math.abs(value) * 1.3);
  return [low < 0 ? -headroom(low) : 0, headroom(high)];
}
function axisTicks(kind, low, high) {
  if (kind === "load") return [0, 25, 50, 75, 100];
  // Preserve a labelled zero line when input prices legitimately go negative.
  return [...new Set([low, low / 2, 0, high / 2, high])].sort((a, b) => a - b);
}
function plot(driver) {
  const rows = driver.rows;
  const values = rows.flatMap(([, before, after]) => [before, after]);
  const [lo, hi] = axisBounds(driver.kind, values);
  const first = rows[0][0], last = rows.at(-1)[0];
  const left = 78, right = 446;
  const x = year => first === last ? (left + right) / 2
    : left + (year - first) * (right - left) / (last - first);
  const magnitude = Math.max(Math.abs(lo), Math.abs(hi));
  const bottom = lo / magnitude, top = hi / magnitude;
  const y = amount => 110 - (amount / magnitude - bottom) * 93 / (top - bottom);
  const svg = svgNode("svg", {
    viewBox: "0 0 465 140", role: "img",
    "data-axis-min": lo, "data-axis-max": hi,
    "aria-label": `${driver.label} working and pricing baseline curves; data table below`,
  });
  for (const amount of axisTicks(driver.kind, lo, hi)) {
    const yy = y(amount);
    const label = driver.kind === "load" ? `${amount}%`
      : Math.abs(amount) >= 1_000 ? compactNumber.format(amount) : axisNumber.format(amount);
    const minor = amount !== lo && amount !== hi && amount !== 0;
    svg.append(svgNode("line", {x1: left, y1: yy, x2: right, y2: yy, class: "axis"}),
      svgNode("text", {
        x: left - 6, y: yy + 4, "text-anchor": "end",
        class: minor ? "axis-label axis-label-minor" : "axis-label",
      }, label));
  }
  for (const year of [...new Set([first, Math.round((first + last) / 2), last])]) {
    const align = first === last ? "middle" : year === first ? "start"
      : year === last ? "end" : "middle";
    svg.append(svgNode("text", {
      x: x(year), y: 129, "text-anchor": align, class: "axis-label",
    }, year));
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
const methodLabels = {all: "All years", range: "Year range", annual: "Annual values"};
const shortUnits = {gas: "£/MWh HHV", carbon: "£/tCO₂", load: "%"};

function compactDriverValue(kind, rows) {
  const values = rows.map(row => row[2]);
  const low = Math.min(...values), high = Math.max(...values);
  const show = n => Math.abs(n) >= 1000 ? compactNumber.format(n) : axisNumber.format(n);
  const range = low === high ? show(low) : `${show(low)}–${show(high)}`;
  return kind === "load" ? range + "%" : `${range} ${shortUnits[kind]}`;
}

function editingMethods(current, send) {
  const group = node("div", {
    class: "edit-methods drivers", role: "radiogroup", "aria-label": "Editing method",
  });
  for (const [method, label] of Object.entries(methodLabels)) {
    const control = focusKey(node("input", {name: "edit-method", type: "radio", value: method}),
      `method-${method}`);
    control.checked = method === current;
    control.onchange = () => send("method", {method});
    group.append(node("label", {}, control, node("span", {}, label)));
  }
  return group;
}

function editorResult(data, toResult) {
  if (!data.quotes.length || data.quotes[0].value === null) return null;
  const quote = data.quotes[0];
  const revision = String(data.context[3]).padStart(2, "0");
  return node("div", {class: "editor-result"},
    node("p", {class: "quiet"}, [data.case_label, `Working R${revision}`].filter(Boolean).join(" · ")),
    node("strong", {}, `£${money(quote.value)}/MWh LCOE`),
    button("Back to result", "back-result", toResult));
}

function bulkLink(method) {
  const label = methodLabels[method].toLowerCase();
  return button(`Go to ${label} editor`, "bulk-jump", () => {
    jump(document.querySelector(`#studio-bulk-heading[data-method="${method}"]`));
  });
}

function editor(data, open, send, savedShift, toResult) {
  const driver = data.drivers[data.driver];
  const method = Object.hasOwn(methodLabels, data.edit_method) ? data.edit_method : "all";
  const panel = node("section", {class: "studio-editor", "aria-labelledby": "assumptions"},
    node("div", {class: "editor-head"}, node("h2", {id: "assumptions", tabindex: "-1"},
      "Edit assumptions"), node("div", {class: "editor-actions"},
        node("span", {class: "pending-message", "data-pending": "", "aria-hidden": "true"},
          "Updating…"),
        button("Undo last edit", "undo", () => send("undo")))),
    editorResult(data, toResult));
  panel.querySelector("button").disabled = !data.undo;
  if (data.error) panel.append(node("p", {role: "alert", class: "error"}, data.error));
  if (!driver) return panel;
  const radios = node("div", {class: "drivers", role: "radiogroup", "aria-label": "Assumption"});
  for (const [kind, item] of Object.entries(data.drivers)) {
    const description = `focus-driver-value-${kind}`;
    const input = focusKey(node("input", {
      name: "driver", type: "radio", value: kind, "aria-describedby": description,
    }), kind);
    input.checked = kind === data.driver;
    input.onchange = () => send("driver", {driver: kind});
    radios.append(node("label", {}, input, node("span", {}, item.label),
      node("strong", {id: description, "aria-hidden": "true"}, compactDriverValue(kind, item.rows))));
  }
  panel.append(radios, editingMethods(method, send));
  const first = driver.rows[0][0], last = driver.rows.at(-1)[0];
  const length = driver.rows.length;
  const window = first === last ? String(first) : `${first}–${last}`;
  const copy = node("div", {}, node("p", {class: "scope"}, driver.scope),
    node("p", {class: "quiet note"}, `Units: ${driver.unit}.`),
    driver.terms ? node("p", {class: "quiet note"}, `Input price basis: ${driver.terms}.`) : null,
    method === "all"
      ? node("p", {class: "quiet note"},
        `Changes all operating years of each case in scope. This case: ${window} (${length} ${length === 1 ? "year" : "years"}).`)
      : null);
  if (method === "all") copy.append(allYearsForm(data, driver, savedShift, send));
  else copy.append(bulkLink(method));
  panel.append(node("div", {class: "editor-grid"}, copy, plot(driver)), annualTable(driver, open));
  return panel;
}

function allYearsForm(data, driver, savedShift, send) {
  const shiftName = `All-year shift (%) · ${driver.label}`;
  const shift = focusKey(node("input", {type: "text", inputmode: "decimal",
    maxlength: 64, placeholder: "e.g. +10 or -15", "aria-label": shiftName,
    "aria-describedby": "focus-shift-error"}), "shift");
  shift.value = savedShift ?? "";
  const apply = focusKey(node("button", {type: "submit", class: "primary"}, "Apply"), "apply");
  const form = node("form", {class: "shift"}, node("label", {}, shiftName, shift), apply);
  const warning = node("p", {class: "error", role: "alert", id: "focus-shift-error", hidden: ""});
  const setWarning = message => {
    warning.textContent = message;
    warning.hidden = !message;
    if (message) shift.setAttribute("aria-invalid", "true");
    else shift.removeAttribute("aria-invalid");
  };
  shift.oninput = () => setWarning("");
  form.onsubmit = e => {
    e.preventDefault();
    const value = shift.value.trim();
    const amount = Number(value.replace(/^−/, "-"));
    let message = "";
    if (!value) message = "Enter a percentage shift before applying.";
    else if (!Number.isFinite(amount) || amount < -100 || amount > 900) {
      message = "Enter a percentage shift between −100% and +900%.";
    }
    setWarning(message);
    if (message) shift.focus({preventScroll: true});
    else send("shift", {driver: data.driver, value: amount});
  };
  return node("div", {}, form, warning, node("p", {class: "quiet note"},
    "Percent versus the locked pricing baseline. Replaces annual or range edits."));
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
  applyTheme(root, data.theme);
  const prev = sessions.get(root) ?? {};
  const sameCase = prev.identity === JSON.stringify(data.context.slice(0, 3));
  const keepFields = sameCase && prev.driver === data.driver;
  const open = new Set(sameCase ? [...root.querySelectorAll("details[open]")]
    .map(el => el.dataset.detail) : []);
  const active = root.getRootNode().activeElement;
  const activeKey = root.contains(active) ? active.dataset.focus : prev.pending?.focus;
  const typedShift = keepFields && (prev.rev === data.context[3] || data.error)
    ? root.querySelector('[data-focus="shift"]')?.value : "";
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
  const toEditor = () => jump(root.querySelector("#assumptions"));
  const toResult = () => jump(root.querySelector("#focus-result"));
  const delta = node("div", {class: "bridge"});
  const [summary, ...explanation] = data.movement;
  if (summary) delta.append(node("section", {},
    node("h2", {}, "What moved?"),
    node("p", {class: "movement-summary", role: "status"}, summary),
    explanation.length ? details("movement", "Show attribution details", open,
      ...explanation.map(text => node("p", {class: "quiet"}, text))) : null));
  delta.append(button("Inspect in Matrix", "matrix", () => send("matrix")));
  root.replaceChildren(...[
    data.quotes.length ? readout(data, open, send, toEditor) : null, delta,
    node("div", {class: "workspace"}, editor(data, open, send, typedShift, toResult), comparison(data)),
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
