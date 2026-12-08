// "Your bike" card: rider & bike measurements, saddle-height cross-check, crank length.
// Reads the server's d.bike_fit block (src/bike_fit.py); tolerates fits saved without it.
import { h, icon, deg, mm } from "./util.js";

// Mirrors bike_fit.LIMITS (the server validates too)
export const MEASUREMENTS = [
  { key: "inseam_cm", label: "Inseam", unit: "cm", min: 55, max: 110, step: 0.5, hint: "Barefoot, book pressed up firmly, floor to the top of the book" },
  { key: "saddle_height_mm", label: "Saddle height", short: "Saddle", unit: "mm", min: 450, max: 1000, step: 1, hint: "Centre of the bottom bracket to the top of the saddle, along the seat tube" },
  { key: "saddle_setback_mm", label: "Saddle setback", short: "Setback", unit: "mm", min: -80, max: 150, step: 1, hint: "Saddle nose behind the bottom bracket (negative if ahead)" },
  { key: "bar_drop_mm", label: "Bar drop", unit: "mm", min: -150, max: 250, step: 1, hint: "Saddle top to bar top (negative if the bars are higher)" },
  { key: "stem_mm", label: "Stem length", short: "Stem", unit: "mm", min: 30, max: 160, step: 1, hint: "" },
  { key: "reach_mm", label: "Reach", unit: "mm", min: 300, max: 800, step: 1, hint: "Saddle nose to the centre of the handlebar" },
];

const fmt = (v, unit) => (v == null || !isFinite(v) ? "–" : unit === "cm" ? `${Number(v).toLocaleString()} cm` : mm(v));
const round0 = (v) => Math.round(v);

/** Current measurement values for a fit (inseam lives on rider, the rest on bike). */
export function measurementValues(d) {
  const inp = d.bike_fit?.inputs || {};
  const out = {};
  for (const m of MEASUREMENTS) out[m.key] = inp[m.key] ?? (m.key === "inseam_cm" ? d.rider?.inseam_cm : d.bike?.[m.key]) ?? null;
  return out;
}

function heightGauge(bf) {
  const band = bf.formula_band_mm;
  const cur = bf.inputs?.saddle_height_mm;
  const tgt = bf.target_saddle_mm;
  if (!band) return "";
  const pts = [band[0], band[1], cur, tgt].filter((v) => v != null);
  const span = Math.max(band[1] - band[0], 20);
  const min = Math.min(...pts) - span * 0.6, max = Math.max(...pts) + span * 0.6;
  const P = (x) => `${((x - min) / (max - min)) * 100}%`;
  const label = [`Inseam formulas ${round0(band[0])} to ${round0(band[1])} mm`, cur != null ? `your saddle ${round0(cur)} mm` : null,
    tgt != null && tgt !== cur ? `video target ${round0(tgt)} mm` : null].filter(Boolean).join(", ");
  return h("div", {},
    h("div", { class: "gauge", role: "img", "aria-label": label },
      h("div", { class: "gauge-band", style: `left:${P(band[0])};width:calc(${P(band[1])} - ${P(band[0])})` }),
      cur != null ? h("div", { class: "gauge-pin", style: `left:${P(cur)}`, title: `Now ${round0(cur)} mm` }) : "",
      tgt != null && tgt !== cur ? h("div", { class: "gauge-pin ghost", style: `left:${P(tgt)}`, title: `Target ${round0(tgt)} mm` }) : ""),
    h("div", { class: "gauge-scale", "aria-hidden": "true" },
      h("span", {}, `${round0(min)} mm`),
      h("span", {}, cur != null ? (tgt != null && tgt !== cur ? "● now  ◌ target" : "● now") : "band: inseam formulas"),
      h("span", {}, `${round0(max)} mm`)));
}

function methodTable(bf) {
  const v = bf.video;
  const rows = [];
  if (v) {
    const tgt = bf.target_saddle_mm;
    const val = tgt != null ? mm(tgt) : v.step_mm ? `${v.step_mm > 0 ? "Raise" : "Lower"} ${Math.abs(round0(v.step_mm))} mm` : v.step_mm === 0 ? "Keep" : "–";
    rows.push(h("tr", { class: "bike-row-video" },
      h("th", { scope: "row" }, "Video: your knee angle", h("small", {}, `Holmes method, measured while riding: ${deg(v.knee_flex_bdc, 0)} of knee bend at the bottom (25–35° static ≈ 30–40° riding at easy–steady effort)`)),
      h("td", {}, val)));
  }
  for (const f of bf.formulas || []) {
    rows.push(h("tr", {},
      h("th", { scope: "row" }, f.name, f.note ? h("small", {}, f.note) : ""),
      h("td", {}, f.range ? `${round0(f.range[0])}–${round0(f.range[1])} mm` : mm(f.mm))));
  }
  if (!rows.length) return "";
  return h("div", { class: "table-scroll" }, h("table", { class: "data-table bike-table" },
    h("thead", {}, h("tr", {}, h("th", { scope: "col" }, "Method"), h("th", { scope: "col" }, "BB to saddle top"))),
    h("tbody", {}, rows)));
}

function crankBlock(c) {
  if (!c) return "";
  const sim = (c.sim || []).filter((r) => r.crank_mm <= c.current_mm + 0.01);
  let simEl = "";
  if (sim.length > 1) {
    const idx = Math.max(0, sim.findIndex((r) => r.crank_mm === (c.suggest_mm ?? c.current_mm)));
    const out = h("output", { class: "num t-secondary" });
    const knee = h("div", { class: "readout-value" }), hip = h("div", { class: "readout-value" }), raise = h("div", { class: "readout-value" });
    const range = h("input", { type: "range", min: 0, max: sim.length - 1, step: 1, value: idx, "aria-label": "Crank length to simulate" });
    const update = () => {
      const r = sim[Number(range.value)];
      out.textContent = `${r.crank_mm} mm`;
      range.setAttribute("aria-valuetext", `${r.crank_mm} millimetres`);
      knee.textContent = deg(r.knee_flex, 0);
      hip.textContent = deg(r.hip_closed, 0);
      raise.textContent = r.saddle_change_mm ? `+${r.saddle_change_mm} mm` : "–";
    };
    range.addEventListener("input", update);
    update();
    simEl = h("div", { class: "simulator" },
      h("div", { class: "simulator-head" }, h("span", { class: "t-h3" }, "Crank length simulator"), out),
      range,
      h("div", { class: "simulator-out kv-5" },
        h("div", { class: "readout" }, h("div", { class: "readout-label" }, "Knee bend at top"), knee),
        h("div", { class: "readout" }, h("div", { class: "readout-label" }, "Hip angle at top"), hip),
        h("div", { class: "readout" }, h("div", { class: "readout-label" }, "Raise saddle"), raise)),
      h("p", { class: "t-caption", style: "margin-top: var(--s-2)" }, "Your measured leg re-posed on a shorter crank, with the saddle raised by the same amount."));
  }
  return h("div", { class: "bike-sub" },
    h("h3", { class: "bike-sub-title" }, "Crank length",
      c.status === "consider" ? h("span", { class: "badge badge-watch" }, icon("info"), `Try ${c.suggest_mm} mm`) : h("span", { class: "badge badge-ok" }, icon("circle-check"), `${c.current_mm} mm is fine`)),
    h("p", { class: "t-small t-secondary" }, c.summary),
    c.guide_note ? h("p", { class: "t-caption" }, c.guide_note) : "",
    simEl);
}

function editForm(values, onSave) {
  const inputs = {};
  const err = h("p", { class: "field-error", role: "alert", hidden: true });
  const form = h("form", { class: "bike-form", novalidate: true },
    h("div", { class: "bike-fields" }, MEASUREMENTS.map((m) => {
      const id = `bf-${m.key}`;
      inputs[m.key] = h("input", { class: "input", id, type: "number", inputmode: "decimal", min: m.min, max: m.max, step: m.step, value: values[m.key] ?? "" });
      return h("div", { class: "field" },
        h("label", { class: "field-label", for: id }, m.label, " ", h("span", { class: "optional" }, `(${m.unit})`)),
        h("div", { class: "input-affix" }, inputs[m.key], h("span", { class: "affix" }, m.unit)),
        m.hint ? h("span", { class: "field-hint" }, m.hint) : "");
    })),
    err,
    h("div", { class: "row", style: "gap: var(--s-2); margin-top: var(--s-3)" },
      h("button", { class: "btn btn-primary btn-sm", type: "submit" }, icon("check"), "Save and update plan")));
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const body = {};
    for (const m of MEASUREMENTS) {
      const raw = inputs[m.key].value.trim();
      const v = raw === "" ? null : Number(raw);
      const bad = v != null && (!isFinite(v) || v < m.min || v > m.max);
      inputs[m.key].setAttribute("aria-invalid", String(bad));
      if (bad) {
        err.hidden = false;
        err.replaceChildren(icon("triangle-alert", "icon icon-sm"), `${m.label} should be between ${m.min} and ${m.max} ${m.unit}.`);
        inputs[m.key].focus();
        return;
      }
      body[m.key] = v;
    }
    err.hidden = true;
    const btn = form.querySelector("button[type=submit]");
    btn.disabled = true;
    try { await onSave(body); } finally { btn.disabled = false; }
  });
  return form;
}

/**
 * Render the card into `box`. onSave(values) posts the measurements (rescore); editable=false
 * (the sample fit) hides the form.
 */
export function renderBikeCard(box, d, { onSave, editable = true } = {}) {
  const bf = d.bike_fit;
  if (!bf) { box.hidden = true; return; }
  box.hidden = false;
  const body = box.querySelector("[data-bike-body]");
  const values = measurementValues(d);
  const hasAny = MEASUREMENTS.some((m) => values[m.key] != null);
  const inp = bf.inputs || {};
  const parts = [];

  // Headline: absolute saddle target
  const tgt = bf.target_saddle_mm, cur = inp.saddle_height_mm;
  if (tgt != null && cur != null) {
    const delta = tgt - cur;
    parts.push(h("div", { class: "bike-target" },
      h("div", { class: "readout" }, h("div", { class: "readout-label" }, "Target saddle height"), h("div", { class: "readout-value", id: "bike-target-mm" }, mm(tgt))),
      h("p", { class: "t-small t-secondary" }, Math.abs(delta) < 0.5 ? `Keep it at ${mm(cur)}: knee extension is in range.` :
        `${delta > 0 ? "Raise" : "Lower"} it ${Math.abs(round0(delta))} mm from ${mm(cur)}${bf.video?.capped ? ", as a first step" : ""}. Measured from the centre of the bottom bracket to the top of the saddle.`)));
  } else if (!hasAny) {
    parts.push(h("p", { class: "t-small t-secondary" }, editable
      ? "Add your inseam and current saddle height to get an exact target height in millimetres and a cross-check against the classic inseam formulas."
      : "Riders who add their inseam and saddle height get an exact target height and a cross-check against the inseam formulas."));
  }

  const shown = MEASUREMENTS.filter((m) => values[m.key] != null);
  if (shown.length) {
    parts.push(h("div", { class: "kv bike-kv" }, shown.map((m) =>
      h("div", { class: "readout" }, h("div", { class: "readout-label" }, m.short || m.label), h("div", { class: "readout-value" }, fmt(values[m.key], m.unit)))),
      h("div", { class: "readout" }, h("div", { class: "readout-label" }, "Cranks"), h("div", { class: "readout-value" }, `${inp.crank_mm} mm`))));
  }

  if (bf.formula_band_mm || bf.video) {
    parts.push(h("div", { class: "bike-sub" },
      h("h3", { class: "bike-sub-title" }, "Saddle height check",
        bf.current_vs_formulas ? h("span", { class: `badge ${bf.current_vs_formulas === "within" ? "badge-ok" : "badge-watch"}` },
          bf.current_vs_formulas === "within" ? "Inside formula range" : bf.current_vs_formulas === "below" ? "Below formula range" : "Above formula range") : ""),
      heightGauge(bf),
      methodTable(bf),
      h("p", { class: "t-caption" }, "The video measures your actual knee angle, so it takes precedence. Inseam formulas are a sanity check: they ignore shoes, pedals, cleats and saddle shape.")));
  }

  const notes = (bf.notes || []).filter((n) => !/^(Keep|Raise|Lower) your saddle/.test(n));
  if (bf.leg_check) notes.push(bf.leg_check.text);
  if (notes.length) {
    const isWarn = (n) => n === bf.leg_check?.text && bf.leg_check.status === "warn";
    parts.push(h("ul", { class: "quality-list" }, notes.map((n) =>
      h("li", { class: isWarn(n) ? "warn" : "ok" }, icon(isWarn(n) ? "triangle-alert" : "info"), n))));
  }

  parts.push(crankBlock(bf.crank));

  if (editable && onSave) {
    parts.push(h("details", { class: "bike-details", open: !hasAny ? true : null },
      h("summary", {}, icon("chevron-right"), hasAny ? "Edit measurements" : "Add your measurements"),
      editForm(values, onSave)));
  }
  if (bf.sources?.length) {
    parts.push(h("details", { class: "bike-details" },
      h("summary", {}, icon("chevron-right"), "Methods and sources"),
      h("ul", { class: "bike-sources" }, bf.sources.map((s) => h("li", {}, s.text)))));
  }
  body.replaceChildren(...parts.filter(Boolean));
}
