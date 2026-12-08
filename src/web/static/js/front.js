// Front-view fit report: knee-trace chart, measurement cards, findings and the
// front-vs-front compare table. Data comes from result.frontal / result.checks /
// result.findings (see src/frontal.py).
import { h, svg, icon } from "./util.js";

const M = { t: 18, r: 14, b: 40, l: 48 };
const SEV = {
  ok: { label: "Typical", cls: "badge-ok", icon: "circle-check" },
  watch: { label: "Worth a look", cls: "badge-watch", icon: "triangle-alert" },
  info: { label: "For reference", cls: "", icon: "info" },
};

export const isFront = (d) => d?.mode === "front";

/** Unit suffix for a front-view distance. */
export function unitOf(fr) {
  return fr?.unit === "mm" ? "mm" : "% hip width";
}

function fmt(v, unit, signed = false) {
  if (v == null || !Number.isFinite(v)) return "–";
  const sign = signed && v > 0 ? "+" : v < 0 ? "−" : "";
  const a = Math.abs(v);
  if (unit === "°") return `${sign}${a.toFixed(1)}°`;
  return `${sign}${a.toFixed(0)} ${unit === "mm" ? "mm" : "%"}`;
}

export function formatCheck(c) {
  const v = c.value;
  if (Array.isArray(v)) return v.map((x) => fmt(x, c.unit, c.signed)).join(" · ");
  return fmt(v, c.unit, c.signed);
}

export function sevBadge(sev) {
  const s = SEV[sev] || SEV.info;
  return h("span", { class: `badge ${s.cls}` }, icon(s.icon), s.label);
}

/** Measurement cards (same list the PDF uses). */
export function renderChecks(root, d) {
  const checks = d.checks || [];
  root.replaceChildren(...checks.map((c) => {
    const half = c.ci && c.ci[0] != null && c.ci[1] != null ? (c.ci[1] - c.ci[0]) / 2 : null;
    return h("li", { class: "metric", dataset: { check: c.key } },
      h("div", { class: "metric-top" },
        h("span", { class: "metric-name" }, c.label),
        h("span", { class: "metric-value num" }, formatCheck(c),
          half != null ? h("small", { "aria-label": `plus or minus ${half.toFixed(0)}` }, `±${half.toFixed(0)}`) : "")),
      h("div", { class: "metric-sub" }, h("span", {}, c.unit === "°" ? "degrees" : unitOf(d.frontal)), sevBadge(c.status)),
      h("details", {}, h("summary", {}, icon("chevron-right"), "What this means"), h("p", {}, c.detail)));
  }));
  if (!checks.length) root.append(h("li", { class: "metric" }, h("p", { class: "t-small t-muted" }, "Not enough clear pedal strokes to measure the knee paths.")));
}

/** Findings in the plan card. */
export function renderFindings(root, d) {
  const finds = d.findings || [];
  const items = finds.filter((f) => f.severity !== "ok");
  const ok = finds.find((f) => f.severity === "ok");
  root.replaceChildren(
    items.length
      ? h("ol", { class: "plan" }, items.map((f, i) => h("li", { class: "plan-item", dataset: { priority: f.severity === "watch" ? 1 : 3 } },
          h("span", { class: "plan-num", "aria-hidden": "true" }, i + 1),
          h("div", {}, h("p", { class: "plan-title" }, f.title), h("p", { class: "plan-detail" }, f.detail),
            h("p", { style: "margin-top: var(--s-2)" }, sevBadge(f.severity))))))
      : "",
    ok ? h("div", { class: "plan-ok" }, icon("circle-check"), h("div", {}, h("p", { class: "t-h3" }, ok.title), h("p", { class: "t-small t-secondary" }, ok.detail))) : "",
    !finds.length ? h("p", { class: "t-small t-muted" }, "Not enough clear pedal strokes to describe the knee paths. Re-film with both knees in view.") : "",
    h("p", { class: "t-caption", style: "margin-top: var(--s-3)" },
      "Front-view findings are informational: knee travel varies 2–8 cm between riders, so the report leads with left/right differences and changes between your own fits."));
}

/** Summary card: left/right symmetry instead of a fit score. */
export function renderSummary(root, d) {
  const fr = d.frontal || {};
  const sym = fr.symmetry || {};
  const unit = unitOf(fr);
  const diff = sym.excursion_diff;
  const lim = fr.thresholds?.symmetry || 10;
  const finds = d.findings || [];
  const watch = finds.filter((f) => f.severity === "watch").length;
  const info = finds.filter((f) => f.severity === "info").length;
  const title = watch ? "Worth a look" : info ? "A few things to check" : finds.length ? "Even and steady" : "Not enough data";
  const C = 2 * Math.PI * 48;
  const frac = diff == null ? 0 : Math.max(0, 1 - Math.abs(diff) / (3 * lim));
  const ring = h("div", { class: "score-ring" });
  ring.innerHTML = `<svg viewBox="0 0 112 112" aria-hidden="true"><circle class="track" cx="56" cy="56" r="48" fill="none" stroke-width="10"/><circle class="value" cx="56" cy="56" r="48" fill="none" stroke-width="10" stroke-linecap="round" stroke-dasharray="${C}" stroke-dashoffset="${C}"/></svg>`;
  ring.append(h("div", { class: "score-ring-label" }, h("div", {},
    h("strong", {}, diff == null ? "–" : Math.abs(diff).toFixed(0)),
    h("span", {}, unit === "mm" ? "mm L/R diff" : "% L/R diff"))));
  root.replaceChildren(ring, h("div", { class: "score-text" },
    h("p", { class: "t-h2" }, title),
    h("p", { class: "t-small t-secondary" }, finds.find((f) => f.severity !== "ok")?.title || finds[0]?.title || "Front view: knee tracking, pelvis and sway."),
    h("p", { class: "t-caption" }, `Front view${fr.camera === "rear" ? " (filmed from behind)" : ""} · not scored, compare against your own fits`)));
  requestAnimationFrame(() => ring.querySelector(".value").setAttribute("stroke-dashoffset", String(C * (1 - frac))));
}

/** Readouts for the "Pedalling" card. */
export function frontReadouts(d) {
  const fr = d.frontal || {};
  const b = d.biomech || {};
  const unit = unitOf(fr);
  const legs = fr.legs || {};
  return [
    ["Cadence", b.cadence_rpm ? `${Math.round(b.cadence_rpm)} rpm` : "–"],
    ["Strokes modelled", b.cycles_detected ?? "–"],
    ["Knee travel L · R", [legs.left?.excursion, legs.right?.excursion].map((v) => fmt(v, unit)).join(" · ")],
    ["Pelvic rock", fmt(fr.pelvis?.rock_deg, "°")],
    ["Hip sway", fmt(fr.sway?.hip, unit)],
    ["Ankle spacing", fr.unit === "mm" ? fmt(fr.sway?.ankle_spacing, unit) : "–"],
  ];
}

// ---------------------------------------------------------------- knee trace chart
/**
 * The classic front-view knee trace: each knee's fitted path over the stroke, seen
 * from the front (rider's left on the right), equal scale on both axes.
 * Returns { setCursor(thetaLeft, thetaRight) }.
 */
export function renderKneeTrace(root, tableRoot, keyRoot, fr) {
  root.replaceChildren();
  tableRoot.replaceChildren();
  keyRoot.replaceChildren();
  const tr = fr?.trace;
  const sides = ["left", "right"].filter((s) => tr?.[s]);
  if (!sides.length) {
    root.append(h("p", { class: "t-small t-muted" }, "Not enough clear strokes to trace the knee paths."));
    return { setCursor() {} };
  }
  const unit = unitOf(fr);
  const W = Math.max(300, Math.round(root.clientWidth || 640));
  const H = Math.round(Math.min(360, Math.max(240, W * 0.5)));
  const IW = W - M.l - M.r, IH = H - M.t - M.b;
  const all = (k) => sides.flatMap((s) => [...tr[s][k], ...tr[s].samples[k]]).filter((v) => v != null);
  const xs = all("x"), ys = all("y");
  const spanX = Math.max(...xs.map(Math.abs)) * 1.1 || 1;
  const y0 = Math.min(...ys), y1 = Math.max(...ys);
  const spanY = (y1 - y0) * 1.15 || 1;
  const k = Math.min(IW / (2 * spanX), IH / spanY);
  const cx = M.l + IW / 2, cy = M.t + IH / 2, ym = (y0 + y1) / 2;
  const X = (x) => cx + x * k, Y = (y) => cy - (y - ym) * k;

  const legs = fr.legs || {};
  const label = `Knee paths seen from the front. ${sides.map((s) => `${s === "left" ? "Left" : "Right"} knee moves ${fmt(legs[s]?.excursion, unit)} side to side`).join(". ")}.`;
  const chart = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": label });
  const grid = svg("g", { class: "grid" });
  const axis = svg("g", { class: "axis" });
  grid.append(svg("line", { x1: cx, x2: cx, y1: M.t, y2: M.t + IH }));
  const base = 10 ** Math.floor(Math.log10(spanX / 4));
  const step = [1, 2, 5, 10].map((m) => m * base).find((s) => spanX / s <= 4) || 10 * base;
  for (let v = step; v < spanX; v += step) {
    for (const sg of [-1, 1]) {
      grid.append(svg("line", { x1: X(sg * v), x2: X(sg * v), y1: M.t, y2: M.t + IH }));
      axis.append(svg("text", { x: X(sg * v), y: M.t + IH + 16, "text-anchor": "middle" }, `${sg * v}`));
    }
  }
  axis.append(svg("text", { x: cx, y: M.t + IH + 16, "text-anchor": "middle" }, "0"));
  axis.append(svg("text", { x: M.l, y: H - 4, "text-anchor": "start" }, `← rider's right`));
  axis.append(svg("text", { x: W - M.r, y: H - 4, "text-anchor": "end" }, `rider's left →`));
  axis.append(svg("text", { x: cx, y: H - 4, "text-anchor": "middle" }, unit === "mm" ? "mm from centre line" : "% hip width"));
  chart.append(grid);

  const cls = { left: "series", right: "series series-2" };
  const dots = svg("g", { class: "samples" });
  for (const s of sides) {
    const sm = tr[s].samples;
    sm.x.forEach((x, i) => { if (x != null && sm.y[i] != null) dots.append(svg("circle", { cx: X(x), cy: Y(sm.y[i]), r: 1.4 })); });
  }
  chart.append(dots);
  const ext = svg("g", { class: "extreme" });
  for (const s of sides) {
    const pts = tr[s].x.map((x, i) => [x, tr[s].y[i]]).filter(([x, y]) => x != null && y != null);
    if (pts.length < 3) continue;
    chart.append(svg("polygon", { class: cls[s], points: pts.map(([x, y]) => `${X(x).toFixed(1)},${Y(y).toFixed(1)}`).join(" ") }));
    const [tx, ty] = pts[0];
    ext.append(svg("circle", { cx: X(tx), cy: Y(ty), r: 4 }));
    ext.append(svg("text", { x: X(tx), y: Math.max(M.t + 4, Y(ty) - 9), "text-anchor": "middle" }, "TDC"));
  }
  chart.append(ext, axis);

  const cursor = svg("g", { class: "cursor", visibility: "hidden" });
  const cdots = Object.fromEntries(sides.map((s) => [s, svg("circle", { r: 5 })]));
  Object.values(cdots).forEach((c) => cursor.append(c));
  chart.append(cursor);
  root.append(chart);

  keyRoot.append(
    ...sides.map((s) => h("span", {}, h("i", { class: `sw ${s === "left" ? "sw-series" : "sw-series-2"}` }), `${s === "left" ? "Left" : "Right"} knee (fitted path)`)),
    h("span", {}, h("i", { class: "dot" }), "Individual frames"));

  const grid5 = tr.grid;
  const rows = grid5.map((t, i) => [t, i]).filter(([t]) => t % 30 === 0);
  tableRoot.append(h("table", { class: "data-table" },
    h("thead", {}, h("tr", {}, h("th", { scope: "col" }, "Stroke phase"),
      ...sides.flatMap((s) => [h("th", { scope: "col" }, `${s === "left" ? "Left" : "Right"} x`), h("th", { scope: "col" }, `${s === "left" ? "Left" : "Right"} height`)]))),
    h("tbody", {}, rows.map(([t, i]) => h("tr", {}, h("td", {}, `${t}°${t === 0 ? " (TDC)" : t === 180 ? " (BDC)" : ""}`),
      ...sides.flatMap((s) => [h("td", {}, fmt(tr[s].x[i], fr.unit)), h("td", {}, fmt(tr[s].y[i], fr.unit))]))))));

  const at = (s, theta) => {
    const n = grid5.length;
    const f = ((theta % 360) + 360) % 360 / 5;
    const i0 = Math.floor(f) % n, i1 = (i0 + 1) % n, w = f - Math.floor(f);
    const a = [tr[s].x[i0], tr[s].y[i0]], b = [tr[s].x[i1], tr[s].y[i1]];
    if (a.includes(null) || b.includes(null)) return null;
    return [a[0] + (b[0] - a[0]) * w, a[1] + (b[1] - a[1]) * w];
  };
  return {
    setCursor(thL, thR) {
      const th = { left: thL, right: thR };
      let any = false;
      for (const s of sides) {
        const p = th[s] != null && Number.isFinite(th[s]) ? at(s, th[s]) : null;
        cdots[s].setAttribute("visibility", p ? "visible" : "hidden");
        if (p) { cdots[s].setAttribute("cx", X(p[0])); cdots[s].setAttribute("cy", Y(p[1])); any = true; }
      }
      cursor.setAttribute("visibility", any ? "visible" : "hidden");
    },
  };
}

// ---------------------------------------------------------------- compare
/** Rows for comparing two front-view fits: [label, earlier, this, change, verdict]. */
export function compareRows(d, other) {
  const a = d.frontal || {}, b = other.frontal || {};
  const unit = unitOf(a);
  const get = (fr, path) => path.split(".").reduce((o, k) => (o == null ? o : o[k]), fr);
  // better: "zero" = closer to zero is better; "low" = lower is better; null = context only
  const spec = [
    ["Left − right knee travel", "symmetry.excursion_diff", unit, "zero"],
    ["Left − right in/out at TDC", "symmetry.tdc_diff", unit, "zero"],
    ["Left − right in/out at BDC", "symmetry.bdc_diff", unit, "zero"],
    ["Left knee travel", "legs.left.excursion", unit, null],
    ["Right knee travel", "legs.right.excursion", unit, null],
    ["Left peak inward drift (power)", "legs.left.power_medial_max", unit, null],
    ["Right peak inward drift (power)", "legs.right.power_medial_max", unit, null],
    ["Pelvic rock", "pelvis.rock_deg", "°", "low"],
    ["Average pelvic tilt", "pelvis.tilt_deg", "°", "zero"],
    ["Hip sway", "sway.hip", unit, null],
  ];
  return spec.map(([label, path, u, better]) => {
    const va = get(a, path), vb = get(b, path);
    if (!Number.isFinite(va) || !Number.isFinite(vb)) return null;
    let verdict = "";
    const tol = u === "°" ? 0.5 : 2;
    if (better === "zero") verdict = Math.abs(va) < Math.abs(vb) - tol ? "good" : Math.abs(va) > Math.abs(vb) + tol ? "bad" : "";
    if (better === "low") verdict = va < vb - tol ? "good" : va > vb + tol ? "bad" : "";
    const delta = va - vb;
    const dtxt = u === "°" ? `${delta > 0 ? "+" : ""}${delta.toFixed(1)}°` : `${delta > 0 ? "+" : ""}${delta.toFixed(0)} ${u === "mm" ? "mm" : "%"}`;
    return [label, fmt(vb, u, true), fmt(va, u, true), dtxt, verdict];
  }).filter(Boolean);
}
