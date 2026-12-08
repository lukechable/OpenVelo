// "Check my flexibility": measured flexibility tests from one side-on photo each (src/flexibility.py).
// Reached from the intake's flexibility question and from the fit report. Nothing is stored until the
// rider uses the result: the values then travel with the fit (create_job / rescore), the photos never do.
import { h, icon, api } from "./util.js";

const LABEL = { limited: "Limited", average: "Average", flexible: "Flexible" };
const ORDER = ["limited", "average", "flexible"];

// Illustrations in the setup-figure style: muted strokes, the rider in text colour, accent for what's measured.
const KEA_SVG = `<svg viewBox="0 0 300 180" role="img" aria-labelledby="flex-kea-svg-t">
  <title id="flex-kea-svg-t">Lying on your back, one thigh held upright with both hands, knee straightened as far as it goes. Camera side-on at hip height.</title>
  <g fill="none" stroke="var(--color-text-muted)" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
    <line x1="8" y1="160" x2="292" y2="160" stroke="var(--color-border-strong)"/>
    <path d="M150 68 L150 10" stroke="var(--color-accent-text)" stroke-dasharray="4 5" stroke-width="1.5"/>
    <path d="M150 40 A28 28 0 0 1 172 47" stroke="var(--color-accent-text)" stroke-width="2"/>
    <path d="M128 148 A22 22 0 0 1 150 126" stroke="var(--color-text-secondary)" stroke-width="1.5"/>
    <g stroke="var(--color-text)" stroke-width="3">
      <circle cx="34" cy="142" r="10"/>
      <path d="M46 146 L150 148 L272 150"/>
      <path d="M150 148 L150 68 L196 26"/>
      <path d="M66 146 L112 112 L146 98"/>
    </g>
  </g>
  <g fill="var(--color-text-secondary)" font-family="var(--font-sans)" font-size="12">
    <text x="178" y="40">deficit</text>
    <text x="150" y="176" text-anchor="middle">hip 90°</text>
  </g>
</svg>`;

const TOE_SVG = `<svg viewBox="0 0 300 180" role="img" aria-labelledby="flex-toe-svg-t">
  <title id="flex-toe-svg-t">Standing side-on, knees straight, bending forward with arms and fingers hanging straight down toward the toes.</title>
  <g fill="none" stroke="var(--color-text-muted)" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
    <line x1="8" y1="164" x2="292" y2="164" stroke="var(--color-border-strong)"/>
    <path d="M196 148 L196 164" stroke="var(--color-accent-text)" stroke-width="2"/>
    <path d="M191 148 L201 148 M191 164 L201 164" stroke="var(--color-accent-text)" stroke-width="2"/>
    <g stroke="var(--color-text)" stroke-width="3">
      <path d="M140 164 L170 164"/>
      <path d="M146 162 L146 94"/>
      <path d="M146 94 L200 120"/>
      <circle cx="210" cy="132" r="10"/>
      <path d="M192 116 L194 132 L196 148"/>
    </g>
  </g>
  <g fill="var(--color-text-secondary)" font-family="var(--font-sans)" font-size="12">
    <text x="206" y="160">fingertips to floor</text>
    <text x="136" y="90" text-anchor="end">knees straight</text>
  </g>
</svg>`;

const STYLE = `
.flex-tests { display: grid; gap: var(--s-4); grid-template-columns: repeat(auto-fit, minmax(min(100%, 280px), 1fr)); }
.flex-test { border: 1px solid var(--color-border); border-radius: var(--r-sm, 10px); padding: var(--s-4); display: flex; flex-direction: column; gap: var(--s-3); min-width: 0; }
.flex-test figure svg { width: 100%; height: auto; max-height: 170px; }
.flex-test h3 { margin: 0; }
.flex-test ol { margin: 0; padding-left: 1.2em; font-size: 0.875rem; color: var(--color-text-secondary); display: grid; gap: 4px; }
.flex-test .flex-upload { align-self: flex-start; cursor: pointer; }
.flex-test .flex-upload { position: relative; }
.flex-test .flex-upload:has(input:focus-visible) { outline: 2px solid var(--color-focus); outline-offset: 2px; }
.flex-result { display: grid; gap: var(--s-2); }
.flex-result img { width: 100%; border-radius: var(--r-xs, 6px); background: #0c0d10; }
.flex-result ul { margin: 0; padding: 0; list-style: none; display: grid; gap: 4px; font-size: 0.8125rem; }
.flex-result li { display: flex; gap: 6px; align-items: flex-start; color: var(--color-text-secondary); }
.flex-result li .icon { flex: none; margin-top: 2px; color: var(--color-watch); }
.flex-values { font-size: 0.875rem; display: flex; flex-wrap: wrap; gap: var(--s-2) var(--s-4); align-items: center; }
.flex-schober { margin-top: var(--s-4); border: 1px solid var(--color-border); border-radius: var(--r-sm, 10px); padding: var(--s-3) var(--s-4); }
.flex-schober summary { cursor: pointer; font-weight: 550; }
.flex-schober .field { margin-top: var(--s-3); max-width: 220px; }
.flex-summary { margin-top: var(--s-4); padding: var(--s-3) var(--s-4); border-radius: var(--r-sm, 10px); background: var(--color-accent-soft); }
.flex-line { margin-top: var(--s-2); display: flex; flex-wrap: wrap; gap: 4px 8px; align-items: baseline; }
`;

function ensureStyle() {
  if (document.getElementById("flextest-style")) return;
  document.head.append(h("style", { id: "flextest-style" }, STYLE));
}

/**
 * Mirror of flexibility.resolve() for the live preview (the server recomputes it on save).
 * Knee extension > toe touch > self-report; a Schober increase under 5 cm moves one step toward limited.
 */
export function resolveFlex(cfg, selfReport, tests = {}) {
  const t = cfg || {};
  const kea = tests.kea, toe = tests.toe_touch, sch = tests.schober_cm;
  const flat = (v) => v == null || v <= t.kea.flat_max_deg;
  const keaOk = kea && kea.deficit_deg != null && kea.hip_flexion_deg != null && Math.abs(kea.hip_flexion_deg - 90) <= t.kea.hip_tolerance_deg
    && flat(kea.trunk_deg) && flat(kea.other_thigh_deg);
  const toeOk = toe && toe.ftf_cm != null && toe.knee_angle_deg != null && toe.knee_angle_deg >= t.toe_touch.knee_min_deg
    && (toe.hip_flexion_deg == null || toe.hip_flexion_deg >= t.toe_touch.min_hip_flexion_deg);
  const parts = [];
  let category = LABEL[selfReport] ? selfReport : "average";
  let basis = null;
  if (keaOk) {
    const d = kea.deficit_deg;
    category = d > t.kea.limited_above_deg ? "limited" : d <= t.kea.flexible_at_most_deg ? "flexible" : "average";
    basis = "kea";
    parts.push(`knee extension deficit ${Math.round(d)}°`);
  } else if (toeOk) {
    const v = toe.ftf_cm;
    category = v > t.toe_touch.limited_above_cm ? "limited" : v <= t.toe_touch.flexible_at_most_cm ? "flexible" : "average";
    basis = "toe_touch";
    parts.push(v > 0.5 ? `fingertips ${Math.round(v)} cm above the floor` : v < -0.5 ? `reach ${Math.round(-v)} cm past the floor` : "fingertips reach the floor");
  }
  let adjusted = false;
  if (sch != null) {
    if (sch < t.schober.normal_min_cm) {
      const next = ORDER[Math.max(0, ORDER.indexOf(category) - 1)];
      adjusted = next !== category;
      category = next;
    }
    parts.push(`lumbar flexion +${sch.toFixed(1)} cm (modified Schober)`);
  }
  return { category, basis, adjusted, source: basis || adjusted ? "measured" : "self", summary: parts.join("; ") };
}

/** "Limited (measured: knee extension deficit 32°)" from a rider (or intake answers). */
export function flexText(flexibility, rec) {
  const cat = rec?.category || flexibility || "average";
  const label = LABEL[cat] || "Average";
  if (rec?.source === "measured" && rec.summary) return `${label} (measured: ${rec.summary})`;
  if (rec?.summary) return `${label} (self-reported; ${rec.summary})`;
  return `${label} (self-reported)`;
}

const keep = (r, keys) => Object.fromEntries(keys.filter((k) => r?.[k] != null).map((k) => [k, r[k]]));

/**
 * Open the flexibility-test dialog.
 * onApply(payload, preview): payload = { self_report, tests } (values only, what the server validates).
 * onClear(): optional, offered when a measured result already exists.
 */
export function openFlexTest({ config, height = null, selfReport = "average", initial = null, onApply, onClear = null }) {
  ensureStyle();
  const cfg = config.flex_tests;
  const state = {
    kea: initial?.kea ? keep(initial.kea, ["deficit_deg", "hip_flexion_deg", "knee_angle_deg", "trunk_deg", "other_thigh_deg", "side"]) : null,
    toe_touch: initial?.toe_touch ? keep(initial.toe_touch, ["ftf_cm", "ftf_pct_height", "hip_flexion_deg", "knee_angle_deg", "height_assumed"]) : null,
    schober_cm: Number.isFinite(initial?.schober_cm) ? initial.schober_cm : null,
  };
  const busy = { kea: false, toe_touch: false };
  const summary = h("div", { class: "flex-summary", "aria-live": "polite" });
  const useBtn = h("button", { class: "btn btn-primary", type: "button", id: "btn-flex-use" }, icon("check"), "Use this result");

  const tests = () => {
    const t = {};
    if (state.kea) t.kea = state.kea;
    if (state.toe_touch) t.toe_touch = state.toe_touch;
    if (state.schober_cm != null) t.schober_cm = state.schober_cm;
    return t;
  };
  const refresh = () => {
    const t = tests();
    const p = resolveFlex(cfg, selfReport, t);
    const any = Object.keys(t).length > 0;
    useBtn.disabled = !any || busy.kea || busy.toe_touch || !schErr.hidden;
    summary.replaceChildren(
      h("p", { class: "t-h3", style: "margin:0" }, `Your flexibility: ${LABEL[p.category]}`),
      h("p", { class: "t-small t-secondary", style: "margin:4px 0 0" }, !any
        ? "Take one or both photo tests. Your answer in the chat is used until you do."
        : p.source === "measured"
          ? `Measured: ${p.summary}. ${p.basis === "kea" ? "The knee extension test decides the category (hamstring length predicts saddle height and bar drop)." : p.basis === "toe_touch" ? "From the toe touch (take the knee extension test too: it decides when both are done)." : "Your self-report, moved one step toward limited by the Schober result."}`
          : `No valid photo test yet, so your self-report (${LABEL[selfReport] || "Average"}) still decides.${p.summary ? ` Noted: ${p.summary}.` : ""}`));
  };

  function testCard(key, title, what, svgMarkup, steps) {
    const result = h("div", { class: "flex-result", "aria-live": "polite" });
    const input = h("input", { class: "sr-only", type: "file", accept: "image/jpeg,image/png,image/webp", "aria-label": `Photo of the ${title.toLowerCase()}` });
    const btn = h("label", { class: "btn btn-secondary btn-sm flex-upload" }, icon("upload", "icon icon-sm"), h("span", {}, "Upload photo"), input);
    const fig = h("figure", { style: "margin:0" });
    fig.innerHTML = svgMarkup; // static markup
    const showSaved = () => {
      const r = state[key];
      if (!r) return result.replaceChildren();
      result.replaceChildren(values(key, r), h("p", { class: "t-caption" }, "Saved result. Upload a new photo to measure again."));
      btn.querySelector("span").textContent = "Measure again";
    };
    input.addEventListener("change", async () => {
      const file = input.files[0];
      if (!file) return;
      busy[key] = true;
      refresh();
      result.replaceChildren(h("p", { class: "t-small t-secondary" }, icon("loader-circle", "icon icon-sm"), " Finding your joints…"));
      const form = new FormData();
      form.append("file", file);
      form.append("test", key);
      if (height) form.append("height_cm", String(height));
      try {
        const r = await api("/api/flexibility", { method: "POST", body: form });
        // Only a graded photo replaces the test's result: a failed retake keeps the earlier one
        const had = !!state[key];
        if (r.category) {
          state[key] = key === "kea"
            ? keep(r, ["deficit_deg", "hip_flexion_deg", "knee_angle_deg", "trunk_deg", "other_thigh_deg", "side"])
            : keep(r, ["ftf_cm", "ftf_pct_height", "hip_flexion_deg", "knee_angle_deg", "height_assumed"]);
        }
        result.replaceChildren(
          r.image ? h("img", { src: r.image, alt: `Your ${title.toLowerCase()} photo, annotated` }) : "",
          values(key, r),
          r.warnings?.length ? h("ul", {}, r.warnings.map((w) => h("li", {}, icon("triangle-alert", "icon icon-sm"), w))) : "",
          r.category ? "" : h("p", { class: "field-error" }, icon("triangle-alert", "icon icon-sm"), `This photo isn't a valid test, so it isn't used${had ? " (your earlier result is kept)" : ""}. Fix the points above and try again.`));
        btn.querySelector("span").textContent = "Measure again";
      } catch (err) {
        result.replaceChildren(h("p", { class: "field-error", role: "alert" }, icon("triangle-alert", "icon icon-sm"),
          state[key] ? `${err.message} Your earlier result is kept.` : err.message));
      } finally {
        busy[key] = false;
        input.value = "";
        refresh();
      }
    });
    showSaved();
    return h("section", { class: "flex-test", dataset: { test: key }, "aria-labelledby": `flex-${key}-title` },
      fig,
      h("h3", { class: "t-h3", id: `flex-${key}-title` }, title),
      h("p", { class: "t-caption", style: "margin:0" }, what),
      h("ol", {}, steps.map((s) => h("li", {}, s))),
      btn, result);
  }

  function values(key, r) {
    // The endpoint sends its category (null = not a valid test); saved values are graded here
    const alone = resolveFlex(cfg, "average", { [key]: r });
    const cat = "category" in r ? r.category : alone.basis ? alone.category : null;
    const badge = cat ? h("span", { class: `badge ${cat === "limited" ? "badge-fix" : "badge-ok"}` }, LABEL[cat]) : h("span", { class: "badge badge-watch" }, "Not graded");
    if (key === "kea") {
      return h("div", { class: "flex-values" },
        h("span", {}, h("strong", {}, `${Math.round(r.deficit_deg)}°`), " short of straight"),
        r.hip_flexion_deg != null ? h("span", { class: "t-secondary" }, `hip at ${Math.round(r.hip_flexion_deg)}°`) : "", badge);
    }
    const v = r.ftf_cm;
    return h("div", { class: "flex-values" },
      h("span", {}, h("strong", {}, v > 0.5 ? `${Math.round(v)} cm` : v < -0.5 ? `${Math.round(-v)} cm` : "0 cm"), v > 0.5 ? " above the floor" : v < -0.5 ? " past the floor" : " at the floor"),
      r.hip_flexion_deg != null ? h("span", { class: "t-secondary" }, `hip flexion ${Math.round(r.hip_flexion_deg)}°`) : "", badge);
  }

  const k = cfg.kea, tt = cfg.toe_touch, sc = cfg.schober;
  const schInput = h("input", { class: "input", type: "number", id: "flex-schober", min: "0", max: String(sc.max_cm), step: "0.5", inputmode: "decimal", value: state.schober_cm ?? "", "aria-describedby": "flex-schober-hint" });
  const schErr = h("p", { class: "field-error", hidden: true, role: "alert" });
  schInput.addEventListener("input", () => {
    const raw = schInput.value.trim();
    const v = raw === "" ? null : Number(raw);
    let err = "";
    if (v != null && (!Number.isFinite(v) || v < 0)) err = "Enter the increase in cm, 0 or more.";
    else if (v != null && v > sc.max_cm) err = `That looks like the whole stretched distance. Enter the increase: the distance when bent minus 15 cm (usually 4 to 9 cm).`;
    schErr.hidden = !err;
    schErr.textContent = err;
    schInput.setAttribute("aria-invalid", String(!!err));
    state.schober_cm = err ? null : v;
    refresh();
  });

  const dlg = h("dialog", { class: "dialog-lg", id: "dlg-flex", "aria-labelledby": "flex-title" },
    h("div", { class: "dialog-inner" },
      h("div", { class: "dialog-head" },
        h("div", {},
          h("h2", { class: "t-h2", id: "flex-title" }, "Check my flexibility"),
          h("p", { class: "t-small t-muted" }, "Two quick photo tests: do one or both. Ask someone to take the photo side-on, level with you, whole body in frame. Photos are measured on this computer and never saved.")),
        h("button", { class: "icon-btn", type: "button", "aria-label": "Close", onclick: () => dlg.close() }, icon("x"))),
      h("div", { class: "dialog-body" },
        h("div", { class: "flex-tests" },
          testCard("kea", "Knee extension test", "Hamstring length. Decides your category when you take it.", KEA_SVG, [
            "Lie on your back on the floor, the other leg flat.",
            "Pull one thigh up until it points straight at the ceiling (hip at 90°). Hold it there with both hands behind the knee.",
            "Straighten that knee as far as you can without letting the thigh move. Foot relaxed.",
            "Hold it while the photo is taken from your side, camera at hip height.",
            `More than ${k.limited_above_deg}° short of straight reads as limited, ${k.flexible_at_most_deg}° or less as flexible.`,
          ]),
          testCard("toe_touch", "Toe touch", "Hamstrings and lower back together.", TOE_SVG, [
            "Stand side-on to the camera, barefoot, feet together.",
            "Keep your knees straight and bend forward as far as you can, arms and fingers hanging straight down.",
            "Hold the lowest point while the photo is taken. Feet and hands must be in frame.",
            `Fingertips more than ${tt.limited_above_cm} cm above the floor read as limited; palms flat (about ${-tt.flexible_at_most_cm} cm past the floor) as flexible.`,
          ])),
        h("details", { class: "flex-schober", open: state.schober_cm != null ? true : null },
          h("summary", {}, "Optional: modified Schober test (lower back, needs a helper and a tape measure)"),
          h("ol", { class: "t-small t-secondary", style: "margin: var(--s-3) 0 0; padding-left: 1.2em; display: grid; gap: 4px" },
            h("li", {}, "Stand upright, barefoot. Your helper finds the dimples at the base of your back (the lumbosacral junction, level with them)."),
            h("li", {}, "They mark the skin 5 cm below that point and 10 cm above it: 15 cm apart."),
            h("li", {}, "Bend forward as far as you can, knees straight. They measure between the marks again."),
            h("li", {}, "Enter the increase: the bent distance minus 15 cm.")),
          h("div", { class: "field" },
            h("label", { class: "field-label", for: "flex-schober" }, "Increase between the marks (cm)"),
            schInput,
            h("p", { class: "field-hint", id: "flex-schober-hint" }, `${sc.normal_min_cm} cm or more is the usual sign of normal lumbar flexion (Macrae & Wright 1969). Less moves your result one step toward limited; more never raises it.`),
            schErr)),
        summary),
      h("div", { class: "dialog-foot" },
        onClear ? h("button", { class: "btn btn-ghost", type: "button", style: "margin-inline-end:auto", onclick: () => { dlg.close(); onClear(); } }, "Use my self-report instead") : "",
        h("button", { class: "btn btn-ghost", type: "button", onclick: () => dlg.close() }, "Cancel"),
        useBtn)));
  useBtn.addEventListener("click", () => {
    const t = tests();
    const preview = resolveFlex(cfg, selfReport, t);
    dlg.close();
    onApply?.({ self_report: LABEL[selfReport] ? selfReport : "average", tests: t }, preview);
  });
  dlg.addEventListener("close", () => dlg.remove());
  document.body.append(dlg);
  refresh();
  dlg.showModal();
  return dlg;
}

/** Fit-report line: "Flexibility: Limited (measured: …)" plus a button to (re)take the tests. */
export function flexLine(d, { editable, onOpen }) {
  ensureStyle();
  const rec = d.rider?.flexibility_test;
  return h("p", { class: "t-caption flex-line", id: "flex-line" },
    h("span", {}, `Flexibility: ${flexText(d.rider?.flexibility, rec)}`),
    editable ? h("button", { class: "link-btn", type: "button", id: "btn-flex-open", onclick: onOpen }, rec?.tests && Object.keys(rec.tests).length ? "Re-test flexibility" : "Check my flexibility") : "");
}
