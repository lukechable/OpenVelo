// "More measurements": descriptive side-view metrics from src/extended.py.
// Every field is optional: older saved fits (and the bundled demo) predate them.
import { h, icon, deg, num0 } from "./util.js";

const fin = (v) => v != null && Number.isFinite(v);
const signed = (v, digits = 0) => (fin(v) ? `${v > 0 ? "+" : v < 0 ? "−" : ""}${deg(Math.abs(v), digits)}` : "–");
const ciText = (ci, unit = "°") => (ci ? `95% range ${ci[0].toFixed(1)} to ${ci[1].toFixed(1)}${unit}` : "");

/** Foot pitch in words: heel drop is + when the heel sits below the toe. */
function footPitch(hd) {
  if (!fin(hd)) return "";
  if (Math.abs(hd) < 2) return "foot level";
  return hd > 0 ? `heel down ${Math.round(hd)}°` : `toe down ${Math.round(-hd)}°`;
}

/** Ankle values from the stroke curves stored with every video fit (5° grid), for fits saved before extended metrics. */
function ankleFromCurves(d) {
  const c = d.stroke?.curves;
  if (!c?.theta || !c.ankle) return null;
  const at = (arr, deg) => {
    const i = c.theta.indexOf(deg);
    return i >= 0 && arr && fin(arr[i]) ? arr[i] : null;
  };
  const v = (arr, deg, sign = 1) => (at(arr, deg) == null ? null : { value: sign * at(arr, deg), ci: null });
  return {
    ankle_three: v(c.ankle, 90), ankle_bdc: v(c.ankle, 180),
    heel_drop_three: v(c.foot, 90, -1), heel_drop_bdc: v(c.foot, 180, -1),
  };
}

const DRIFT_LABEL = { knee_ext: "Knee extension", hip_closed: "Hip angle (closed)", torso: "Torso angle", back_roundness: "Back roundness" };

function driftList(drift) {
  if (!drift) return null;
  if (!drift.available) return h("p", { class: "t-small t-secondary" }, `Consistency over the clip: ${drift.reason || "not available."}`);
  const rows = Object.entries(drift.items || {}).map(([k, it]) => {
    const pp = it.unit === "pp";
    const fmt = (v) => (pp ? `${v.toFixed(1)}%` : deg(v));
    const change = fin(it.change) ? `${it.change > 0 ? "+" : it.change < 0 ? "−" : ""}${Math.abs(it.change).toFixed(1)}${pp ? " pts" : "°"}` : "–";
    const badge = it.flagged
      ? h("span", { class: "badge badge-watch" }, icon("info"), "Changed")
      : h("span", { class: "badge" }, icon("circle-check"), "Steady");
    return h("li", {}, badge,
      h("div", {},
        h("p", { class: "posture-check-title" }, DRIFT_LABEL[k] || k, h("span", { class: "num t-secondary" }, change)),
        h("p", { class: "t-small t-secondary" },
          fin(it.start) && fin(it.end) ? `${fmt(it.start)} → ${fmt(it.end)} over ${it.n} strokes` : "",
          it.ci ? `; ${ciText(it.ci, pp ? " pts" : "°")}` : "")));
  });
  if (!rows.length) return null;
  return h("div", {},
    h("p", { class: "t-small", style: "font-weight: 550; margin-bottom: var(--s-2)" }, `Consistency over the clip (${drift.strokes} strokes)`),
    h("ul", { class: "posture-checks extended-drift" }, rows));
}

/**
 * Fill the "More measurements" card. Hidden for photos; tolerant of missing fields.
 */
export function renderExtended(card, d) {
  const body = card.querySelector("[data-extended-body]");
  card.hidden = d.mode !== "video";
  if (card.hidden) return;
  const ext = d.extended || null;
  // Key absent: saved before these measurements. Key null: no pedal-stroke model this time.
  const legacy = !("extended" in d);
  const ankle = ext ? ext.ankle : ankleFromCurves(d);
  const kv = (label, value, sub) => h("div", { class: "readout" },
    h("div", { class: "readout-label" }, label), h("div", { class: "readout-value" }, value), h("div", { class: "readout-sub" }, sub || ""));

  const sm = ext?.smoothness;
  const cad = ext?.cadence;
  const why = ext?.unavailable || {};
  const tiles = [
    kv("Ankle at 3 o'clock", deg(ankle?.ankle_three?.value, 0), footPitch(ankle?.heel_drop_three?.value)),
    kv("Ankle at bottom", deg(ankle?.ankle_bdc?.value, 0), footPitch(ankle?.heel_drop_bdc?.value)),
  ];
  if (ext) {
    tiles.push(
      kv("Neck vs back", signed(ext.neck?.value), ext.neck ? (fin(ext.neck.line_deg) ? `ear line ${Math.round(ext.neck.line_deg)}° above level` : "") : "not tracked"),
      kv("Wrist bend", signed(ext.wrist?.value), ext.wrist ? "+ hand bent up" : "not measured"),
      kv("Cadence variation", cad ? `${cad.cv_pct.toFixed(1)}%` : "–", cad ? `${num0(cad.min_rpm)}–${num0(cad.max_rpm)} rpm by stroke` : ""),
      kv("Crank speed swing", sm?.reliable ? `${sm.uniformity_pct.toFixed(0)}%` : "–",
        sm?.reliable ? `slowest near ${Math.round(sm.dead_spot_at)}°` : "not resolvable here"));
  }
  const notes = [];
  if (!ext && legacy) notes.push("Analyse this video again to add neck, wrist, cadence and consistency measurements.");
  else if (!ext) notes.push("These need a modelled pedal stroke. Film with the near foot and pedal visible all the way round.");
  else {
    if (sm && !sm.reliable && sm.reason) notes.push(`Crank speed: ${sm.reason}`);
    if (why.wrist) notes.push(`Wrist: ${why.wrist}`);
    if (why.ankle) notes.push(`Ankle: ${why.ankle}`);
  }
  body.replaceChildren(
    h("div", { class: "kv" }, tiles),
    ext ? driftList(ext.drift) || "" : "",
    ...notes.map((n) => h("p", { class: "t-caption" }, n)),
    h("details", { class: "extended-help" },
      h("summary", {}, icon("chevron-right"), "What these mean"),
      h("p", {}, "Ankle: the angle between shin and foot (knee, ankle, toe). Heel down/toe down is the foot's tilt from level, heel to toe."),
      h("p", {}, "Neck vs back: how far the head is tipped up (+) or down (−) from the line of your back, hip to shoulder to ear. 0° means ear, shoulder and hip line up."),
      h("p", {}, "Wrist bend: forearm versus hand in the side view. It shows true wrist extension only with palms down (tops, aero extensions)."),
      h("p", {}, "Cadence variation: how much the time per pedal stroke varies. Crank speed swing: how much the crank slows and speeds up within each stroke, shown only when the foot tracking is clean enough."),
      h("p", {}, "Consistency: change from the first to the last strokes (robust trend with a 95% range). Flagged only when it is clearly beyond noise and over 3° (2 points of back roundness). A short clip mostly shows you settling in; film the end of a long interval to see fatigue.")),
    h("p", { class: "t-caption" }, "Informational: none of these has an established target for 2D video, so they don't change your fit or posture score."));
}
