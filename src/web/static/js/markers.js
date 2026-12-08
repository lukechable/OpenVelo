// Sticker calibration mode ("marker mode", src/markers.py): the wizard option and the
// "Marker calibration" report card. Fits saved without stickers have no `markers` key.
import { $, $$, h, icon, deg, store } from "./util.js";

const COLOURS = ["green", "orange", "pink", "auto"];
const HEX = { green: "#39ff6a", orange: "#ff8a1f", pink: "#ff3fb4", auto: "#39ff6a" };
const LANDMARK_LABEL = { hip: "Hip", knee: "Knee", ankle: "Ankle", shoulder: "Shoulder", elbow: "Elbow", foot: "Foot" };
const fin = (v) => v != null && Number.isFinite(v);
const signed = (v) => (fin(v) ? `${v > 0 ? "+" : v < 0 ? "−" : ""}${deg(Math.abs(v))}` : "–");

/**
 * Wire the "Use stickers" toggle and colour choice in the filming step.
 * Returns { value(): 'off'|'green'|'orange'|'pink'|'auto', setView(view) }.
 */
export function initMarkerChoice() {
  const wrap = $("#marker-choice");
  const on = $("#marker-on");
  const guide = $("#marker-guide");
  const fig = $("#marker-figure");
  const radios = $$('#marker-colours input[name="marker-colour"]');
  const saved = store.get("markers", "off");
  const colour = () => radios.find((r) => r.checked)?.value || "green";
  const paint = () => fig?.style.setProperty("--marker-colour", HEX[colour()] || HEX.green);
  if (COLOURS.includes(saved)) {
    on.checked = true;
    radios.forEach((r) => (r.checked = r.value === saved));
  }
  const sync = () => {
    guide.hidden = !on.checked;
    paint();
    store.set("markers", on.checked ? colour() : "off");
  };
  on.addEventListener("change", sync);
  radios.forEach((r) => r.addEventListener("change", sync));
  sync();
  return {
    value: () => (on.checked && !wrap.hidden ? colour() : "off"),
    setView(view) { wrap.hidden = view === "front"; }, // stickers feed the side-view angles only
  };
}

/** Accuracy-note sentence for fits graded from the stickers. */
export function markerAccuracyNote(d) {
  if (!d.markers?.used_as_primary) return "";
  return " Knee and hip angles here come from your stickers, which removes most of the tracker's joint-finding error. 2D video still differs from 3D capture by about 2° at the knee (Fonda 2014), and the hip sticker moves with the skin.";
}

/** Small tag for metric rows measured from the stickers. */
export function markerTag(det) {
  return det?.source === "markers" ? h("span", { class: "badge badge-ok marker-badge", title: "Measured from your markers" }, "Stickers") : "";
}

function coverageTiles(m) {
  const kv = (label, value, sub) => h("div", { class: "readout" },
    h("div", { class: "readout-label" }, label), h("div", { class: "readout-value" }, value), h("div", { class: "readout-sub" }, sub || ""));
  const order = ["hip", "knee", "ankle", "shoulder", "elbow", "foot"];
  const cov = m.coverage || {};
  return order.filter((lm) => (m.found || []).includes(lm) || ["hip", "knee", "ankle"].includes(lm))
    .map((lm) => kv(LANDMARK_LABEL[lm], fin(cov[lm]) ? `${Math.round(cov[lm] * 100)}%` : "–",
      (m.found || []).includes(lm) ? "of frames" : "not found"));
}

function compareTable(m) {
  const rows = Object.entries(m.metrics || {});
  if (!rows.length) return "";
  return h("div", { class: "table-scroll" },
    h("table", { class: "data-table marker-table" },
      h("caption", { class: "sr-only" }, "Sticker versus markerless angles"),
      h("thead", {}, h("tr", {}, h("th", { scope: "col" }, "Angle"), h("th", { scope: "col" }, "Stickers"),
        h("th", { scope: "col" }, "Markerless"), h("th", { scope: "col" }, "Offset"))),
      h("tbody", {}, rows.map(([, r]) => h("tr", { class: r.comparable === false ? "muted" : "" },
        h("td", {}, r.label, r.comparable === false ? " *" : ""), h("td", {}, deg(r.marker)),
        h("td", {}, deg(r.markerless)), h("td", {}, r.comparable === false ? "–" : signed(r.offset)))))));
}

/** Fill the "Marker calibration" card; hidden when the fit wasn't filmed in sticker mode. */
export function renderMarkers(card, d) {
  const m = d.markers;
  card.hidden = !m || d.mode !== "video" || !m.mode || m.mode === "off";
  if (card.hidden) return;
  const body = card.querySelector("[data-marker-body]");
  const primary = !!m.used_as_primary;
  card.querySelector("[data-marker-badge]").replaceChildren(primary
    ? h("span", { class: "badge badge-ok" }, icon("circle-check"), "Used for your fit")
    : h("span", { class: "badge badge-watch" }, icon("info"), "Not used"));
  const colour = m.colour_label
    ? h("p", { class: "t-small t-secondary" }, h("i", { class: "swatch", style: `--sw: ${m.colour_hex || HEX.green}` }),
      `${m.colour_label} stickers${fin(m.dot_px) ? `, about ${Math.round(m.dot_px)} px across` : ""}${m.mode === "auto" ? " (picked automatically)" : ""}`)
    : "";
  const status = primary
    ? h("p", { class: "marker-status ok" }, icon("circle-check"),
      "Knee extension, knee bend and the closed hip angle are measured from your markers and drive your targets, score and saddle advice. The markerless values are shown alongside.")
    : h("p", { class: "marker-status warn" }, icon("triangle-alert"),
      `${m.reason || "The stickers couldn't be used."} Your fit uses the markerless angles.`);
  const offsets = Object.values(m.metrics || {}).filter((r) => r.comparable !== false && fin(r.offset));
  const knee = m.metrics?.knee_ext;
  body.replaceChildren(
    status,
    colour,
    h("div", { class: "kv marker-kv" }, coverageTiles(m)),
    compareTable(m),
    knee && fin(knee.offset) ? h("p", { class: "t-small" },
      `Your calibration offset: the tracker reads your knee extension ${Math.abs(knee.offset).toFixed(1)}° ${knee.offset > 0 ? "lower" : "higher"} than your stickers do.`) : "",
    h("details", { class: "extended-help" },
      h("summary", {}, icon("chevron-right"), "How this works"),
      h("p", {}, "Each sticker is found by its colour in every frame, matched to the right joint using the pose tracker's estimate and its own motion, and then modelled through the pedal stroke exactly like the markerless angles (same crank angle, same stroke bootstrap)."),
      h("p", {}, `Stickers are used when the hip, knee and ankle stickers are all found in at least ${Math.round((m.thresholds?.coverage ?? 0.8) * 100)}% of frames and their model is sound. The offset (stickers − markerless) is specific to you, this camera position and this pose engine.`),
      h("p", {}, "Limits: the hip sticker over the greater trochanter slides with the skin as the thigh moves, so hip-based angles stay a few degrees uncertain; clothing, shoes or bike parts in the same colour can confuse detection; and it is still 2D video, so a camera that isn't square to the bike skews every angle."),
      offsets.length < Object.keys(m.metrics || {}).length ? h("p", {}, "* Ankle range uses the 5th-metatarsal sticker rather than the toe, so it isn't compared with the markerless value.") : ""));
}
