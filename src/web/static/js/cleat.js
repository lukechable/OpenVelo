// Cleat fore-aft / pedal-spindle search (src/cleat.py), shown in the Pedalling card.
// Tolerant of fits saved before it existed (biomech.cleat absent) and of photos.
import { h, icon, mm } from "./util.js";

const fin = (v) => v != null && Number.isFinite(v);
const pc = (v) => `${Math.round(100 * v)}%`;

/** The "knee vs pedal spindle" value to show: against the found spindle when accepted, else the ball of the foot. */
export function kopsValue(b) {
  const c = b?.cleat;
  if (c?.accepted && fin(c.kops_mm)) return { mm: c.kops_mm, found: true };
  return { mm: b?.kops_mm, found: false };
}

const found = (c) => !!(c?.accepted && fin(c.a));

/** Readout tile for the Pedalling card ([] for fits without a cleat result). kv is the card's readout builder. */
export function cleatTile(b, kv) {
  const c = b?.cleat;
  if (!c) return [];
  const ok = found(c);
  return [kv("Pedal spindle (cleat)", ok ? `${pc(c.a)} heel→toe` : "–",
    ok ? (fin(c.offset_mm) ? `${mm(c.offset_mm, true)} vs ball of foot` : `${c.confidence} confidence`) : "Not located on this clip",
    "readout-label-wrap")];
}

/** Full-width caption + explainer for the Pedalling card ([] for fits without a cleat result). */
export function cleatNotes(b) {
  const c = b?.cleat;
  if (!c) return [];
  const ok = found(c);
  const range = ok && c.a_ci ? ` (95% range ${pc(c.a_ci[0])}–${pc(c.a_ci[1])})` : "";
  const line = ok
    ? `Pedal spindle: about ${pc(c.a)} of the way from heel to toe of the shoe${range}, ${c.confidence} confidence. Informational, not graded.`
    : `Pedal spindle: ${c.reason || "not located on this clip."} Informational, not graded.`;
  return [
    h("p", { class: "t-caption", style: "grid-column: 1 / -1", dataset: { cleat: ok ? "found" : "not-found" } }, line),
    h("details", { class: "extended-help", style: "grid-column: 1 / -1" },
      h("summary", {}, icon("chevron-right"), "Cleat position: what this means"),
      h("p", {}, c.interpretation || ""),
      h("p", {}, "How it works: the pedal spindle is the one point fixed in the shoe that moves on a true circle around the bottom bracket. OpenVelo tries points along and just below the heel–toe line and keeps the one whose path is most circular, but only when the foot tracking is clean, the gain over the ball-of-foot guess is clear and the answer holds across strokes and small camera-angle errors.")),
  ];
}
