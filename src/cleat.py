"""
OpenVelo cleat fore-aft estimate: a pedal-spindle search from the foot landmarks.

Why
---
The crank model (src/kinematics.py) assumes the pedal spindle sits under the
ball of the foot, ``ball = heel + 0.72 (toe - heel)``. The spindle is in fact
wherever the cleat puts it. It is the one point fixed in the shoe that moves on
a true circle around the bottom bracket: any other shoe point adds the foot's
rotation (ankling) to the crank circle, so its path is a distorted circle.

Method
------
Foot frame per video frame (image coordinates, y down)::

    v = toe - heel,  L = |v|,  u = v / L
    n = fwd * (-u_y, u_x)        # unit normal toward the sole / pedal
    P(a, b) = heel + a * v + b * L * n

``fwd`` is +1 for a rider facing right, -1 facing left (after the crank-phase
facing correction). With the foot level and facing right, u = (1, 0) and
n = (0, 1), straight down the image; facing left, u = (-1, 0) and again
n = (0, 1). n turns with the foot, so it always points out of the sole.

For every candidate (a, b) on a grid (a 0.40-0.90 in 0.05 steps, b 0-0.15 in
0.025 steps), then a finer local grid (0.01 / 0.005), the path P(a, b) gets a
robust circle fit (``kinematics.fit_circle_robust``) and the score

    score = rms_t / r  +  RADIUS_WEIGHT * max(0, |r s - crank| / crank - RADIUS_TOL)

where rms_t is the root-mean-square geometric residual with each frame's
squared residual capped at (3 sigma0)^2, sigma0 being the robust (MAD) residual
scale of the default (0.72, 0) path. A common cap keeps the comparison fair
across candidates and stops a few mis-tracked frames from steering it. The
radius term is used only when the millimetre scale ``s`` comes from rider
height or inseam: a scale taken from the crank circle itself would make it
circular. It is a tie-breaker (crank length is known to the millimetre, but
body-proportion scales are good to roughly 5 %), so it has a 5 % dead-zone and
a small weight.

Uncertainty (``a_ci``) combines two things:
  * strokes: whole pedal strokes are resampled with replacement (B = 40) and a
    is re-optimised at b* (coarse scan in 0.05 steps + parabolic refinement);
  * camera angle: the search is repeated with the foot's horizontal coordinates
    stretched and squashed by 3 % about the crank centre (a camera about 14 deg
    off square). A slightly oblique camera turns the crank circle into an
    ellipse, and an off-spindle point with once-per-revolution ankling also
    traces an ellipse, so the two can trade off. The ellipse normalisation used
    for crank speed (src/extended.py) is deliberately *not* applied per
    candidate: it would absorb the very distortion that locates the spindle.
``a_ci`` spans the bootstrap 95 % range and both camera-angle answers.

Identifiability, and why most phone clips are rejected
------------------------------------------------------
A shoe point that is off the spindle by a distance D swings around it as the
foot pitches. If the foot angle never changed, every candidate would trace the
same circle (only shifted), so the spindle could not be found at all. The
signal is D times the foot's angular excursion: with 20 deg of ankling and a
candidate 10 % of foot length off, the distortion is about 1.7 % of foot
length (under 2 px on a 100 px shoe). Foot keypoints are MediaPipe's least
accurate points (Bini et al., Sport Sci Health 2023), and their errors depend
on crank angle (the heel is hidden behind the crank and chainstay for part of
the stroke), which a stroke bootstrap cannot see. Keypoint noise also biases
the search: a point's jitter is (1-a)^2 var(heel) + a^2 var(toe), so the
noisier landmark pushes a toward the other one. On the bundled clips the
residuals are 10-16 % of the crank radius and the best-fitting "spindle" sits
at a = 0.85-0.90 (on tes1 and testvideo1 the residual falls steadily toward
the toe, i.e. the heel is the noisier point); testvideo2 fails the foot-length
gate. The gates reject all four.

Gates (heuristics, tuned on synthetic riders and the bundled clips)
------------------------------------------------------------------
Data gates (search not attempted):
  * fps >= 24 (MIN_FPS): below that a 90 rpm stroke has < 16 frames and
    keypoint lag on the shoe dominates.
  * >= 8 whole strokes (MIN_STROKES); heel + toe tracked in >= 70 % of frames
    (MIN_FOOT_COVERAGE).
  * Foot length stable: robust CV of |toe - heel| <= 10 % (MAX_FOOT_CV). A shoe
    does not change length; bigger swings mean the heel or toe point slides.
  * Foot pitch range >= 10 deg (MIN_PITCH_RANGE): without ankling the spindle
    is not identifiable.
  * Camera side-on: shoulder overlap <= 0.35 (MAX_SIDE_OVERLAP, the engine's
    own side-on check) when the caller provides it.
Result gates (search runs; nothing is published unless all pass):
  * pedal path not clearly oval: default-path ellipse axis ratio >= 0.90;
  * best normalised residual <= 0.05 (MAX_RESIDUAL; synthetic riders with
    3 px of foot jitter on a 60 px crank sit at 0.025, the bundled clips at
    0.10-0.16);
  * improvement over the default (0.72, 0) >= 15 % (MIN_IMPROVEMENT);
  * a* not on the edge of the search range;
  * a_ci no wider than 0.12 (MAX_CI_WIDTH, +/-6 % of foot length).

Nothing here changes a graded metric. When accepted, the "knee vs pedal
spindle at 3 o'clock" reference is recomputed against the found spindle
(still reference only). The crank angle keeps using the 0.72 ball point: the
spindle and the ball are a fixed distance apart in the shoe, so their crank
angles differ only by an ankling-driven wobble (up to ~3 deg on a synthetic
rider with the spindle at 0.62/0.08). Re-modelling with the true spindle's
angle changed knee extension, knee bend and closed hip by under 0.02 deg and
the knee scatter by under 1 %, so it is not a measurable improvement.
"""
import numpy as np

from src import kinematics as kin

VERSION = 1

DEFAULT_A, DEFAULT_B = kin.BALL_OF_FOOT, 0.0
A_RANGE = (0.40, 0.90)
B_RANGE = (0.0, 0.15)
COARSE_DA, COARSE_DB = 0.05, 0.025
FINE_DA, FINE_DB = 0.01, 0.005
TRUNC_SIGMA = 3.0             # residual cap, in robust SDs of the default path
RADIUS_WEIGHT = 0.1           # weight of the crank-length term (tie-breaker)
RADIUS_TOL = 0.05             # dead-zone: body-proportion scales are good to ~5 %
BOOT_B = 40
CAMERA_STRETCH = 0.03         # +/- horizontal stretch for the camera-angle sensitivity

# Gates (heuristics; see the module docstring and README)
MIN_FPS = 24.0
MIN_STROKES = 8
MIN_FOOT_COVERAGE = 0.70
MAX_FOOT_CV = 0.10
MIN_PITCH_RANGE = 10.0
MAX_SIDE_OVERLAP = 0.35
MIN_AXIS_RATIO = 0.90
MAX_RESIDUAL = 0.05
MIN_IMPROVEMENT = 0.15
MAX_CI_WIDTH = 0.12
HIGH_CI_WIDTH = 0.08          # 'high' confidence: a_ci this narrow and >= 2x the minimum improvement

# Interpretation bands along the heel -> toe line (fractions; descriptive only)
BALL_BAND = (0.67, 0.77)      # around the traditional ball-of-foot estimate (0.72)
MIDFOOT_MAX = 0.60            # at or behind this: mid-foot / arch region

CONTEXT = ("The traditional convention puts the pedal spindle under the ball of the foot (OpenVelo assumes "
           f"{100 * DEFAULT_A:.0f}% of the way from heel to toe). In Paton 2009, moving the cleat from riders' "
           "preferred position to under the arch lowered steady-state oxygen use by 2.4% at 60% of peak power, "
           "with no clear change in 30-minute time-trial power. OpenVelo's wording bands (ball of foot about "
           "67-77%, mid-foot 60% or less) are descriptive, not published cut-offs. Informational only, never "
           "graded: the foot points are the least accurate pose keypoints (Bini 2023).")


def _f(v, nd=3):
    if v is None:
        return None
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return round(v, nd) if np.isfinite(v) else None


# --------------------------------------------------------------------------- #
# Geometry
# --------------------------------------------------------------------------- #
def foot_frame(heel, toe, fwd):
    """(v, L, n): heel->toe vector (N,2), its length (N,), unit normal toward the sole (N,2)."""
    heel, toe = np.asarray(heel, float), np.asarray(toe, float)
    v = toe - heel
    L = np.linalg.norm(v, axis=1)
    with np.errstate(invalid='ignore', divide='ignore'):
        u = v / L[:, None]
    n = fwd * np.column_stack([-u[:, 1], u[:, 0]])
    return v, L, n


def spindle_point(heel, toe, fwd, a, b):
    """Candidate pedal-spindle point P(a, b) = heel + a (toe - heel) + b |toe - heel| n, per frame."""
    v, L, n = foot_frame(heel, toe, fwd)
    return np.asarray(heel, float) + a * v + (b * L)[:, None] * n


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #
class _Scorer:
    """Scores candidates on a fixed frame subset with a common residual cap."""

    def __init__(self, heel, toe, fwd, rows, mm_per_px=None, crank_mm=None):
        self.mm_per_px, self.crank_mm = mm_per_px, crank_mm
        self.heel = np.asarray(heel, float)[rows]
        self.v, self.L, self.n = foot_frame(self.heel, np.asarray(toe, float)[rows], fwd)
        self.cap = None
        base = self._fit(DEFAULT_A, DEFAULT_B)
        if base is not None:
            res = base[1]
            s0 = 1.4826 * np.median(np.abs(res - np.median(res)))
            self.cap = TRUNC_SIGMA * max(s0, 1e-6)

    def points(self, a, b):
        return self.heel + a * self.v + (b * self.L)[:, None] * self.n

    def _fit(self, a, b, rows=None):
        pts = self.points(a, b)
        if rows is not None:
            pts = pts[rows]
        pts = pts[np.all(np.isfinite(pts), axis=1)]    # e.g. heel == toe on a degenerate frame
        c = kin.fit_circle_robust(pts, iters=10)
        if c is None or not c['r'] > 0:
            return None
        res = np.hypot(pts[:, 0] - c['cx'], pts[:, 1] - c['cy']) - c['r']
        return c, res

    def score(self, a, b, rows=None):
        """(score, normalised residual, circle) or None."""
        out = self._fit(a, b, rows)
        if out is None:
            return None
        c, res = out
        cap = self.cap if self.cap is not None else np.inf
        rms = float(np.sqrt(np.mean(np.minimum(res ** 2, cap ** 2))))
        resid = rms / c['r']
        pen = 0.0
        if self.mm_per_px and self.crank_mm:
            rel = abs(c['r'] * self.mm_per_px - self.crank_mm) / self.crank_mm
            pen = RADIUS_WEIGHT * max(0.0, rel - RADIUS_TOL)
        return resid + pen, resid, c


def _grid(lo, hi, step):
    return np.round(np.arange(lo, hi + step / 2, step), 4)


def _search(scorer, rows=None):
    """Coarse grid then a finer local grid. Returns (a, b, score, resid, circle) or None."""
    best = None
    for a in _grid(*A_RANGE, COARSE_DA):
        for b in _grid(*B_RANGE, COARSE_DB):
            s = scorer.score(a, b, rows)
            if s and (best is None or s[0] < best[2]):
                best = (float(a), float(b), *s)
    if best is None:
        return None
    a0, b0 = best[0], best[1]
    for a in _grid(max(A_RANGE[0], a0 - COARSE_DA), min(A_RANGE[1], a0 + COARSE_DA), FINE_DA):
        for b in _grid(max(B_RANGE[0], b0 - COARSE_DB), min(B_RANGE[1], b0 + COARSE_DB), FINE_DB):
            s = scorer.score(a, b, rows)
            if s and s[0] < best[2]:
                best = (float(a), float(b), *s)
    return best


def _profile_min(scorer, b, rows):
    """a minimising the score at fixed b: coarse scan plus a parabolic refinement."""
    grid = _grid(*A_RANGE, COARSE_DA)
    vals = []
    for a in grid:
        s = scorer.score(a, b, rows)
        vals.append(s[0] if s else np.inf)
    vals = np.asarray(vals)
    if not np.isfinite(vals).any():
        return None
    i = int(np.argmin(vals))
    if 0 < i < len(grid) - 1 and np.all(np.isfinite(vals[i - 1:i + 2])):
        y0, y1, y2 = vals[i - 1:i + 2]
        den = y0 - 2 * y1 + y2
        if den > 0:
            return float(np.clip(grid[i] + 0.5 * COARSE_DA * (y0 - y2) / den, *A_RANGE))
    return float(grid[i])


def _bootstrap_a(scorer, b, stroke_rows, B=BOOT_B, seed=13):
    ids = list(stroke_rows)
    if len(ids) < 4:
        return None
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(B):
        pick = rng.choice(len(ids), size=len(ids), replace=True)
        rows = np.concatenate([stroke_rows[ids[k]] for k in pick])
        a = _profile_min(scorer, b, rows)
        if a is not None:
            vals.append(a)
    if len(vals) < B // 2:
        return None
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return [float(lo), float(hi)]


def _stretched(xy, cx, s):
    out = np.array(xy, float)
    out[:, 0] = cx + (out[:, 0] - cx) * s
    return out


# --------------------------------------------------------------------------- #
# Gates
# --------------------------------------------------------------------------- #
def _axis_ratio(pts, circ):
    """Minor/major axis ratio of the path's fitted ellipse (1 = round), or None."""
    try:
        from src import extended
    except Exception:  # pragma: no cover
        return None
    res = np.hypot(pts[:, 0] - circ['cx'], pts[:, 1] - circ['cy']) - circ['r']
    mad = 1.4826 * np.median(np.abs(res - np.median(res))) or 1e-6
    fit = extended.fit_ellipse(pts[np.abs(res - np.median(res)) <= 3 * mad])
    if fit is None:
        return None
    ev = np.linalg.eigvalsh(fit[1])
    return float(np.sqrt(ev.min() / ev.max()))


def _pitch_range(heel, toe, theta):
    """Peak-to-peak of the foot pitch (deg) over the crank cycle, from a harmonic model."""
    v = toe - heel
    pitch = np.degrees(np.arctan2(v[:, 1], np.abs(v[:, 0])))
    f = kin.harmonic_fit(theta, pitch) if theta is not None else None
    if f is not None:
        return float(np.ptp(kin.eval_harmonic(f['coef'], kin.GRID)))
    p = pitch[np.isfinite(pitch)]
    return float(np.percentile(p, 95) - np.percentile(p, 5)) if len(p) > 10 else 0.0


# --------------------------------------------------------------------------- #
# Interpretation
# --------------------------------------------------------------------------- #
def interpret(a, accepted, offset_mm=None):
    """Plain-language, ungraded reading. Only an accepted result names a spindle position (else context only)."""
    if not accepted or a is None:
        return CONTEXT
    if a >= BALL_BAND[1]:
        where = "ahead of the usual ball-of-foot position"
    elif a >= BALL_BAND[0]:
        where = "close to the traditional ball-of-foot position"
    elif a > MIDFOOT_MAX:
        where = "behind the ball of the foot, toward the mid-foot"
    else:
        where = "in the mid-foot (arch) region"
    off = f" ({offset_mm:+.0f} mm from the ball-of-foot estimate)" if offset_mm is not None else ""
    return (f"The pedal spindle appears to sit {100 * a:.0f}% of the way from heel to toe of the shoe{off}, "
            f"{where}. " + CONTEXT)


# --------------------------------------------------------------------------- #
# Main entry
# --------------------------------------------------------------------------- #
def _empty(reason, diagnostics=None):
    return {'version': VERSION, 'a': None, 'b': None, 'a_ci': None, 'accepted': False, 'confidence': 'none',
            'reason': reason, 'offset_mm': None, 'below_sole_mm': None, 'kops_mm': None,
            'interpretation': interpret(None, False), 'diagnostics': diagnostics or {}}


def search(heel, toe, fwd, theta, stroke_id, fps, mm_per_px=None, crank_mm=None, scale_independent=False,
           side_overlap=None, bootstrap=True):
    """
    Pedal-spindle search on cleaned heel/toe tracks (N,2 px).

    theta, stroke_id: crank angle and stroke labels from kinematics.analyze (for the
    pitch range and the stroke bootstrap). mm_per_px / crank_mm feed the radius term
    only when scale_independent (scale from height or inseam, not the crank circle).
    Returns a JSON-safe dict (see `compute`). When the result is not accepted, a, b,
    a_ci and offset_mm are None; the search's best guess is kept under 'diagnostics'.
    """
    heel, toe = np.asarray(heel, float), np.asarray(toe, float)
    n = len(heel)
    stroke_id = np.asarray(stroke_id) if stroke_id is not None else np.full(n, -1)
    if not fps or fps < MIN_FPS:
        return _empty(f"The frame rate ({fps:.0f} fps) is too low to follow the shoe; film at 30 fps or more."
                      if fps else "Unknown frame rate.")
    ok = np.all(np.isfinite(heel), axis=1) & np.all(np.isfinite(toe), axis=1)
    cov = float(ok.mean()) if n else 0.0
    rows = ok & (stroke_id >= 0)
    n_strokes = len(set(int(s) for s in stroke_id[rows]))
    diag = {'foot_coverage': _f(cov, 2), 'strokes': n_strokes}
    if cov < MIN_FOOT_COVERAGE:
        return _empty(f"The heel and toe were tracked in only {cov:.0%} of frames.", diag)
    if n_strokes < MIN_STROKES:
        return _empty(f"Needs at least {MIN_STROKES} whole pedal strokes (found {n_strokes}).", diag)
    if side_overlap is not None and side_overlap > MAX_SIDE_OVERLAP:
        return _empty("The camera doesn't look side-on, and an angled view can mimic a cleat offset.", diag)
    L = np.linalg.norm(toe[rows] - heel[rows], axis=1)
    foot_cv = float(1.4826 * np.median(np.abs(L - np.median(L))) / np.median(L))
    diag['foot_cv'] = _f(foot_cv)
    if foot_cv > MAX_FOOT_CV:
        return _empty(f"The foot tracking is too noisy (heel-to-toe length varies {100 * foot_cv:.0f}%).", diag)
    pitch = _pitch_range(heel, toe, theta)
    diag['pitch_range_deg'] = _f(pitch, 1)
    if pitch < MIN_PITCH_RANGE:
        return _empty(f"The foot angle barely changes over the stroke ({pitch:.0f}°), so the spindle can't be "
                      "told apart from other points on the shoe.", diag)

    idx = np.where(rows)[0]
    mm_term = mm_per_px if scale_independent else None
    scorer = _Scorer(heel, toe, fwd, idx, mm_term, crank_mm)
    base = scorer.score(DEFAULT_A, DEFAULT_B)
    best = _search(scorer) if base is not None and scorer.cap is not None else None
    if best is None:
        return _empty("No pedal circle could be fitted to the foot.", diag)
    a, b, score, resid, circ = best
    # Judge the gain on the geometric residual alone: the crank-length term is a tie-breaker and
    # would otherwise dilute the ratio whenever the scale is a few % off (blur shrinks shoe circles).
    improvement = (base[1] - resid) / base[1] if base[1] > 0 else 0.0
    axis = _axis_ratio(scorer.points(DEFAULT_A, DEFAULT_B), base[2])

    # Uncertainty: stroke bootstrap + camera-angle sensitivity
    ci_strokes = None
    if bootstrap:
        sid = stroke_id[idx]
        stroke_rows = {int(s): np.where(sid == s)[0] for s in np.unique(sid)}
        ci_strokes = _bootstrap_a(scorer, b, stroke_rows)
    a_camera = []
    for s in (1 - CAMERA_STRETCH, 1 + CAMERA_STRETCH):
        sc = _Scorer(_stretched(heel, circ['cx'], s), _stretched(toe, circ['cx'], s), fwd, idx, mm_term, crank_mm)
        r = _search(sc) if sc.cap is not None else None
        if r is not None:
            a_camera.append(r[0])
    lo_hi = [a] + a_camera + (ci_strokes or [])
    a_ci = [min(lo_hi), max(lo_hi)] if (ci_strokes or not bootstrap) else None

    diag.update({
        'best_a': _f(a), 'best_b': _f(b), 'a_ci_strokes': [_f(v) for v in ci_strokes] if ci_strokes else None,
        'a_camera': [_f(v) for v in a_camera], 'residual': _f(resid, 4), 'default_residual': _f(base[1], 4),
        'improvement_pct': _f(100 * improvement, 1), 'axis_ratio': _f(axis), 'foot_px': _f(float(np.median(L)), 1),
        'radius_mm': _f(circ['r'] * mm_per_px, 1) if mm_per_px else None,
        'radius_term': bool(mm_term and crank_mm)})

    # Most fundamental first; the user sees the first two, diagnostics keeps them all
    reasons = []
    if resid > MAX_RESIDUAL:
        reasons.append(f"the foot points wobble {100 * resid:.0f}% of the crank radius off a circle "
                       f"(needs {100 * MAX_RESIDUAL:.0f}% or less)")
    if improvement < MIN_IMPROVEMENT:
        reasons.append("no point on the shoe fits the crank circle clearly better than the ball of the foot "
                       f"({100 * max(improvement, 0):.0f}% better; needs {100 * MIN_IMPROVEMENT:.0f}%)")
    if a_ci is None:
        reasons.append("the uncertainty could not be estimated")
    elif a_ci[1] - a_ci[0] > MAX_CI_WIDTH:
        reasons.append("the answer isn't consistent between strokes and camera angles "
                       f"({100 * a_ci[0]:.0f}-{100 * a_ci[1]:.0f}% of foot length)")
    edge = 0.5 * FINE_DA
    if a <= A_RANGE[0] + edge or a >= A_RANGE[1] - edge:
        reasons.append("the best point is at the end of the search range")
    if axis is not None and axis < MIN_AXIS_RATIO:
        reasons.append(f"the pedal path looks oval (axis ratio {axis:.2f}), so the camera may not be square "
                       "to the bike")
    if reasons:
        diag['reasons'] = reasons
        return _empty("Kept the ball-of-foot estimate: " + "; ".join(reasons[:2]) + ".", diag)

    foot_px = float(np.median(L))
    offset_mm = (a - DEFAULT_A) * foot_px * mm_per_px if mm_per_px else None
    below_mm = b * foot_px * mm_per_px if mm_per_px else None
    tight = (a_ci[1] - a_ci[0]) <= HIGH_CI_WIDTH and improvement >= 2 * MIN_IMPROVEMENT
    return {
        'version': VERSION,
        'a': _f(a), 'b': _f(b), 'a_ci': [_f(a_ci[0]), _f(a_ci[1])],
        'accepted': True, 'confidence': 'high' if tight else 'moderate', 'reason': None,
        'offset_mm': _f(offset_mm, 1), 'below_sole_mm': _f(below_mm, 1), 'kops_mm': None,
        'interpretation': interpret(a, True, offset_mm),
        'diagnostics': diag,
    }


def knee_vs_spindle_mm(tracks, spindle, theta, fwd, mm_per_px):
    """Horizontal knee-minus-spindle offset at 3 o'clock (mm, + = knee ahead), as in kinematics.analyze."""
    if not mm_per_px or theta is None:
        return None
    kx = (tracks['knee'][:, 0] - spindle[:, 0]) * fwd
    f = kin.harmonic_fit(theta, kx)
    if f is None:
        return None
    return float(kin.eval_harmonic(f['coef'], [90.0])[0] * mm_per_px)


def compute(kin_res, crank_mm=None, synthetic_feet=False, side_overlap=None):
    """
    Cleat / spindle estimate from a kinematics.analyze() result. Returns a JSON-safe dict:
      a, b          spindle in the foot frame (fractions of heel-toe length; b toward the sole)
      a_ci          95% range of a (stroke bootstrap + camera-angle sensitivity)
      accepted      bool; reason says why not (a, b, a_ci, offset_mm are then None)
      offset_mm     spindle minus the default ball-of-foot estimate along the foot (+ = toward toe)
      kops_mm       knee vs the found spindle at 3 o'clock (accepted and scaled only)
      confidence    'high' | 'moderate' (accepted), 'none' (not accepted)
      interpretation, diagnostics
    Returns None only when there is no crank-phase model.
    """
    theta = kin_res.get('theta')
    if theta is None or kin_res.get('method') != 'harmonic':
        return None
    if synthetic_feet:
        return _empty("This pose engine estimates the foot from the shank, so the spindle can't be searched.")
    tracks = kin_res['tracks']
    der = kin_res.get('derived') or {}
    fwd = 1.0 if der.get('facing', 'right') == 'right' else -1.0
    src = der.get('scale_source') or ''
    out = search(tracks['heel'], tracks['toe'], fwd, theta, kin_res.get('stroke_id'),
                 float(kin_res.get('fps') or 0), der.get('mm_per_px'), crank_mm,
                 scale_independent=not src.startswith('crank'), side_overlap=side_overlap)
    if out.get('accepted'):
        sp = spindle_point(tracks['heel'], tracks['toe'], fwd, out['a'], out['b'])
        out['kops_mm'] = _f(knee_vs_spindle_mm(tracks, sp, theta, fwd, der.get('mm_per_px')), 1)
    return out


# --------------------------------------------------------------------------- #
# Presentation helpers (CLI, PDF); tolerant of fits saved before this existed
# --------------------------------------------------------------------------- #
def kops_display(bio):
    """(mm, reference) for "knee vs pedal spindle at 3 o'clock": the found spindle when accepted, else the ball."""
    bio = bio or {}
    c = bio.get('cleat') or {}
    if c.get('accepted') and c.get('kops_mm') is not None:
        return c['kops_mm'], 'found pedal spindle'
    return bio.get('kops_mm'), 'estimated ball of the foot'


def summary_line(c):
    """One-line text for a cleat result dict (None when absent)."""
    if not c:
        return None
    if not c.get('accepted'):
        return f"not located. {c.get('reason') or ''}".strip()
    ci = c.get('a_ci') or [None, None]
    rng = f", 95% range {100 * ci[0]:.0f}-{100 * ci[1]:.0f}%" if ci[0] is not None else ''
    off = f", {c['offset_mm']:+.0f} mm vs ball of foot" if c.get('offset_mm') is not None else ''
    return f"{100 * c['a']:.0f}% heel to toe{rng}{off} ({c.get('confidence')} confidence)"
