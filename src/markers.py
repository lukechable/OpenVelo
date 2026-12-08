"""
Sticker calibration mode ("marker mode").

Professional fits put markers on bony landmarks; markerless 2D pose is typically 3-9 deg off 3D
marker capture across hip, knee and ankle (Bini 2023). Here the rider sticks bright round dots
(15-25 mm, one fluorescent colour) on the near side:

  required: greater trochanter (hip), lateral femoral epicondyle (knee), lateral malleolus (ankle)
  optional: acromion (shoulder), lateral humeral epicondyle (elbow), 5th metatarsal head (foot)

Pipeline
--------
1. While the engine reads frames, :class:`FrameDetector` segments the sticker colour in HSV
   (a loose preset range), cleans the mask (open + close), keeps connected components whose size
   and ellipse fill look like a dot (motion blur may stretch it up to ~3:1) and stores a
   saturation-weighted sub-pixel centroid plus the blob's mean HSV. Frames aren't kept, so this
   is all that survives the loop.
2. After :func:`kinematics.analyze`, :func:`analyze` assigns blobs to landmarks with the
   identity-corrected pose tracks as priors:
   - blobs are size-gated relative to the measured thigh length;
   - pass 1 (pose priors only) keeps unambiguous matches. They give each landmark's offset from
     its pose joint (in that body segment's own frame, so it rotates with the limb) and, from the
     first confident frames, a refined colour model (hue window, saturation and value floors);
     'auto' picks the preset whose dots best match hip, knee and ankle;
   - pass 2 tracks every frame: Hungarian assignment of blobs to landmarks on distance to a
     prediction (constant-velocity from the last detections, checked against the pose prior plus
     the learned offset), gated, so a missing or extra blob leaves a gap instead of a swap;
   - Hampel outlier rejection and short-gap interpolation, as for the pose tracks.
3. Marker joint angles (knee from hip-knee-ankle markers; hip from the shoulder marker, or the pose
   shoulder, to hip and knee markers; ankle from the knee, ankle and foot markers) go through the
   same crank-phase harmonic model and stroke bootstrap as the markerless angles, reusing the
   pose's crank angle and stroke ids.
4. Policy: when the three leg markers are found together in >= 80% of the rider's frames and the
   marker model is sound, knee extension, knee bend and closed hip from the markers become the
   graded metrics ("measured from your markers"); otherwise the markerless values stay and the
   reason is reported. Either way the per-metric marker - markerless difference is stored as this
   rider's calibration offset.

Everything returned in the result's ``markers`` block is plain JSON (no numpy, no NaN).
"""
import math

import cv2
import numpy as np

from src import kinematics as kin

try:
    from scipy.optimize import linear_sum_assignment
except Exception:  # scipy is optional elsewhere; brute force is fine for <= 6 landmarks
    linear_sum_assignment = None

MODES = ('off', 'green', 'orange', 'pink', 'auto')
DEFAULT_MODE = 'off'

# OpenCV HSV: H 0-179 (degrees / 2), S and V 0-255. Loose ranges: the per-clip refinement tightens them.
# Orange overlaps skin hue (~0-25), so it needs high saturation and value floors; pink wraps past red.
COLOURS = {
    'green': {'label': 'Fluorescent green', 'hex': '#39ff6a', 'bgr': (106, 255, 57),
              'ranges': [((33, 80, 80), (88, 255, 255))]},
    'orange': {'label': 'Fluorescent orange', 'hex': '#ff8a1f', 'bgr': (31, 138, 255),
               'ranges': [((3, 150, 140), (22, 255, 255))]},
    'pink': {'label': 'Fluorescent pink', 'hex': '#ff3fb4', 'bgr': (180, 63, 255),
             'ranges': [((140, 90, 120), (179, 255, 255)), ((0, 90, 120), (2, 255, 255))]},
}

# landmark: label, required, pose prior (kinematics track name), segment frame (a -> b) for its offset
LANDMARKS = {
    'hip': {'label': 'Greater trochanter (hip)', 'required': True, 'prior': 'hip', 'frame': ('hip', 'knee')},
    'knee': {'label': 'Lateral femoral epicondyle (knee)', 'required': True, 'prior': 'knee',
             'frame': ('hip', 'knee')},
    'ankle': {'label': 'Lateral malleolus (ankle)', 'required': True, 'prior': 'ankle', 'frame': ('knee', 'ankle')},
    'shoulder': {'label': 'Acromion (shoulder)', 'required': False, 'prior': 'shoulder',
                 'frame': ('hip', 'shoulder')},
    'elbow': {'label': 'Lateral epicondyle (elbow)', 'required': False, 'prior': 'elbow',
              'frame': ('shoulder', 'elbow')},
    'foot': {'label': '5th metatarsal head (foot)', 'required': False, 'prior': 'ball', 'frame': ('heel', 'toe')},
}
LEG = ('hip', 'knee', 'ankle')

# Graded metrics that markers replace when they are primary. Ankle range uses the 5th metatarsal, not
# the pose toe, so it is reported but never presented as a like-for-like offset.
PRIMARY_METRICS = ('knee_ext', 'knee_flex', 'hip_closed')
METRIC_LABELS = {'knee_ext': 'Knee extension', 'knee_flex': 'Knee bend (top)', 'hip_closed': 'Hip angle (closed)',
                 'hip_open': 'Hip angle (open)', 'torso': 'Torso angle', 'shoulder': 'Shoulder angle',
                 'elbow': 'Elbow angle', 'ankle_range': 'Ankle range (to 5th metatarsal)'}

# Policy thresholds (heuristic, see README "Sticker calibration mode")
MIN_COVERAGE = 0.80        # all three leg markers found together in >= 80% of the rider's frames
OPTIONAL_MIN_COVERAGE = 0.5  # optional markers below this are treated as absent
MAX_RESID_SD = 4.0         # deg, marker knee scatter around its stroke model
MIN_R2 = 0.8
MAX_SEGMENT_CV = 0.12      # robust CV of marker thigh/shank length (skin motion + 2D, a swap is far larger)
MAX_OFFSET = 15.0          # deg; far beyond the 3-9 deg markerless error suggests a mis-assignment

MAX_CANDS = 40             # blobs kept per frame and colour


def check_mode(mode):
    """Normalised marker mode, or None when unknown. Empty/missing means 'off'."""
    if mode is None:
        return DEFAULT_MODE
    if not isinstance(mode, str):
        return None
    key = mode.strip().lower() or DEFAULT_MODE
    return key if key in MODES else None


def make_detector(mode):
    """A FrameDetector for an enabled mode, else None."""
    mode = check_mode(mode)
    if not mode or mode == 'off':
        return None
    return FrameDetector(mode)


# --------------------------------------------------------------------------- #
# 1. Per-frame blob detection
# --------------------------------------------------------------------------- #
_K_OPEN = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
_K_CLOSE = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


def _hue_in(h, ranges, pad=0):
    m = np.zeros(h.shape, bool)
    for lo, hi in ranges:
        m |= (h >= lo[0] - pad) & (h <= hi[0] + pad)
    return m


def colour_mask(hsv, ranges):
    mask = None
    for lo, hi in ranges:
        m = cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
        mask = m if mask is None else cv2.bitwise_or(mask, m)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _K_OPEN)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _K_CLOSE)


def _measure(comp, roi, origin, ranges, smin, grow=True):
    """Blob row for one component mask inside an ROI, or None when it isn't dot-shaped."""
    ys, xs = np.nonzero(comp)
    a = len(xs)
    if a < 3:
        return None
    # Shape: ellipse from second moments; a dot (or a motion-blurred one, up to ~3:1) fills it
    cx, cy = xs.mean(), ys.mean()
    cov = np.cov(np.vstack([xs - cx, ys - cy])) + np.eye(2) / 12.0  # pixel-size correction
    ev = np.linalg.eigvalsh(cov)
    if ev[0] <= 0:
        return None
    ratio = float(math.sqrt(ev[0] / ev[1]))
    fill = float(a / (4 * math.pi * math.sqrt(ev[0] * ev[1])))
    if ratio < 0.3 or not 0.6 <= fill <= 1.4:
        return None
    hh, ss, vv = (roi[..., k].astype(float) for k in range(3))
    # Sub-pixel centroid: saturation-weighted over the slightly grown blob, so anti-aliased edge
    # pixels count by how much sticker they hold
    region = cv2.dilate(comp.astype(np.uint8), _K_CLOSE).astype(bool) & _hue_in(hh, ranges, pad=6) if grow else comp
    wgt = np.clip(ss - 0.5 * smin, 0, None) * region
    tot = wgt.sum()
    if tot <= 0:
        return None
    gy, gx = np.mgrid[0:comp.shape[0], 0:comp.shape[1]]
    x = float((wgt * gx).sum() / tot) + origin[0]
    y = float((wgt * gy).sum() / tot) + origin[1]
    ang = np.radians(hh[comp] * 2.0)
    hue = (math.degrees(math.atan2(np.sin(ang).mean(), np.cos(ang).mean())) % 360.0) / 2.0
    return (x, y, float(a), ratio, fill, hue, float(ss[comp].mean()), float(vv[comp].mean()))


def _split(comp, roi):
    """
    A sticker touching clothing of a similar hue merges with it in the colour mask. Fluorescent
    stickers are brighter than dyed fabric, so split the component at its Otsu brightness threshold.
    """
    v = roi[..., 2][comp]
    if len(v) < 8 or int(v.max()) - int(v.min()) < 30:
        return []
    thr, _ = cv2.threshold(v.reshape(-1, 1).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bright = (comp & (roi[..., 2] > thr)).astype(np.uint8)
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, _K_OPEN)
    n, lab = cv2.connectedComponents(bright, connectivity=8)
    return [lab == k for k in range(1, n)]


def detect_blobs(hsv, ranges, max_cands=MAX_CANDS):
    """
    Dot-like blobs of one colour in an HSV frame.

    Returns an (k, 8) float array: x, y (sub-pixel), area, axis ratio (minor/major), ellipse fill,
    mean hue (circular, OpenCV units), mean saturation, mean value.
    """
    H, W = hsv.shape[:2]
    D = float(max(H, W))
    mask = colour_mask(hsv, ranges)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return np.zeros((0, 8))
    dmin, dmax = max(2.5, 0.002 * D), 0.08 * D
    amin, amax = math.pi / 4 * dmin ** 2, math.pi / 4 * dmax ** 2
    area = stats[1:, cv2.CC_STAT_AREA]
    ok = np.where((area >= amin) & (area <= 25 * amax))[0] + 1
    if len(ok) > 4 * max_cands:  # a huge field of specks: keep the biggest
        ok = ok[np.argsort(-stats[ok, cv2.CC_STAT_AREA])[:4 * max_cands]]
    smin = min(lo[1] for lo, _ in ranges)
    rows, splits = [], 0
    for i in ok:
        x0, y0, w, h, a = stats[i]
        px0, py0 = max(0, x0 - 2), max(0, y0 - 2)
        px1, py1 = min(W, x0 + w + 2), min(H, y0 + h + 2)
        comp = (labels[py0:py1, px0:px1] == i)
        roi = hsv[py0:py1, px0:px1]
        row = _measure(comp, roi, (px0, py0), ranges, smin) if a <= amax else None
        if row is None and splits < 12:
            # Too big or not round: maybe a sticker merged with same-hue fabric
            splits += 1
            for sub in _split(comp, roi):
                sa = int(sub.sum())
                if amin <= sa <= amax:
                    r2 = _measure(sub, roi, (px0, py0), ranges, smin, grow=False)
                    if r2 is not None:
                        rows.append(r2)
            continue
        if row is not None:
            rows.append(row)
    if not rows:
        return np.zeros((0, 8))
    arr = np.array(rows, float)
    if len(arr) > max_cands:  # most dot-like first
        arr = arr[np.argsort(-(arr[:, 3] * np.minimum(arr[:, 4], 1.0)))[:max_cands]]
    return arr


class FrameDetector:
    """Collects candidate sticker blobs for every analysed frame (frames aren't kept by the engine)."""

    def __init__(self, mode):
        self.mode = mode
        self.colours = list(COLOURS) if mode == 'auto' else [mode]
        self.frames = []          # per analysed frame: {colour: (k, 8) array}
        self.errors = 0
        self.size = None

    def observe(self, frame_bgr):
        """Call once per analysed frame, on the same (resized) frame the pose model sees."""
        try:
            self.size = frame_bgr.shape[1], frame_bgr.shape[0]
            hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
            self.frames.append({c: detect_blobs(hsv, COLOURS[c]['ranges']) for c in self.colours})
        except Exception:  # never let marker detection fail the fit
            self.errors += 1
            self.frames.append({c: np.zeros((0, 8)) for c in self.colours})


# --------------------------------------------------------------------------- #
# 2. Assignment and tracking
# --------------------------------------------------------------------------- #
def _seg_frame(tracks, lm):
    """Unit vectors (u along the segment, v perpendicular) per frame for a landmark's offset frame."""
    a, b = (tracks[j] for j in LANDMARKS[lm]['frame'])
    d = b - a
    n = np.linalg.norm(d, axis=1, keepdims=True)
    with np.errstate(invalid='ignore', divide='ignore'):
        u = d / n
    v = np.stack([-u[:, 1], u[:, 0]], axis=1)
    return u, v


def _hue_dist(h, c):
    d = np.abs(np.asarray(h, float) - c) % 180.0
    return np.minimum(d, 180.0 - d)


def _assign(cost):
    """Min-cost assignment on a (L, C) cost matrix with a 'missing' option at cost 1 per landmark."""
    L, C = cost.shape
    big = 1e6
    full = np.full((L, C + L), big)
    full[:, :C] = np.where(np.isfinite(cost) & (cost <= 1.0), cost, big)
    full[np.arange(L), C + np.arange(L)] = 1.0
    if linear_sum_assignment is not None:
        r, c = linear_sum_assignment(full)
        pairs = dict(zip(r, c))
    else:  # pragma: no cover - scipy is a requirement, but stay usable without it
        import itertools
        best, pairs = None, {}
        for perm in itertools.permutations(range(C + L), L):
            s = sum(full[i, j] for i, j in enumerate(perm))
            if best is None or s < best:
                best, pairs = s, dict(enumerate(perm))
    return {i: j for i, j in pairs.items() if j < C and full[i, j] < big}


def _pass1(cands, tracks, thigh, lms, gate=0.35):
    """
    Pose-prior-only matching. Keeps only unambiguous matches: the nearest blob inside the landmark's
    gate, with the runner-up clearly further away, and clearly nearer this landmark's prior than any
    other landmark's.
    Returns {lm: list of (frame, blob row)}.
    """
    out = {lm: [] for lm in lms}
    priors = {lm: tracks[LANDMARKS[lm]['prior']] for lm in lms}
    for t, c in enumerate(cands):
        if not len(c):
            continue
        pts = c[:, :2]
        dists = {}
        for lm in lms:
            p = priors[lm][t]
            dists[lm] = np.linalg.norm(pts - p, axis=1) if np.all(np.isfinite(p)) else np.full(len(c), np.inf)
        stack = np.vstack([dists[lm] for lm in lms])
        for li, lm in enumerate(lms):
            order = np.argsort(dists[lm])
            k = order[0]
            if dists[lm][k] > gate * thigh:
                continue
            # ratio test: the runner-up blob must be clearly further away
            if len(order) > 1 and dists[lm][order[1]] < 2.0 * dists[lm][k] + 0.05 * thigh:
                continue
            others = np.delete(stack[:, k], li)
            if len(others) and np.min(others) < 1.6 * dists[lm][k]:
                continue
            out[lm].append((t, c[k]))
    return out


def _learn_offset(matches, tracks, lm, thigh):
    """Median marker offset from its pose joint, in the segment frame (units of thigh length)."""
    if len(matches) < 6:
        return np.zeros(2)
    u, v = _seg_frame(tracks, lm)
    prior = tracks[LANDMARKS[lm]['prior']]
    du, dv = [], []
    for t, row in matches:
        if not (np.all(np.isfinite(u[t])) and np.all(np.isfinite(prior[t]))):
            continue
        d = row[:2] - prior[t]
        du.append(d @ u[t] / thigh)
        dv.append(d @ v[t] / thigh)
    if len(du) < 6:
        return np.zeros(2)
    return np.array([np.median(du), np.median(dv)])


def _refine_colour(matches, base_ranges, first=80):
    """
    Colour model from the first confident frames: hue window around their circular median, and
    saturation/value floors under their spread. Returns a filter function on blob rows.
    """
    rows = sorted(((t, r) for lst in matches.values() for t, r in lst), key=lambda x: x[0])[:first * 3]
    if len(rows) < 8:
        return lambda c: np.ones(len(c), bool), None
    arr = np.array([r for _, r in rows])
    ang = np.radians(arr[:, 5] * 2)
    hc = (math.degrees(math.atan2(np.sin(ang).mean(), np.cos(ang).mean())) % 360.0) / 2.0
    mad = float(np.median(_hue_dist(arr[:, 5], hc)))
    hwin = max(8.0, 4.0 * 1.4826 * mad)
    smin = max(min(lo[1] for lo, _ in base_ranges), 0.6 * float(np.percentile(arr[:, 6], 10)))
    vmin = max(min(lo[2] for lo, _ in base_ranges), 0.5 * float(np.percentile(arr[:, 7], 10)))

    def keep(c):
        if not len(c):
            return np.zeros(0, bool)
        return (_hue_dist(c[:, 5], hc) <= hwin) & (c[:, 6] >= smin) & (c[:, 7] >= vmin)
    return keep, {'hue': round(hc * 2.0, 1), 'hue_window_deg': round(hwin * 2.0, 1),
                  'sat_min': round(smin), 'val_min': round(vmin)}


SEG_TOL = 0.08  # minimum tolerance on the marker thigh/shank length (skin motion, 2D projection)


def _seg_lengths(m1):
    """
    Marker thigh (hip-knee) and shank (knee-ankle) length, and the tolerance on each, from frames where
    both ends matched confidently: median length, tolerance max(3 px, 8%, 3 robust SDs).
    Returns {('hip', 'knee'): (L, tol), ('knee', 'ankle'): (L, tol)} or None.
    """
    by = {lm: {t: r[:2] for t, r in m1.get(lm, [])} for lm in LEG}
    out = {}
    for a, b in (('hip', 'knee'), ('knee', 'ankle')):
        d = np.array([np.linalg.norm(by[a][t] - by[b][t]) for t in by[a].keys() & by[b].keys()])
        if len(d) < 6:
            return None
        L = float(np.median(d))
        sd = 1.4826 * float(np.median(np.abs(d - L)))
        out[(a, b)] = (L, max(3.0, SEG_TOL * L, 3.0 * sd))
    return out


def _validate_leg(assigned, pts, cost, dpose, lms, seglen):
    """
    Rigid-segment check on one frame's leg assignment. The hip-knee and knee-ankle sticker distances
    are nearly constant, so an assignment that breaks one has a wrong blob in it. First try swapping
    a single landmark (knee first) to another gated, unused blob that makes both distances fit; if
    none does, drop the knee when both distances break, else whichever end of the broken segment sits
    further from its pose prediction.
    """
    segs = seglen

    def broken(asg):
        out = []
        for (a, b), (L, tol) in segs.items():
            if a in asg and b in asg and abs(np.linalg.norm(pts[asg[a]] - pts[asg[b]]) - L) > tol:
                out.append((a, b))
        return out

    bad = broken(assigned)
    if not bad:
        return assigned
    for lm in ('knee', 'hip', 'ankle'):
        if lm not in assigned:
            continue
        row = cost[lms.index(lm)]
        used = {k for o, k in assigned.items() if o != lm}
        for j in np.argsort(row):
            if not (np.isfinite(row[j]) and row[j] <= 1.0) or j in used or j == assigned[lm]:
                continue
            trial = dict(assigned, **{lm: j})
            if not broken(trial):
                return trial
    if len(bad) == 2:
        drop = ['knee']
    else:
        a, b = bad[0]
        res = {lm: dpose[lms.index(lm), assigned[lm]] for lm in (a, b)}
        res = {k: (v if np.isfinite(v) else np.inf) for k, v in res.items()}
        drop = [max(res, key=res.get)]
    return {k: v for k, v in assigned.items() if k not in drop}


def _track(cands, tracks, thigh, lms, offsets, areas, seglen=None, max_gap=3):
    """
    Pass 2: per-frame gated Hungarian assignment with constant-velocity prediction, then the
    rigid-segment check. Returns {lm: (N, 2)} raw positions (NaN where missing) and the number of
    blobs rejected (merged or wrong size, or breaking a segment length).
    """
    n = len(cands)
    pos = {lm: np.full((n, 2), np.nan) for lm in lms}
    frames = {lm: _seg_frame(tracks, lm) for lm in lms}
    priors = {lm: tracks[LANDMARKS[lm]['prior']] for lm in lms}
    last = {lm: [] for lm in lms}  # (t, xy) of the last two detections
    rejected = 0
    # Gates: pose priors can be 10-20% of the thigh off (that's why the stickers are there), so they
    # stay loose; the motion prediction is tighter and the segment check catches wrong picks.
    g_pose, g_mot = 0.35 * thigh, 0.2 * thigh
    for t in range(n):
        c = cands[t]
        if not len(c):
            continue
        pts = c[:, :2]
        cost = np.full((len(lms), len(c)), np.inf)
        dpose = np.full((len(lms), len(c)), np.inf)
        for li, lm in enumerate(lms):
            u, v = frames[lm]
            p = priors[lm][t]
            pp = None
            if np.all(np.isfinite(p)) and np.all(np.isfinite(u[t])):
                pp = p + thigh * (offsets[lm][0] * u[t] + offsets[lm][1] * v[t])
            pm = None
            hist = last[lm]
            if hist and t - hist[-1][0] <= max_gap:
                t1, x1 = hist[-1]
                vel = np.zeros(2)
                if len(hist) > 1 and t1 - hist[-2][0] <= max_gap:
                    vel = (x1 - hist[-2][1]) / (t1 - hist[-2][0])
                pm = x1 + vel * (t - t1)
            if pm is None and pp is None:
                continue
            # Size gate: a blob much bigger than this landmark's usual dot is two merged dots
            a0 = areas.get(lm)
            size_ok = np.ones(len(c), bool) if not a0 else (c[:, 2] <= 2.0 * a0) & (c[:, 2] >= 0.3 * a0)
            dp = np.linalg.norm(pts - pp, axis=1) / g_pose if pp is not None else None
            if dp is not None:
                dpose[li] = dp
            if pm is not None:
                cst = np.linalg.norm(pts - pm, axis=1) / (g_mot * (1 + 0.5 * (t - hist[-1][0] - 1)))
                if dp is not None:
                    # near either prediction, but never far from the body
                    cst = np.where(dp <= 2.0, np.minimum(cst, dp), np.inf)
            else:
                cst = dp
            rejected += int(np.sum((cst <= 1.0) & ~size_ok))
            cost[li] = np.where(size_ok, cst, np.inf)
        assigned = {lms[li]: k for li, k in _assign(cost).items()}
        if seglen:
            before = len(assigned)
            assigned = _validate_leg(assigned, pts, cost, dpose, lms, seglen)
            rejected += before - len(assigned)
        for lm, k in assigned.items():
            pos[lm][t] = pts[k]
            last[lm] = (last[lm] + [(t, pts[k].copy())])[-2:]
    return pos, rejected


def _clean(xy, fps):
    """Hampel outlier rejection and short-gap interpolation, as for the pose tracks."""
    xy = xy.copy()
    for d in range(2):
        xy[:, d] = kin.hampel(xy[:, d], half_window=max(3, int(0.15 * fps)))
    xy[~np.all(np.isfinite(xy), axis=1)] = np.nan
    return kin.fill_gaps(xy, max(1, int(round(0.2 * fps))))


# --------------------------------------------------------------------------- #
# 3. Angles, models and policy
# --------------------------------------------------------------------------- #
def _r(v, nd=1):
    return None if v is None or not np.isfinite(v) else round(float(v), nd)


def _robust_cv(x):
    x = x[np.isfinite(x)]
    if len(x) < 10:
        return None
    med = np.median(x)
    return float(1.4826 * np.median(np.abs(x - med)) / med) if med > 0 else None


def _empty_block(mode, reason, colour=None):
    return {'mode': mode, 'colour': colour, 'colour_label': COLOURS.get(colour, {}).get('label'),
            'colour_hex': COLOURS.get(colour, {}).get('hex'), 'available': False, 'used_as_primary': False,
            'reason': reason, 'coverage': {}, 'found': [], 'metrics': {}, 'fit': {}}


def analyze(det, kin_res, metrics):
    """
    Resolve the collected blobs into marker tracks and marker-based metrics.

    det: FrameDetector (one entry per analysed frame). kin_res: kinematics.analyze() output.
    metrics: the markerless metrics the engine reports (for the calibration offsets).
    Returns a dict with 'block' (JSON-safe, stored as result['markers']) and, when the marker
    model exists, numpy internals: 'tracks', 'angles', 'events', 'curves', 'detail'.
    Never raises: a failure becomes block['reason'].
    """
    try:
        return _analyze(det, kin_res, metrics)
    except Exception as e:  # pragma: no cover - defensive, the fit must still finish
        import logging
        logging.getLogger(__name__).exception("Marker analysis failed")
        return {'block': _empty_block(det.mode, f"Marker analysis failed ({type(e).__name__}).")}


def _analyze(det, kin_res, metrics):
    mode = det.mode
    tracks = kin_res.get('tracks') or {}
    n = len(det.frames)
    thigh = (kin_res.get('derived') or {}).get('thigh_px')
    if not tracks or n == 0 or not thigh or not np.isfinite(thigh) or len(tracks['knee']) != n:
        return {'block': _empty_block(mode, "The leg wasn't tracked well enough to look for stickers.")}
    fps = kin_res.get('fps') or 30.0
    rider = np.all(np.isfinite(tracks['knee']), axis=1) & np.all(np.isfinite(tracks['hip']), axis=1)
    n_rider = int(rider.sum()) or 1
    lms_all = list(LANDMARKS)

    def gated(colour):
        """Candidates per frame, size-gated relative to the thigh."""
        out = []
        for f in det.frames:
            c = f.get(colour, np.zeros((0, 8)))
            if len(c):
                deq = np.sqrt(4 * c[:, 2] / math.pi)
                c = c[(deq >= 0.015 * thigh) & (deq <= 0.25 * thigh)]
            out.append(c)
        return out

    # Pass 1 per colour; 'auto' keeps the colour whose dots best match hip, knee and ankle
    best = None
    for colour in det.colours:
        cands = gated(colour)
        m1 = _pass1(cands, tracks, thigh, lms_all)
        leg_frames = {}
        for lm in LEG:
            for t, _ in m1[lm]:
                leg_frames[t] = leg_frames.get(t, 0) + 1
        score = sum(1 for v in leg_frames.values() if v >= 2)
        if best is None or score > best[0]:
            best = (score, colour, cands, m1)
    score, colour, cands, m1 = best
    if score < max(5, 0.05 * n_rider):
        what = 'No fluorescent stickers' if mode == 'auto' else f"No {COLOURS[colour]['label'].lower()} stickers"
        blk = _empty_block(mode, f"{what} were found on the hip, knee and ankle. Check the colour setting, "
                                 "use bigger (20-25 mm) stickers and bright, even light.",
                           None if mode == 'auto' else colour)
        return {'block': blk}

    # Colour refinement from the first confident frames, then size model and offsets per landmark
    keep, colour_model = _refine_colour({lm: m1[lm] for lm in LEG}, COLOURS[colour]['ranges'])
    cands = [c[keep(c)] if len(c) else c for c in cands]
    m1 = _pass1(cands, tracks, thigh, lms_all)
    lms = [lm for lm in lms_all if LANDMARKS[lm]['required'] or len(m1[lm]) >= max(6, 0.15 * n_rider)]
    offsets = {lm: _learn_offset(m1[lm], tracks, lm, thigh) for lm in lms}
    areas = {lm: float(np.median([r[2] for _, r in m1[lm]])) if len(m1[lm]) >= 6 else None for lm in lms}
    raw, rejected = _track(cands, tracks, thigh, lms, offsets, areas, _seg_lengths(m1))

    cov = {lm: float(np.mean(np.all(np.isfinite(raw[lm]), axis=1)[rider])) for lm in lms}
    found = [lm for lm in lms if LANDMARKS[lm]['required'] or cov[lm] >= OPTIONAL_MIN_COVERAGE]
    leg_ok = np.all([np.all(np.isfinite(raw[lm]), axis=1) for lm in LEG], axis=0)
    leg_cov = float(np.mean(leg_ok[rider]))
    pos = {lm: _clean(raw[lm], fps) for lm in found}

    # Marker angles; the hip uses the pose shoulder unless there is a shoulder marker
    sh = pos['shoulder'] if 'shoulder' in found else tracks['shoulder']
    ang = {'knee': kin.angle3(pos['hip'], pos['knee'], pos['ankle']),
           'hip': kin.angle3(sh, pos['hip'], pos['knee'])}
    if 'foot' in found:
        ang['ankle'] = kin.angle3(pos['knee'], pos['ankle'], pos['foot'])
    if 'shoulder' in found:
        ang['torso'] = kin.acute_to_horizontal(pos['hip'], pos['shoulder'])
        ang['shoulder'] = kin.angle3(pos['hip'], pos['shoulder'], pos['elbow'] if 'elbow' in found
                                     else tracks['elbow'])
    if 'elbow' in found:
        ang['elbow'] = kin.angle3(sh, pos['elbow'], tracks['wrist'])

    thigh_m = np.linalg.norm(pos['hip'] - pos['knee'], axis=1)
    shank_m = np.linalg.norm(pos['knee'] - pos['ankle'], axis=1)
    seg_cv = [v for v in (_robust_cv(thigh_m), _robust_cv(shank_m)) if v is not None]
    seg_cv = max(seg_cv) if seg_cv else None
    blob_px = [math.sqrt(4 * a / math.pi) for a in areas.values() if a]

    block = {
        'mode': mode, 'colour': colour, 'colour_label': COLOURS[colour]['label'],
        'colour_hex': COLOURS[colour]['hex'], 'colour_model': colour_model,
        'available': False, 'used_as_primary': False, 'reason': None,
        'coverage': {lm: round(cov.get(lm, 0.0), 3) for lm in lms_all},
        'leg_coverage': round(leg_cov, 3),
        'found': found,
        'landmarks': {lm: LANDMARKS[lm]['label'] for lm in found},
        'offsets_px': {lm: [round(float(o[0] * thigh), 1), round(float(o[1] * thigh), 1)] for lm, o in offsets.items()},
        'dot_px': round(float(np.median(blob_px)), 1) if blob_px else None,
        'segment_cv': _r(seg_cv, 3),
        'rejected_blobs': int(rejected),
        'frames': n, 'rider_frames': n_rider,
        'metrics': {}, 'fit': {},
        'thresholds': {'coverage': MIN_COVERAGE, 'resid_sd': MAX_RESID_SD, 'offset': MAX_OFFSET},
    }
    out = {'block': block, 'tracks': pos, 'angles': ang}

    theta, stroke_id = kin_res.get('theta'), kin_res.get('stroke_id')
    if kin_res.get('method') != 'harmonic' or theta is None or stroke_id is None:
        block['reason'] = ("The pedal stroke couldn't be modelled from the video, so the sticker angles "
                           "can't be modelled either.")
        return out

    fits = {k: kin.harmonic_fit(theta, a) for k, a in ang.items()}
    fits = {k: f for k, f in fits.items() if f}
    if 'knee' not in fits:
        block['reason'] = "Too few frames with all three leg stickers to model the knee."
        return out
    stats = {k: kin.curve_stats(f['coef']) for k, f in fits.items()}
    n_strokes = int(len(set(stroke_id[stroke_id >= 0])))
    mx = lambda c: float(np.max(kin.eval_harmonic(c, kin.GRID)))   # noqa: E731
    mn = lambda c: float(np.min(kin.eval_harmonic(c, kin.GRID)))   # noqa: E731
    me = lambda c: float(c[0])                                     # noqa: E731
    pp = lambda c: float(np.ptp(kin.eval_harmonic(c, kin.GRID)))   # noqa: E731
    spec = {'knee_ext': ('knee', 'max', mx), 'knee_flex': ('knee', 'min', mn), 'hip_closed': ('hip', 'min', mn),
            'hip_open': ('hip', 'max', mx), 'torso': ('torso', 'mean', me), 'shoulder': ('shoulder', 'mean', me),
            'elbow': ('elbow', 'mean', me), 'ankle_range': ('ankle', 'ptp', pp)}
    detail = {}
    for name, (src, stat, fn) in spec.items():
        if src not in stats:
            continue
        val = stats[src][stat]
        ci = kin.bootstrap_ci(theta, ang[src], stroke_id, fn)
        detail[name] = {'value': val, 'ci': ci, 'method': 'harmonic', 'source': 'markers',
                        'at_deg': stats[src].get(f'{stat}_at') if stat in ('max', 'min') else None,
                        'resid_sd': fits[src]['resid_sd'], 'strokes': n_strokes}
        ml = (metrics or {}).get(name)
        if ml is None and name in ('hip_open', 'ankle_range'):
            ml = (kin_res.get('metrics') or {}).get(name)
        ml = float(ml) if ml is not None and np.isfinite(ml) and ml != 0 else None
        block['metrics'][name] = {
            'label': METRIC_LABELS[name], 'marker': _r(val), 'markerless': _r(ml),
            'offset': _r(val - ml) if ml is not None else None,
            'ci': [round(ci[0], 1), round(ci[1], 1)] if ci else None,
            'comparable': name != 'ankle_range',
        }
    block['fit'] = {k: {'r2': _r(f['r2'], 3), 'resid_sd': _r(f['resid_sd'], 2), 'n': int(f['n'])}
                    for k, f in fits.items()}
    block['available'] = True
    curve_grid = np.arange(0, 360, 5.0)
    out['curves'] = {k: [round(float(v), 2) for v in kin.eval_harmonic(f['coef'], curve_grid)]
                     for k, f in fits.items() if k in ('knee', 'hip')}
    out['events'] = {'knee_ext_at': stats['knee']['max_at'], 'knee_flex_at': stats['knee']['min_at'],
                     'knee_at_bdc': float(kin.eval_harmonic(fits['knee']['coef'], [180.0])[0])}
    out['detail'] = detail

    # Policy: markers become primary only when coverage and the model are sound
    kf = fits['knee']
    off = (block['metrics'].get('knee_ext') or {}).get('offset')
    reasons = []
    if leg_cov < MIN_COVERAGE:
        miss = min(LEG, key=lambda lm: cov[lm])
        reasons.append(f"The hip, knee and ankle stickers were all found in only {leg_cov:.0%} of frames "
                       f"(needs {MIN_COVERAGE:.0%}); the {miss} sticker was the hardest to see.")
    if n_strokes < 2:
        reasons.append("Too few whole pedal strokes to model the sticker angles.")
    if kf['resid_sd'] > MAX_RESID_SD or kf['r2'] < MIN_R2:
        reasons.append(f"The sticker knee angle scatters ±{kf['resid_sd']:.1f}° around its stroke model "
                       f"(needs ±{MAX_RESID_SD:g}° or less).")
    if seg_cv is not None and seg_cv > MAX_SEGMENT_CV:
        reasons.append(f"The distance between stickers varied {seg_cv:.0%} through the stroke, which suggests a "
                       "sticker was mixed up with something of the same colour.")
    if off is not None and abs(off) > MAX_OFFSET:
        reasons.append(f"Sticker and markerless knee extension differ by {abs(off):.0f}°, far more than the usual "
                       "3–9°, so a sticker may be misplaced or mismatched.")
    if any(m not in detail for m in PRIMARY_METRICS):
        reasons.append("Not every leg angle could be modelled from the stickers.")
    block['reason'] = reasons[0] if reasons else None
    block['reasons'] = reasons
    block['used_as_primary'] = not reasons
    return out


# --------------------------------------------------------------------------- #
# 4. Result integration and drawing
# --------------------------------------------------------------------------- #
def attach(res, mres, frame_size):
    """
    Store the marker block on an engine result (before scoring). When markers are primary, knee
    extension, knee bend and closed hip (value and 95% range) and the knee-at-BDC context come from
    the markers; the markerless values stay in res['markers']['metrics'].
    """
    if not mres:
        return res
    block = mres['block']
    res['markers'] = block
    fw, fh = frame_size
    if mres.get('tracks'):
        res.setdefault('track', {})['markers'] = {
            lm: [None if not np.all(np.isfinite(p)) else [round(p[0] / fw, 4), round(p[1] / fh, 4)] for p in arr]
            for lm, arr in mres['tracks'].items()}
        res['track']['marker_colour'] = block.get('colour_hex')
    if block.get('used_as_primary'):
        for k in PRIMARY_METRICS:
            res['metrics'][k] = float(mres['detail'][k]['value'])
            res.setdefault('metric_detail', {})[k] = dict(mres['detail'][k])
        bio = res.setdefault('biomech', {})
        bio['knee_at_bdc'] = mres['events']['knee_at_bdc']
        stroke = res.get('stroke')
        if stroke and stroke.get('curves'):
            stroke['markerless_curves'] = {k: stroke['curves'].get(k) for k in mres['curves']}
            stroke['curves'].update(mres['curves'])
            stroke['source'] = 'markers'
    elif block.get('mode') not in (None, 'off'):
        res.setdefault('warnings', []).append(
            f"Sticker mode: {block.get('reason') or 'stickers not used'} The markerless angles are used instead.")
    return res


def primary_overrides(mres):
    """(angles, events) to use for the per-frame angles, chart and key frames when markers are primary."""
    if not mres or not mres['block'].get('used_as_primary'):
        return None, None
    return {k: v for k, v in mres['angles'].items() if k in ('knee', 'hip')}, mres['events']


def draw(img, mres, n):
    """Draw the detected stickers of frame n onto a BGR image (in place)."""
    if not mres or not mres.get('tracks'):
        return img
    col = COLOURS.get(mres['block'].get('colour'), COLOURS['green'])['bgr']
    scale = max(0.5, min(1.4, max(img.shape[:2]) / 1100.0))
    pts = {lm: arr[n] for lm, arr in mres['tracks'].items() if n < len(arr) and np.all(np.isfinite(arr[n]))}
    chain = [lm for lm in ('shoulder', 'hip', 'knee', 'ankle', 'foot') if lm in pts]
    for a, b in zip(chain, chain[1:]):
        pa = tuple(int(round(v)) for v in pts[a])
        pb = tuple(int(round(v)) for v in pts[b])
        cv2.line(img, pa, pb, (16, 13, 12), max(2, int(4 * scale)), cv2.LINE_AA)
        cv2.line(img, pa, pb, col, max(1, int(2 * scale)), cv2.LINE_AA)
    r = max(5, int(9 * scale))
    for p in pts.values():
        c = tuple(int(round(v)) for v in p)
        cv2.circle(img, c, r + 2, (16, 13, 12), 2, cv2.LINE_AA)
        cv2.circle(img, c, r, col, 2, cv2.LINE_AA)
        cv2.line(img, (c[0] - r // 2, c[1]), (c[0] + r // 2, c[1]), (255, 255, 255), 1, cv2.LINE_AA)
        cv2.line(img, (c[0], c[1] - r // 2), (c[0], c[1] + r // 2), (255, 255, 255), 1, cv2.LINE_AA)
    return img

