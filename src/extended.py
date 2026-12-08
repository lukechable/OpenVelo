"""
OpenVelo extended side-view metrics ("More measurements").

Everything here is derived from data the video pipeline already has: the
identity-corrected, cleaned joint tracks, the crank angle and the stroke
segmentation from `kinematics.analyze`, the per-stroke back roundness from
`posture.summarize`, plus the raw per-frame keypoints (for the MediaPipe hand
points). Nothing here changes the existing metrics, targets, fit score or
posture score: every value is descriptive (informational), because none of
them has an established, evidence-based target for 2-D video.

  ankle      ankle angle (knee, ankle, toe) and heel drop at 3 o'clock and BDC
  neck       head/neck angle relative to the torso line (mean over the stroke)
  wrist      side-view wrist bend, forearm vs hand (MediaPipe only)
  smoothness crank speed as a function of crank angle (uniformity, slowest
             sector), shown only when the foot tracking can resolve it
  cadence    stroke-to-stroke cadence variation
  drift      change over the clip of knee extension, closed hip, torso and
             back roundness (per-stroke values, Theil-Sen slope, bootstrap CI)

Evidence base (also summarised in README, "More measurements")
--------------------------------------------------------------
* Ankle at BDC. Published bike-fit *recommendations* are expert opinion, not
  measured norms: 5-15 deg plantarflexion at BDC (Burt, Bike Fit, 2014) and
  ~13 deg (de Vey Mestdagh, 1998), both as cited in reviews of bike-fit
  methods. Healthy adults show a sagittal ankle range of motion of
  26.9 +/- 10.5 deg while pedalling (Yum et al., BMC Musculoskelet Disord
  2021, https://doi.org/10.1186/s12891-021-04905-2). Those sources use
  plantarflexion from neutral, not our inner (knee, ankle, toe) angle, and
  MediaPipe's foot points are its least accurate (Bini et al., Sport Sci
  Health 2023, https://link.springer.com/article/10.1007/s11332-023-01075-7),
  so ankle values are descriptive only.
* Heel drop / foot pitch. Classic ankling descriptions have the foot roughly
  level at 3 o'clock and toe-down near BDC (Mercer, MSU thesis 1970,
  https://d.lib.msu.edu/etd/14442); trained riders vary widely and there is no
  accepted target. Descriptive only.
* Neck. No cycling-specific neck-angle threshold has been published. For
  context only: active cervical extension in healthy young adults is
  ~59 +/- 10 deg (two-arm goniometer, n=300; Apti et al., J Turk Spinal Surg
  2023), and TT riders extend the neck to look up the road
  (Matthys et al., Appl Sci 2023;13:3274, https://doi.org/10.3390/app13053274).
  Descriptive only.
* Wrist. Clinical advice is to keep the wrist "relatively neutral" to limit
  ulnar-nerve (cyclist's palsy) and wrist strain (Physiopedia, Cyclist's
  palsy, https://www.physio-pedia.com/Cyclist%27s_palsy); no degree threshold
  is established, and the side view shows flexion/extension only for
  palms-down grips (tops, aero extensions). Descriptive only.
* Smoothness. Crank speed within a revolution depends on coordination and on
  drivetrain/trainer inertia (low-inertia trainers exaggerate it); see the
  power-meter white paper "Influence of Angular Velocity of Pedaling on the
  Accuracy of the Measurement of Cyclist Power" (2018) and its critique
  (arXiv:2406.10084). No norm exists. Phone-video foot tracking is noisy
  enough to swamp the real signal, so the pedal path's ellipse is normalised
  first (`crank_angle_normalised`) and the value is only shown when it passes
  a reliability gate (see `smoothness_metrics`).
* Drift. Kinematics change by the end of a test to exhaustion (Bini et al.,
  J Electromyogr Kinesiol 2010;20:102-107, https://pubmed.ncbi.nlm.nih.gov/19028111/),
  and fits should account for fatigue and effort (Holliday & Swart 2022,
  https://pubmed.ncbi.nlm.nih.gov/34798992/). A 20-45 s clip mostly shows
  settling-in rather than fatigue, so this is reported as "consistency drift";
  the flag thresholds (3 deg, 2 percentage points of back roundness) are
  heuristics.
"""
import numpy as np

from src import kinematics as kin

VERSION = 1

# Drift: report only with enough strokes; flag only when the bootstrap 95% CI
# of the total change excludes zero AND the change exceeds these (heuristic) sizes.
DRIFT_MIN_STROKES = 9
DRIFT_MIN_DEG = 3.0
DRIFT_MIN_ROUNDNESS_PP = 2.0
DRIFT_WINDOW_DEG = 60.0        # per-stroke extremes use frames within +/- this of the extreme

# Wrist: plausibility gates for the MediaPipe hand points
WRIST_MIN_COVERAGE = 0.5       # share of frames with a usable hand point
HAND_TO_FOREARM = (0.15, 0.9)  # wrist->knuckle length / elbow->wrist length

# Smoothness reliability gate (heuristic, see smoothness_metrics)
SMOOTH_MAX_PLAUSIBLE_PCT = 30.0  # bigger within-revolution swings in steady seated pedalling = tracking noise
SMOOTH_MAX_ARTEFACT_RATIO = 0.5  # 3rd+4th harmonic amplitude vs 1st+2nd

CURVE_GRID = np.arange(0, 360, 5.0)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _f(v, nd=1):
    """Round to a JSON-safe float (None for missing / NaN / inf)."""
    if v is None:
        return None
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return round(v, nd) if np.isfinite(v) else None


def _ci(ci, nd=1):
    if not ci or ci[0] is None or ci[1] is None:
        return None
    lo, hi = _f(ci[0], nd), _f(ci[1], nd)
    return [lo, hi] if lo is not None and hi is not None else None


def signed_angle(u, v, fwd):
    """
    Signed angle (deg) from direction u to direction v, both (N,2) image vectors.
    Positive = v rotated "up and back" from u for a rider facing fwd (+1 right, -1 left),
    i.e. counter-clockwise on screen for a right-facing rider.
    """
    u = np.asarray(u, float)
    v = np.asarray(v, float)
    ux, uy = fwd * u[..., 0], -u[..., 1]
    vx, vy = fwd * v[..., 0], -v[..., 1]
    return np.degrees(np.arctan2(ux * vy - uy * vx, ux * vx + uy * vy))


def _clean_series(xy, conf, fps):
    """Same cleaning as kinematics.clean_tracks for one extra (N,2) track."""
    xy = np.array(xy, float)
    xy[conf < kin.CONF_MIN] = np.nan
    for d in range(2):
        xy[:, d] = kin.hampel(xy[:, d], half_window=max(3, int(0.15 * fps)))
    xy[~np.all(np.isfinite(xy), axis=1)] = np.nan
    xy = kin.fill_gaps(xy, max(1, int(round(0.2 * fps))))
    return kin.smooth(xy, fps)


def _mean_stat(theta, y, stroke_id):
    """Mean over the crank cycle (harmonic a0) with a stroke-bootstrap CI."""
    f = kin.harmonic_fit(theta, y)
    if f is None:
        return None
    ci = kin.bootstrap_ci(theta, y, stroke_id, lambda c: float(c[0]))
    return {'value': _f(f['coef'][0]), 'ci': _ci(ci), 'resid_sd': _f(f['resid_sd'], 2)}


def _at_stat(theta, y, stroke_id, at_deg):
    """Value of the fitted crank-angle curve at one crank angle, with CI."""
    f = kin.harmonic_fit(theta, y)
    if f is None:
        return None
    fn = lambda c: float(kin.eval_harmonic(c, [at_deg])[0])  # noqa: E731
    ci = kin.bootstrap_ci(theta, y, stroke_id, fn)
    return {'value': _f(fn(f['coef'])), 'ci': _ci(ci)}


# --------------------------------------------------------------------------- #
# 1. Ankle angle and heel drop
# --------------------------------------------------------------------------- #
def ankle_metrics(ang, theta, stroke_id):
    """Ankle (knee, ankle, toe) at 3 o'clock / BDC, and heel drop (deg, + = heel below toe)."""
    out = {}
    heel_drop = -np.asarray(ang['foot'], float)   # ang['foot'] is toe-down positive
    for key, at in (('three', 90.0), ('bdc', 180.0)):
        out[f'ankle_{key}'] = _at_stat(theta, ang['ankle'], stroke_id, at)
        out[f'heel_drop_{key}'] = _at_stat(theta, heel_drop, stroke_id, at)
    return out if any(out.values()) else None


# --------------------------------------------------------------------------- #
# 2. Neck
# --------------------------------------------------------------------------- #
def neck_series(tracks, fwd):
    """
    Per-frame neck angles (deg):
      relative: shoulder->ear direction vs hip->shoulder direction. 0 = ear on the
                extension of the torso line (the plumb-line alignment of ear,
                acromion and greater trochanter in neutral standing posture);
                + = head raised/extended relative to the back, - = head dropped.
      line:     shoulder->ear direction vs horizontal (+ = ear above shoulder).
    """
    u = tracks['shoulder'] - tracks['hip']
    v = tracks['ear'] - tracks['shoulder']
    rel = signed_angle(u, v, fwd)
    line = np.degrees(np.arctan2(-v[:, 1], fwd * v[:, 0]))
    return rel, line


def neck_metrics(tracks, theta, stroke_id, fwd):
    if 'ear' not in tracks or np.isfinite(tracks['ear'][:, 0]).sum() < 20:
        return None
    rel, line = neck_series(tracks, fwd)
    m = _mean_stat(theta, rel, stroke_id)
    if m is None:
        return None
    ln = kin.harmonic_fit(theta, line)
    m['line_deg'] = _f(ln['coef'][0]) if ln else None
    return m


# --------------------------------------------------------------------------- #
# 3. Wrist (MediaPipe hand points)
# --------------------------------------------------------------------------- #
def hand_track(frames, wrist_track):
    """
    Near-side hand point (mid-point of index and pinky knuckles) per frame.
    The arm's left/right identity is already solved for the wrist, so for each
    frame take the hand of whichever raw wrist lies closest to the tracked wrist.
    Returns ((N,2) xy, (N,) conf) or None when the backend has no hand points.
    """
    n = len(frames)
    xy = np.full((n, 2), np.nan)
    conf = np.zeros(n)
    any_hand = False
    for i, f in enumerate(frames):
        w = wrist_track[i]
        if not np.all(np.isfinite(w)):
            continue
        best = None
        for s in ('left', 'right'):
            pts = [f.get(f'{s}_{k}') for k in ('wrist', 'index', 'pinky')]
            if any(p is None for p in pts):
                continue
            any_hand = True
            d = np.hypot(pts[0][0] - w[0], pts[0][1] - w[1])
            if best is None or d < best[0]:
                best = (d, pts)
        if best is None:
            continue
        _, (_, ix, pk) = best
        xy[i] = (ix[0] + pk[0]) / 2.0, (ix[1] + pk[1]) / 2.0
        conf[i] = min(ix[2] if len(ix) > 2 else 1.0, pk[2] if len(pk) > 2 else 1.0)
    return (xy, conf) if any_hand else None


def wrist_metrics(frames, tracks, theta, stroke_id, fwd, fps):
    """Mean side-view wrist bend (deg, + = hand bent upward from the forearm line). (value, reason)."""
    ht = hand_track(frames, tracks['wrist'])
    if ht is None:
        return None, 'This pose engine has no hand points (MediaPipe only).'
    hand = _clean_series(ht[0], ht[1], fps)
    ok = (np.all(np.isfinite(hand), axis=1) & np.all(np.isfinite(tracks['wrist']), axis=1)
          & np.all(np.isfinite(tracks['elbow']), axis=1))
    if ok.mean() < WRIST_MIN_COVERAGE:
        return None, 'The hand was not tracked clearly enough.'
    fore = tracks['wrist'] - tracks['elbow']
    hv = hand - tracks['wrist']
    ratio = np.nanmedian(np.linalg.norm(hv[ok], axis=1) / np.maximum(np.linalg.norm(fore[ok], axis=1), 1e-6))
    if not (HAND_TO_FOREARM[0] <= ratio <= HAND_TO_FOREARM[1]):
        return None, 'The hand points were implausible (hand hidden or merged with the bars).'
    bend = signed_angle(fore, hv, fwd)
    bend[~ok] = np.nan
    m = _mean_stat(theta, bend, stroke_id)
    if m is None:
        return None, 'Not enough frames with the hand visible.'
    return m, None


# --------------------------------------------------------------------------- #
# 4. Pedalling smoothness and cadence variation
# --------------------------------------------------------------------------- #
@kin._quiet
def fit_ellipse(pts):
    """
    Direct least-squares ellipse fit (Fitzgibbon, Pilu & Fisher 1999).
    Returns (centre (2,), A (2x2)) with (p - c)^T A (p - c) = 1, or None.
    """
    pts = np.asarray(pts, float)
    if len(pts) < 10:
        return None
    m = pts.mean(axis=0)
    s = float(pts.std(axis=0).mean()) or 1.0
    x, y = (pts[:, 0] - m[0]) / s, (pts[:, 1] - m[1]) / s
    D = np.column_stack([x * x, x * y, y * y, x, y, np.ones_like(x)])
    S = D.T @ D
    try:
        T = -np.linalg.solve(S[3:, 3:], S[:3, 3:].T)
        M = S[:3, :3] + S[:3, 3:] @ T
        M = np.array([M[2] / 2, -M[1], M[0] / 2])
        _, vec = np.linalg.eig(M)
        vec = np.real(vec)
        cond = 4 * vec[0] * vec[2] - vec[1] ** 2
        if not (cond > 0).any():
            return None
        a1 = vec[:, int(np.argmax(cond > 0))]
        a, b, c = a1
        d, e, f = T @ a1
        Q = np.array([[a, b / 2], [b / 2, c]])
        cen = np.linalg.solve(2 * Q, [-d, -e])
        k = cen @ Q @ cen - f
        A = Q / k
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite(A)) or np.any(np.linalg.eigvalsh(A) <= 0):
        return None
    return m + s * cen, A / s ** 2


def crank_angle_normalised(pts, circ, fwd, info=None):
    """
    Crank angle of the ball-of-foot path after mapping its ellipse back to a circle.

    A camera slightly off side-on (or lens/perspective) shows the pedal circle as an
    ellipse; angles measured around a circle then run fast and slow twice per
    revolution although the crank turns steadily, which would read as fake dead spots.
    The ellipse (fitted to the circle fit's inliers) is whitened to a circle first.
    Falls back to the plain circle angle when no plausible ellipse is found.
    info (dict, optional) receives 'axis_ratio' (minor/major, 1 = round).
    """
    pts = np.asarray(pts, float)
    base = kin.crank_angle(pts, circ['cx'], circ['cy'], fwd)
    ok = np.all(np.isfinite(pts), axis=1)
    if ok.sum() < 20:
        return base
    p = pts[ok]
    res = np.hypot(p[:, 0] - circ['cx'], p[:, 1] - circ['cy']) - circ['r']
    mad = 1.4826 * np.median(np.abs(res - np.median(res))) or 1e-6
    fit = fit_ellipse(p[np.abs(res - np.median(res)) <= 3 * mad])
    if fit is None:
        return base
    cen, A = fit
    ev, V = np.linalg.eigh(A)
    ratio = float(np.sqrt(ev.min() / ev.max()))
    if info is not None:
        info['axis_ratio'] = ratio
    if ratio < 0.6 or np.hypot(*(cen - [circ['cx'], circ['cy']])) > 0.5 * circ['r']:
        return base     # not a believable pedal ellipse: keep the circle angle
    W = V @ np.diag(np.sqrt(ev)) @ V.T
    q = (pts - cen) @ W.T
    return kin.crank_angle(q, 0.0, 0.0, fwd)


def angular_velocity(theta_raw, times):
    """Central-difference crank speed (deg/s) from a crank angle series; NaN at gaps."""
    unw = kin._unwrap_deg(np.asarray(theta_raw, float))
    t = np.asarray(times, float)
    w = np.full(len(unw), np.nan)
    if len(unw) < 3:
        return w
    num = unw[2:] - unw[:-2]
    den = t[2:] - t[:-2]
    with np.errstate(invalid='ignore', divide='ignore'):
        w[1:-1] = np.where(den > 0, num / den, np.nan)
    return w


def _amp(coef, k):
    return float(np.hypot(coef[2 * k - 1], coef[2 * k])) if len(coef) > 2 * k else 0.0


def smoothness_metrics(theta_raw, times, stroke_id=None):
    """
    Crank speed (deg/s) as a function of crank angle, fitted with a Huber
    harmonic model. Physiological speed changes within a revolution are 1x and
    2x per revolution (the two dead spots), so the summary uses a 2-harmonic
    curve: uniformity = (max - min) / mean (%), slowest sector (dead spot) and
    fastest sector (crank angle, deg).

    Reliability gate (heuristic): foot-keypoint jitter and lag show up as 3x/4x
    per-revolution structure and as implausibly large swings. The result is
    marked reliable only when the 3rd+4th harmonics are small next to the
    1st+2nd, the swing is <= 30 %, and its stroke-bootstrap 95% CI is narrower
    than the value itself.
    """
    w = angular_velocity(theta_raw, times)
    good = np.isfinite(w) & np.isfinite(theta_raw)
    if good.sum() < 40:
        return None
    med = np.median(w[good])
    if not med > 0:
        return None
    w = np.where(good & (w > 0.3 * med) & (w < 3.0 * med), w, np.nan)   # drop keypoint glitches
    f4 = kin.harmonic_fit(theta_raw, w, K=4)
    f2 = kin.harmonic_fit(theta_raw, w, K=2)
    if f4 is None or f2 is None:
        return None
    c = kin.eval_harmonic(f2['coef'], kin.GRID)
    mean = float(np.mean(c))
    if not mean > 0:
        return None
    uni = 100.0 * (c.max() - c.min()) / mean
    low = _amp(f4['coef'], 1) + _amp(f4['coef'], 2)
    high = _amp(f4['coef'], 3) + _amp(f4['coef'], 4)
    artefact = high / max(low, 1e-9)
    ci = None
    if stroke_id is not None:
        ci = kin.bootstrap_ci(theta_raw, w, np.asarray(stroke_id), K=2, B=150,
                              stat_fn=lambda cc: float(100.0 * np.ptp(kin.eval_harmonic(cc, kin.GRID))
                                                       / max(cc[0], 1e-9)))
    reasons = []
    if uni > SMOOTH_MAX_PLAUSIBLE_PCT:
        reasons.append('implausibly large speed swing')
    if uni >= 3.0 and artefact > SMOOTH_MAX_ARTEFACT_RATIO:
        reasons.append('foot-tracking noise dominates')
    if ci is not None and (ci[1] - ci[0]) > max(uni, 2.0):
        reasons.append('too variable between strokes')
    return {
        'reliable': not reasons,
        'reason': ('The foot tracking is too noisy to resolve speed changes within a stroke ('
                   + ', '.join(reasons) + ').') if reasons else None,
        'uniformity_pct': _f(uni),
        'ci': _ci(ci),
        'artefact_ratio': _f(artefact, 2),
        'dead_spot_at': _f(kin.GRID[int(np.argmin(c))], 0),
        'fastest_at': _f(kin.GRID[int(np.argmax(c))], 0),
        'mean_rpm': _f(mean / 6.0),
        'curve_rpm': [_f(v / 6.0, 1) for v in kin.eval_harmonic(f2['coef'], CURVE_GRID)],
        'curve_theta': CURVE_GRID.tolist(),
    }


def stroke_durations(theta, times):
    """
    Durations (s) of whole revolutions from interpolated 360-degree crossings
    of the unwrapped crank angle (not frame-quantised). Revolutions spanning a
    tracking gap are dropped.
    """
    unw = kin._unwrap_deg(np.asarray(theta, float))
    t = np.asarray(times, float)
    good = np.isfinite(unw)
    if good.sum() < 10:
        return []
    start = np.nanmin(unw)
    with np.errstate(invalid='ignore'):
        k = np.floor((unw - start) / 360.0)
    cross = []   # (time, contiguous-run id)
    run = 0
    for i in range(1, len(unw)):
        if not (good[i] and good[i - 1]):
            run += 1
            continue
        if k[i] > k[i - 1]:
            level = start + 360.0 * k[i]
            a, b = unw[i - 1], unw[i]
            frac = (level - a) / (b - a) if b != a else 0.0
            cross.append((t[i - 1] + frac * (t[i] - t[i - 1]), run))
    return [b[0] - a[0] for a, b in zip(cross[:-1], cross[1:]) if a[1] == b[1]]


def cadence_metrics(theta, times):
    """Stroke-to-stroke cadence variation: CV of whole-revolution durations (%)."""
    durs = np.asarray(stroke_durations(theta, times), float)
    durs = durs[durs > 0]
    if len(durs) < 4:
        return None
    rpm = 60.0 / durs
    return {'cv_pct': _f(100.0 * np.std(durs) / np.mean(durs)), 'strokes': int(len(durs)),
            'min_rpm': _f(rpm.min()), 'max_rpm': _f(rpm.max())}


# --------------------------------------------------------------------------- #
# 5. Consistency drift
# --------------------------------------------------------------------------- #
def theil_sen(t, y):
    """Theil-Sen slope and intercept (median of pairwise slopes); robust to outlier strokes."""
    t, y = np.asarray(t, float), np.asarray(y, float)
    i, j = np.triu_indices(len(t), 1)
    dt = t[j] - t[i]
    ok = dt != 0
    if not ok.any():
        return None
    slope = float(np.median((y[j] - y[i])[ok] / dt[ok]))
    return slope, float(np.median(y - slope * t))


def trend(t, y, min_change, B=400, seed=11):
    """
    Total change over the clip from a Theil-Sen line through per-stroke values,
    with a 95% CI from resampling strokes. flagged = CI excludes 0 and
    |change| > min_change.
    """
    t, y = np.asarray(t, float), np.asarray(y, float)
    ok = np.isfinite(t) & np.isfinite(y)
    t, y = t[ok], y[ok]
    if len(t) < DRIFT_MIN_STROKES:
        return None
    fit = theil_sen(t, y)
    if fit is None:
        return None
    slope, icpt = fit
    span = float(t.max() - t.min())
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(B):
        pick = rng.integers(0, len(t), len(t))
        r = theil_sen(t[pick], y[pick])
        if r is not None:
            vals.append(r[0] * span)
    ci = [float(v) for v in np.percentile(vals, [2.5, 97.5])] if len(vals) >= 50 else None
    change = slope * span
    beyond = ci is not None and (ci[0] > 0 or ci[1] < 0)
    return {'start': _f(icpt + slope * t.min()), 'end': _f(icpt + slope * t.max()), 'change': _f(change),
            'ci': _ci(ci), 'n': int(len(t)), 'flagged': bool(beyond and abs(change) > min_change)}


def per_stroke_values(theta, y, stroke_id, times, stat):
    """
    One value per stroke, anchored to the whole-clip harmonic model: the model's
    statistic plus the stroke's median residual (for 'max'/'min', only frames
    within +/-60 deg of crank angle of the modelled extreme). This uses every
    nearby frame, so it is far less noisy than a per-stroke frame maximum.
    Returns (stroke mid-times, values).
    """
    theta, y = np.asarray(theta, float), np.asarray(y, float)
    f = kin.harmonic_fit(theta, y)
    if f is None:
        return np.array([]), np.array([])
    st = kin.curve_stats(f['coef'])
    resid = y - kin.eval_harmonic(f['coef'], np.nan_to_num(theta))
    resid[~np.isfinite(theta)] = np.nan
    if stat == 'mean':
        base, win = st['mean'], np.ones(len(y), bool)
    else:
        base, at = st[stat], st[f'{stat}_at']
        win = np.abs(((theta - at + 180) % 360) - 180) <= DRIFT_WINDOW_DEG
    ts, vs = [], []
    for s in sorted(set(int(x) for x in stroke_id if x >= 0)):
        in_s = stroke_id == s
        sel = in_s & win & np.isfinite(resid)
        if sel.sum() >= 2:
            ts.append(float(np.median(np.asarray(times)[in_s])))
            vs.append(base + float(np.median(resid[sel])))
    return np.array(ts), np.array(vs)


_DRIFT_SPEC = (('knee_ext', 'knee', 'max'), ('hip_closed', 'hip', 'min'), ('torso', 'torso', 'mean'))


def drift_metrics(ang, theta, stroke_id, times, post=None):
    stroke_id = np.asarray(stroke_id)
    n = len(set(int(s) for s in stroke_id if s >= 0))
    if n < DRIFT_MIN_STROKES:
        return {'available': False, 'strokes': n,
                'reason': f'Needs at least {DRIFT_MIN_STROKES} whole pedal strokes (found {n}).'}
    items = {}
    for key, src, stat in _DRIFT_SPEC:
        t, v = per_stroke_values(theta, ang[src], stroke_id, times, stat)
        r = trend(t, v, DRIFT_MIN_DEG)
        if r:
            items[key] = dict(r, unit='deg')
    strokes = (post or {}).get('strokes') or []
    pts = [((s['t0'] + s['t1']) / 2, s['roundness']) for s in strokes if s.get('roundness') is not None]
    if pts:
        r = trend([p[0] for p in pts], [p[1] for p in pts], DRIFT_MIN_ROUNDNESS_PP)
        if r:
            items['back_roundness'] = dict(r, unit='pp')
    if not items:
        return {'available': False, 'strokes': n, 'reason': 'Not enough clean strokes to compare.'}
    return {'available': True, 'strokes': n, 'items': items,
            'thresholds': {'deg': DRIFT_MIN_DEG, 'roundness_pp': DRIFT_MIN_ROUNDNESS_PP}}


# --------------------------------------------------------------------------- #
# Entry point (called from engine.analyze_video)
# --------------------------------------------------------------------------- #
def compute(kin_res, frames, synthetic_feet=False, post=None):
    """
    Extended metrics from a kinematics.analyze() result, the raw frames and
    (optionally) the posture summary. Returns a JSON-safe dict (no NaN), or
    None when there is no crank-phase model.
    """
    theta = kin_res.get('theta')
    if theta is None or kin_res.get('method') != 'harmonic':
        return None
    tracks, ang = kin_res['tracks'], kin_res['angles']
    times = np.asarray(kin_res['times'], float)
    stroke_id = np.asarray(kin_res.get('stroke_id'))
    der = kin_res.get('derived') or {}
    fwd = 1.0 if der.get('facing', 'right') == 'right' else -1.0
    fps = float(kin_res.get('fps') or 30.0)
    out = {'version': VERSION, 'unavailable': {}}

    if synthetic_feet:
        out['ankle'] = None
        out['unavailable']['ankle'] = 'This pose engine estimates the foot, so ankle and heel angles are not measured.'
    else:
        out['ankle'] = ankle_metrics(ang, theta, stroke_id)

    out['neck'] = neck_metrics(tracks, theta, stroke_id, fwd)
    if out['neck'] is None:
        out['unavailable']['neck'] = 'The ear was not tracked clearly enough.'

    out['wrist'], why = wrist_metrics(frames, tracks, theta, stroke_id, fwd, fps)
    if why:
        out['unavailable']['wrist'] = why

    # Smoothness needs the raw (unsmoothed) crank angle from the circle fit:
    # kin_res['theta'] is smoothed over ~0.35 s (or is the Hilbert phase), which
    # would flatten the within-revolution speed changes being measured.
    circ = der.get('crank_fit') or {}
    out['smoothness'] = None
    if circ.get('ok') and not synthetic_feet:
        info = {}
        raw_theta = crank_angle_normalised(tracks['ball'], circ, fwd, info)
        out['smoothness'] = smoothness_metrics(raw_theta, times, stroke_id)
        if out['smoothness'] is not None:
            out['smoothness']['axis_ratio'] = _f(info.get('axis_ratio'), 3)
    if out['smoothness'] is None:
        out['unavailable']['smoothness'] = 'Needs a clear pedal circle (the near foot visible all the way round).'
    out['cadence'] = cadence_metrics(theta, times)
    out['drift'] = drift_metrics(ang, theta, stroke_id, times, post)
    return out
