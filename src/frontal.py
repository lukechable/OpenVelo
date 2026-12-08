"""
OpenVelo front-view (frontal plane) analysis.

A side-on clip can't see how the knees track toward or away from the top tube,
whether the pelvis rocks or sits lower on one side, or how the rider sways. A
professional fit always adds a view from directly in front of (or behind) the
rider. This module analyses that view.

Pipeline
--------
  pose keypoints (same backends as the side view, video mode)
    -> leg identity by image position (the legs never cross in a frontal view)
    -> confidence gating, Hampel filter, short-gap fill, light Savitzky-Golay
    -> pedalling phase per leg from the Hilbert phase of knee height, anchored so
       that 0 deg (TDC) is the knee's highest point (no crank circle is visible)
    -> robust Fourier fits over phase (kinematics.harmonic_fit) of:
         * knee offset from the hip-ankle line  -> lateral travel, TDC/BDC shape,
                                                   peak medial drift in the power phase
         * knee over foot at 90 deg
         * knee x/y                             -> the classic front-view knee trace
         * hip-line angle                       -> pelvic rock (ptp) and tilt (mean)
         * hip / shoulder midpoint x            -> lateral sway
         * ankle (and toe) x                    -> foot stability
    -> stroke bootstrap 95% CI for the knee excursion
    -> plain-language findings

Conventions
-----------
Image coordinates (x right, y down). "Left"/"right" are the rider's own sides.
Knee offsets are signed per leg: + = inward (medial, toward the top tube),
- = outward. Phase: 0 = that leg's top dead centre (knee
highest), 180 = bottom, increasing with pedalling.

Evidence used for thresholds (also listed in README "Front-view analysis")
--------------------------------------------------------------------------
* Ruby P, Hull ML, Hawkins D (1992). Three-dimensional knee joint loading during
  seated cycling. J Biomech 25(1):41-53. Knee centre moves 2-8 cm in the frontal
  plane during seated pedalling (as summarised by FitzGibbon S, Vicenzino B,
  Sisto SA (2016). Intervention at the foot-shoe-pedal interface in competitive
  cyclists. Int J Sports Phys Ther 11(4):637-650,
  https://pmc.ncbi.nlm.nih.gov/articles/PMC4970853). That is natural variation
  between riders, not a clinical threshold, so absolute travel is NOT graded: it
  is shown for reference and for before/after comparison, and the report leads
  with the left/right difference.
* Sanderson DJ et al. (cited by FitzGibbon et al. 2016): only extreme (10 deg)
  wedges changed frontal-plane knee motion, by ~10 mm; the 1-4 deg wedges sold
  commercially are largely untested. -> left/right differences of 10 mm or more
  are reported (informational), and advice stays cautious: cleat rotation,
  stance width, insoles, or a fitter.
* Disley BX, Li FX (2012). The effect of Q factor on gross mechanical efficiency
  and muscular activation in cycling. Scand J Med Sci Sports
  (https://pubmed.ncbi.nlm.nih.gov/22612455/): efficiency 19.4% at 90-120 mm
  stance vs ~19.1% at 150-180 mm. -> ankle spacing is reported as context only.
* Rodseth J, Stewart A (2017), S Afr J Sports Med
  (https://journals.assaf.org.za/index.php/sajsm/article/view/4239): sideways
  pelvic shift studied as a pain factor. -> hip sway is reported (informational);
  the filming guide notes that a rear view shows pelvic drop/shift best.
* Bailey MP, Maillardet FJ, Messenger N (2003). Kinematics of cycling in relation
  to anterior knee pain and patellar tendinitis. J Sports Sci 21(8):649-657.
  Riders with a knee-pain history showed a more medial (valgus) knee position
  relative to the ankle during the extension (power) phase. -> we report the
  knee's offset from the hip-ankle line at 90 deg; informational.
* Bini RR, Hume PA (2014) found no kinematic differences between cyclists with
  and without knee pain (small sample, high variability): one more reason not to
  grade knee-path shape as "wrong".
* Sauer JL, Potter JJ, Weisshaar CL, Ploeg HL, Thelen DG (2007). Influence of
  gender, power, and hand position on pelvic motion during seated cycling. Med Sci
  Sports Exerc 39(12):2204-2211. Measured how the pelvis rolls in seated
  cycling; the roll is a few degrees. Only the abstract was checked, not the
  exact obliquity range, so the 5 deg peak-to-peak "worth a look" limit is a
  conservative heuristic, not a published cut-off (2D hip keypoints also add
  some noise on top of the true roll).
* Leg-length discrepancy: no peer-reviewed shim threshold exists. Fitter guidance
  (e.g. BikeRadar, RoadBikeRider) is to check cleats/saddle first, confirm a
  structural difference clinically, and only shim above ~5-6 mm (often half the
  difference). -> a mean hip-height difference of 5 mm or more (2 deg without a
  scale) is reported as informational, with "see a fitter" advice.
* Scale: Winter DA (2009) Biomechanics and Motor Control of Human Movement,
  segment lengths: shank (knee-ankle) = 0.246 x height. Approximate (perspective,
  keypoint placement). Without a height, distances are % of the hip-landmark
  width (distance between the two hip keypoints).
"""
import os

import cv2
import numpy as np

from src import engine
from src import fit_profiles as fp
from src import kinematics as kin
from src import pose_backends as pb
from src import posture

LEGS = ('left', 'right')
FRONT_JOINTS = ['shoulder', 'hip', 'knee', 'ankle', 'heel', 'toe']
OVERLAY_JOINTS = [f'{s}_{j}' for s in LEGS for j in ('shoulder', 'hip', 'knee', 'ankle', 'toe')]

SHANK_FRACTION_OF_HEIGHT = 0.246   # Winter (2009): knee-ankle length / stature
NOMINAL_HIP_MM = 180.0             # typical hip-keypoint separation; converts mm notes to % hip width

KNEE_TRAVEL_RANGE_MM = (20.0, 80.0)  # Ruby et al. (1992): 2-8 cm knee-centre frontal motion (not graded)
POWER_PHASE = (30.0, 150.0)        # crank angles treated as the power (extension) phase
SYMMETRY_NOTE_MM = 10.0            # Sanderson (via FitzGibbon 2016): wedges change knee path ~10 mm
POWER_MEDIAL_NOTE_MM = 10.0        # Bailey et al. (2003): medial knee during extension
PELVIC_ROCK_WATCH_DEG = 5.0        # heuristic; seated roll is a few deg (Sauer et al. 2007)
TILT_NOTE_MM = 5.0                 # common fitter rule of thumb for LLD (not peer reviewed)
TILT_NOTE_DEG = 2.0
FRONTAL_RATIO_MIN = 0.5            # shoulder width / torso length; a side view reads <= 0.35

STATUS_LABEL = {'ok': 'Typical', 'watch': 'Worth a look', 'info': 'For reference'}


# --------------------------------------------------------------------------- #
# Tracks
# --------------------------------------------------------------------------- #
def _xy(frames, name):
    n = len(frames)
    xy = np.full((n, 2), np.nan)
    conf = np.zeros(n)
    for i, f in enumerate(frames):
        v = f.get(name)
        if v is not None:
            xy[i] = v[0], v[1]
            conf[i] = v[2] if len(v) > 2 else 1.0
    return xy, conf


def orient(frames):
    """
    Decide which way the rider faces the camera and fix per-frame left/right swaps.

    Pose models label limbs anatomically. Seen from the front, the rider's left hip
    is on the image right (left_hip.x > right_hip.x); from behind it's the other way.
    The clip-wide majority of the model's own hip labels sets the orientation, then
    every frame/joint pair whose image order disagrees is swapped (the legs can't
    cross each other in a frontal view, so image order is a reliable identity cue).
    Returns (raw xy dict, conf dict, info).
    """
    lh, lc = _xy(frames, 'left_hip')
    rh, rc = _xy(frames, 'right_hip')
    d = lh[:, 0] - rh[:, 0]
    ok = np.isfinite(d) & (lc > kin.CONF_MIN * 0.5) & (rc > kin.CONF_MIN * 0.5)
    sign = 1.0 if (np.sum(d[ok] > 0) >= np.sum(d[ok] < 0)) else -1.0
    raw, conf = {}, {}
    swaps = 0
    for j in FRONT_JOINTS + ['eye', 'ear']:
        L, Lc = _xy(frames, f'left_{j}')
        R, Rc = _xy(frames, f'right_{j}')
        bad = np.isfinite(L[:, 0]) & np.isfinite(R[:, 0]) & ((L[:, 0] - R[:, 0]) * sign < 0)
        swaps += int(bad.sum()) if j in ('hip', 'knee', 'ankle') else 0
        L[bad], R[bad] = R[bad].copy(), L[bad].copy()
        Lc[bad], Rc[bad] = Rc[bad].copy(), Lc[bad].copy()
        raw[f'left_{j}'], conf[f'left_{j}'] = L, Lc
        raw[f'right_{j}'], conf[f'right_{j}'] = R, Rc
    raw['nose'], conf['nose'] = _xy(frames, 'nose')
    # Seen from the front the rider's left is on the image right; outward (away from the
    # top tube) is +x for the left leg then, and -x for the right leg. Behind: mirrored.
    camera = 'front' if sign > 0 else 'rear'
    return raw, conf, {'camera': camera, 'swaps_fixed': swaps,
                       'outward': {'left': sign, 'right': -sign}}


def clean(raw, conf, fps):
    """Same cleaning chain as the side view: gate, Hampel, gap fill, Savitzky-Golay."""
    out = {}
    gap = max(1, int(round(0.2 * fps)))
    for name, xy in raw.items():
        xy = xy.copy()
        xy[conf[name] < kin.CONF_MIN] = np.nan
        for d in range(2):
            xy[:, d] = kin.hampel(xy[:, d], half_window=max(3, int(0.15 * fps)))
        xy[~np.all(np.isfinite(xy), axis=1)] = np.nan
        out[name] = kin.smooth(kin.fill_gaps(xy, gap), fps)
    return out


def _detrend(sig, fps, window_s=1.2):
    """Remove slow drift (rider shifting on the saddle) so the Hilbert phase sees the stroke."""
    s = np.asarray(sig, float)
    good = np.isfinite(s)
    if good.sum() < 10:
        return s
    idx = np.arange(len(s))
    filled = np.interp(idx, idx[good], s[good])
    win = max(3, int(round(window_s * fps)))
    kernel = np.ones(win) / win
    pad = np.pad(filled, (win // 2, win - 1 - win // 2), mode='edge')
    trend = np.convolve(pad, kernel, mode='valid')
    out = filled - trend
    out[~good] = np.nan
    return out


def leg_phase(height, fps):
    """
    Pedalling phase (deg) of one leg from its knee height, 0 at the highest point.

    The raw Hilbert phase is 0 at signal peaks, but the instantaneous phase of a
    non-sinusoidal signal can be biased, so it is re-anchored: knee height is fitted
    against the raw phase and the curve's maximum is moved to 0 deg.
    Returns (theta, fit) or (None, None).
    """
    sig = _detrend(height, fps)
    ph = kin.hilbert_phase(sig)
    if ph is None:
        return None, None
    fit = kin.harmonic_fit(ph, height)
    if fit is None:
        return None, None
    offset = kin.curve_stats(fit['coef'])['max_at']
    theta = (ph - offset) % 360.0
    return theta, kin.harmonic_fit(theta, height)


def _strokes(theta, times, fps):
    unw = kin._unwrap_deg(theta)
    finite = np.isfinite(unw)
    n = len(theta)
    sid = np.full(n, -1)
    cadence = None
    if finite.sum() > 2:
        start = np.nanmin(unw)
        sid[finite] = np.floor((unw[finite] - start) / 360.0).astype(int)
        counts = np.bincount(sid[finite])
        complete = {i for i, c in enumerate(counts) if c >= 0.6 * fps * 60 / 140}
        sid = np.where(np.isin(sid, list(complete)), sid, -1)
        A = np.column_stack([times[finite], np.ones(finite.sum())])
        slope = np.linalg.lstsq(A, unw[finite], rcond=None)[0][0]
        cadence = float(abs(slope) / 360.0 * 60.0)
    return sid, cadence


def _ptp_fit(theta, y):
    f = kin.harmonic_fit(theta, y)
    if f is None:
        return None, None
    return f, float(np.ptp(kin.eval_harmonic(f['coef'], kin.GRID)))


def _at(fit, deg):
    return float(kin.eval_harmonic(fit['coef'], [deg])[0])


def _f(v, nd=2):
    return None if v is None or not np.isfinite(v) else round(float(v), nd)


# --------------------------------------------------------------------------- #
# Main analysis (pure; testable on synthetic keypoints)
# --------------------------------------------------------------------------- #
@kin._quiet
def analyze_front(frames, times, rider_height_cm=None):
    """
    frames: per-frame raw keypoint dicts {name: (x, y, conf[, z])}; times: seconds.
    Returns a dict with 'frontal' (JSON-friendly metrics), plus numpy 'tracks',
    'theta' (per-leg phase) and 'fits' for drawing.
    """
    times = np.asarray(times, float)
    n = len(frames)
    fps = (n - 1) / (times[-1] - times[0]) if n > 1 and times[-1] > times[0] else 30.0
    raw, conf, info = orient(frames)
    tr = clean(raw, conf, fps)
    out = {'fps': float(fps), 'tracks': tr, 'theta': {}, 'fits': {}, 'method': 'percentile',
           'stroke_id': None, 'info': info}
    outward = info['outward']

    # ---------------- Scale ---------------- #
    shank = np.concatenate([np.linalg.norm(tr[f'{s}_knee'] - tr[f'{s}_ankle'], axis=1) for s in LEGS])
    shank = shank[np.isfinite(shank)]
    # The shank is foreshortened whenever it tilts toward the camera; its longest
    # (95th percentile) projection is the closest to its true length.
    shank_px = float(np.percentile(shank, 95)) if len(shank) > 10 else None
    mm_per_px = None
    if rider_height_cm and shank_px:
        mm_per_px = rider_height_cm * 10 * SHANK_FRACTION_OF_HEIGHT / shank_px
    hw = np.abs(tr['left_hip'][:, 0] - tr['right_hip'][:, 0])
    hw = hw[np.isfinite(hw)]
    hip_w_px = float(np.median(hw)) if len(hw) > 10 and np.median(hw) > 1 else None
    if mm_per_px:
        s, unit, unit_label = mm_per_px, 'mm', 'mm'
    elif hip_w_px:
        s, unit, unit_label = 100.0 / hip_w_px, '%', '% of hip width'
    else:
        s, unit, unit_label = None, '%', '% of hip width'
    # Note thresholds in the reported unit (without a height, assume a typical hip width)
    to_unit = (lambda v_mm: v_mm) if unit == 'mm' else (lambda v_mm: 100.0 * v_mm / NOMINAL_HIP_MM)

    fr = {
        'camera': info['camera'], 'unit': unit, 'unit_label': unit_label,
        'scale': {'mm_per_px': mm_per_px, 'shank_px': shank_px, 'hip_width_px': hip_w_px,
                  'hip_width_mm': hip_w_px * mm_per_px if (hip_w_px and mm_per_px) else None,
                  'shank_mm': shank_px * mm_per_px if (shank_px and mm_per_px) else None,
                  'source': f'rider height ({rider_height_cm:g} cm, shank = 0.246 x height)' if mm_per_px else None},
        'thresholds': {'knee_travel_range': [to_unit(v) for v in KNEE_TRAVEL_RANGE_MM],
                       'symmetry': to_unit(SYMMETRY_NOTE_MM),
                       'power_medial': to_unit(POWER_MEDIAL_NOTE_MM), 'pelvic_rock_deg': PELVIC_ROCK_WATCH_DEG,
                       'tilt': to_unit(TILT_NOTE_MM), 'tilt_deg': TILT_NOTE_DEG},
        'legs': {}, 'symmetry': {}, 'pelvis': {}, 'sway': {}, 'phase': {}, 'trace': None,
        'swaps_fixed': info['swaps_fixed'],
    }
    out['frontal'] = fr
    if s is None:
        return out

    # ---------------- Phase per leg ---------------- #
    r2 = {}
    for side in LEGS:
        knee_h = -tr[f'{side}_knee'][:, 1]
        if np.isfinite(knee_h).sum() < 30:
            knee_h = -tr[f'{side}_ankle'][:, 1]
        th, fit = leg_phase(knee_h, fps) if np.isfinite(knee_h).sum() >= 30 else (None, None)
        if th is not None:
            out['theta'][side] = th
            r2[side] = fit['r2'] if fit else None
    if not out['theta']:
        return out
    ref_side = 'left' if 'left' in out['theta'] else 'right'
    ref = out['theta'][ref_side] if ref_side == 'left' else (out['theta']['right'] + 180.0) % 360.0
    sid, cadence = _strokes(ref, times, fps)
    n_strokes = int(len(set(sid[sid >= 0])))
    out['stroke_id'] = sid
    lr = None
    if len(out['theta']) == 2:
        dd = np.radians(out['theta']['right'] - out['theta']['left'])
        ok = np.isfinite(dd)
        if ok.sum() > 10:
            lr = float(np.degrees(np.arctan2(np.sin(dd[ok]).mean(), np.cos(dd[ok]).mean())) % 360)
    fr['phase'] = {'method': 'hilbert (knee height)', 'reference': ref_side, 'cadence_rpm': _f(cadence, 1),
                   'strokes': n_strokes, 'lr_offset_deg': _f(lr, 1),
                   'r2': {k: _f(v, 3) for k, v in r2.items()}}
    if n_strokes < 2:
        return out
    out['method'] = 'harmonic'

    # Bike centre line: the pelvis midpoint over the whole clip (the trainer holds the bike still)
    hip_mid = (tr['left_hip'] + tr['right_hip']) / 2
    cx = float(np.nanmedian(hip_mid[:, 0]))
    hip_y = float(np.nanmedian(hip_mid[:, 1]))
    view_sign = 1.0 if info['camera'] == 'front' else -1.0   # plot as seen from the front

    # ---------------- Per-leg knee path ---------------- #
    grid5 = np.arange(0, 360, 5.0)
    trace = {'grid': grid5.tolist(), 'unit': unit}
    for side in LEGS:
        th = out['theta'].get(side)
        if th is None:
            continue
        hip, knee, ankle = tr[f'{side}_hip'], tr[f'{side}_knee'], tr[f'{side}_ankle']
        o = -outward[side]          # + = inward, toward the top tube
        with np.errstate(invalid='ignore', divide='ignore'):
            frac = (knee[:, 1] - hip[:, 1]) / (ankle[:, 1] - hip[:, 1])
            line_x = hip[:, 0] + (ankle[:, 0] - hip[:, 0]) * frac
        off = (knee[:, 0] - line_x) * o * s
        f_off, exc = _ptp_fit(th, off)
        if f_off is None:
            continue
        leg_sid, _ = _strokes(th, times, fps)
        ci = kin.bootstrap_ci(th, off, leg_sid, lambda c: float(np.ptp(kin.eval_harmonic(c, kin.GRID))))
        f_kx, travel = _ptp_fit(th, knee[:, 0] * o * s)
        _, ankle_travel = _ptp_fit(th, ankle[:, 0] * o * s)
        toe = tr.get(f'{side}_toe')
        has_toe = toe is not None and np.isfinite(toe).sum() > 60
        toe_travel = _ptp_fit(th, toe[:, 0] * o * s)[1] if has_toe else None
        # Knee over foot at 90 deg (+ = knee inside the foot); the toe sits over the pedal when seen
        foot = toe if has_toe else ankle
        f_kof = kin.harmonic_fit(th, (knee[:, 0] - foot[:, 0]) * o * s)
        f_ky = kin.harmonic_fit(th, knee[:, 1])
        f_kxi = kin.harmonic_fit(th, knee[:, 0])
        out['fits'][side] = {'kx': f_kxi, 'ky': f_ky}
        curve = kin.eval_harmonic(f_off['coef'], kin.GRID)
        pw = (kin.GRID >= POWER_PHASE[0]) & (kin.GRID <= POWER_PHASE[1])
        i_pw = int(np.argmax(np.where(pw, curve, -np.inf)))
        leg = {
            'excursion': _f(exc), 'excursion_ci': [_f(v) for v in ci] if ci else None,
            'at_tdc': _f(_at(f_off, 0.0)), 'at_power': _f(_at(f_off, 90.0)), 'at_bdc': _f(_at(f_off, 180.0)),
            'mean_offset': _f(float(np.mean(curve))),
            'most_medial': _f(float(curve.max())), 'most_medial_at': float(kin.GRID[int(np.argmax(curve))]),
            'power_medial_max': _f(float(curve[i_pw])), 'power_medial_at': float(kin.GRID[i_pw]),
            'knee_over_foot_90': _f(_at(f_kof, 90.0)) if f_kof else None,
            'foot_ref': 'toe' if has_toe else 'ankle',
            'knee_travel': _f(travel), 'ankle_travel': _f(ankle_travel), 'toe_travel': _f(toe_travel),
            'resid_sd': _f(f_off['resid_sd']), 'phase_r2': _f(r2.get(side), 3),
        }
        lo, hi = fr['thresholds']['knee_travel_range']
        leg['status'] = 'info'      # natural variation between riders, not a clinical threshold
        leg['in_published_range'] = bool(lo <= exc <= hi)
        fr['legs'][side] = leg
        # Classic knee trace, as seen from the front: x = distance from the bike centre
        # line (rider's left to the right of the plot), y = height relative to the hips
        if f_kxi and f_ky:
            px = (kin.eval_harmonic(f_kxi['coef'], grid5) - cx) * view_sign * s
            py = -(kin.eval_harmonic(f_ky['coef'], grid5) - hip_y) * s
            m = np.isfinite(knee).all(axis=1)
            idx = np.where(m)[0][:: max(1, m.sum() // 300)]
            trace[side] = {'x': [_f(v, 1) for v in px], 'y': [_f(v, 1) for v in py],
                           'samples': {'x': [_f((knee[i, 0] - cx) * view_sign * s, 1) for i in idx],
                                       'y': [_f(-(knee[i, 1] - hip_y) * s, 1) for i in idx]}}
    fr['trace'] = trace if any(k in trace for k in LEGS) else None

    # ---------------- Symmetry ---------------- #
    L, R = fr['legs'].get('left'), fr['legs'].get('right')
    if L and R:
        def diff(k):
            return _f(L[k] - R[k]) if L[k] is not None and R[k] is not None else None
        sym = {'excursion_diff': diff('excursion'), 'tdc_diff': diff('at_tdc'), 'power_diff': diff('at_power'),
               'bdc_diff': diff('at_bdc'), 'mean_diff': diff('mean_offset')}
        sym['power_medial_diff'] = diff('power_medial_max')
        # Offsets are + inward, so the leg with the larger offset sits further in
        for k, pos in (('tdc_diff', 'tdc'), ('bdc_diff', 'bdc'), ('power_diff', 'power')):
            v = sym[k]
            sym[f'further_in_{pos}'] = None if v is None or v == 0 else ('left' if v > 0 else 'right')
        sym['status'] = 'info'
        fr['symmetry'] = sym

    # ---------------- Pelvis ---------------- #
    lh, rh = tr['left_hip'], tr['right_hip']
    width = np.abs(lh[:, 0] - rh[:, 0])
    tilt = np.degrees(np.arctan2(lh[:, 1] - rh[:, 1], width))       # + = rider's left hip lower
    f_t, rock = _ptp_fit(ref, tilt)
    pel = {}
    if f_t is not None:
        mean_tilt = float(f_t['coef'][0])
        hdiff = kin.harmonic_fit(ref, (lh[:, 1] - rh[:, 1]) * s)
        hd = float(hdiff['coef'][0]) if hdiff else None
        ls, rs = tr['left_shoulder'], tr['right_shoulder']
        st = np.degrees(np.arctan2(ls[:, 1] - rs[:, 1], np.abs(ls[:, 0] - rs[:, 0])))
        st = st[np.isfinite(st)]
        sh_tilt = float(np.median(st)) if len(st) > 10 else None
        big = abs(hd) >= fr['thresholds']['tilt'] if (hd is not None and unit == 'mm') else abs(mean_tilt) >= TILT_NOTE_DEG
        pel = {'rock_deg': _f(rock), 'tilt_deg': _f(mean_tilt), 'height_diff': _f(hd),
               'low_side': None if not big else ('left' if mean_tilt > 0 else 'right'),
               'shoulder_tilt_deg': _f(sh_tilt),
               'camera_roll_suspected': bool(sh_tilt is not None and abs(mean_tilt) >= 1.5 and abs(sh_tilt) >= 1.5
                                             and np.sign(sh_tilt) == np.sign(mean_tilt)),
               'status': 'watch' if rock > PELVIC_ROCK_WATCH_DEG else 'ok',
               'tilt_status': 'info'}
    fr['pelvis'] = pel

    # ---------------- Sway ---------------- #
    sh_mid = (tr['left_shoulder'] + tr['right_shoulder']) / 2
    sway = {}
    for k, arr in (('hip', hip_mid), ('shoulder', sh_mid)):
        _, p = _ptp_fit(ref, arr[:, 0] * s)
        x = arr[:, 0][np.isfinite(arr[:, 0])] * s
        sway[k] = _f(p)
        sway[f'{k}_drift'] = _f(float(np.percentile(x, 95) - np.percentile(x, 5))) if len(x) > 10 else None
    sway['status'] = 'info'
    aw = np.abs(tr['left_ankle'][:, 0] - tr['right_ankle'][:, 0])
    aw = aw[np.isfinite(aw)]
    sway['ankle_spacing'] = _f(float(np.median(aw)) * s) if len(aw) > 10 else None
    fr['sway'] = sway
    return out


# --------------------------------------------------------------------------- #
# Findings
# --------------------------------------------------------------------------- #
def _side(s):
    return 'Left' if s == 'left' else 'Right'


def _amount(v, unit):
    return f"{abs(v):.0f} mm" if unit == 'mm' else f"{abs(v):.0f}% of hip width"


CAUTIOUS = ("Check cleat rotation and position, stance width (pedal spacers or longer axles) and insoles or arch "
            "support. Off-the-shelf 1–4° cleat wedges are largely untested, so if you want to try one, do it with "
            "a fitter.")


def capture_problems(res):
    """Reasons a front-view result can't support grading or directional advice (empty list = usable)."""
    q = res.get('quality') or {}
    out = []
    ratio = q.get('frontal_ratio')
    if ratio is not None and ratio < FRONTAL_RATIO_MIN:
        out.append("the camera doesn't look square to the front or back of the rider")
    if res.get('method') not in (None, 'harmonic'):
        out.append("a steady pedal stroke couldn't be modelled")
    return out


def findings(fr, pains=(), problems=()):
    """Plain-language findings: [{severity: 'watch'|'info'|'ok', title, detail, key}].

    Leads with left/right differences (absolute knee travel varies 2-8 cm between
    riders and isn't graded). Only pelvic rock carries a 'watch' grade. When the
    capture itself is unusable (`problems`), the only finding is a re-film request.
    """
    if problems:
        return [{'severity': 'info', 'key': 'refilm',
                 'title': 'Re-film before reading these numbers',
                 'detail': f"This clip can't be graded: {'; '.join(problems)}. Place the camera on the rider's "
                           "centre line, 2–3 m in front of (or behind) the bike at knee–hip height, keep it level, "
                           "and film at least 10 seconds of steady pedalling. If this is a side-on clip, choose "
                           "Side view instead. Treat the measurements as reference only."}]
    out = []
    u = fr.get('unit', 'mm')
    th = fr.get('thresholds') or {}
    legs, sym, pel = fr.get('legs') or {}, fr.get('symmetry') or {}, fr.get('pelvis') or {}
    knee_pain = 'knee_front' in (pains or ())

    lim = th.get('symmetry', SYMMETRY_NOTE_MM)
    for k, pos, where in (('tdc_diff', 'tdc', 'at the top of the stroke'),
                          ('bdc_diff', 'bdc', 'at the bottom of the stroke'),
                          ('power_diff', 'power', "through the power phase (3 o'clock)")):
        v = sym.get(k)
        if v is not None and abs(v) >= lim:
            inner = sym.get(f'further_in_{pos}')
            other = 'left' if inner == 'right' else 'right'
            out.append({'severity': 'info', 'key': f'symmetry_{pos}',
                        'title': f"{_side(inner)} knee tracks {_amount(v, u)} further in than the {other} {where}",
                        'detail': f"{CAUTIOUS} Start on the {inner} side. A difference this size is a pattern to "
                                  "look at, not a diagnosis; re-film after any change to see if it closes."})
            break   # one symmetry finding is enough; the table shows the rest
    ed = sym.get('excursion_diff')
    if ed is not None and abs(ed) >= lim and not any(f['key'].startswith('symmetry_') for f in out):
        more = 'left' if ed > 0 else 'right'
        out.append({'severity': 'info', 'key': 'symmetry_travel',
                    'title': f"{_side(more)} knee moves {_amount(ed, u)} more side to side than the other",
                    'detail': f"{CAUTIOUS} Re-film after any change to see if the two sides even up."})

    plim = th.get('power_medial', POWER_MEDIAL_NOTE_MM)
    for side in LEGS:
        leg = legs.get(side)
        v = leg.get('power_medial_max') if leg else None
        if v is not None and v >= plim:
            out.append({'severity': 'info', 'key': f'medial_{side}',
                        'title': f"{_side(side)} knee drifts {_amount(v, u)} in toward the top tube in the "
                                 "power phase",
                        'detail': "A knee that moves in while the leg pushes down has been linked with front-of-knee "
                                  "pain in riders with a knee-pain history (Bailey et al., 2003), though other "
                                  f"studies found no clear link. {CAUTIOUS}"
                                  + (" You reported front-of-knee pain, so it's worth a fitter's or physio's look."
                                     if knee_pain else "")})

    if pel.get('status') == 'watch':
        out.append({'severity': 'watch', 'key': 'pelvic_rock',
                    'title': f"Your pelvis rocks {pel['rock_deg']:.0f}° side to side",
                    'detail': "Seated riders' pelvises roll only a few degrees (Sauer et al., 2007). More rocking "
                              "usually means the saddle is too high (check knee extension in a side-view fit) or "
                              "the saddle doesn't support you (width/shape). Fix saddle height first, then re-film "
                              "(a view from behind shows the pelvis best)."})
    if pel.get('low_side'):
        amt = (_amount(pel['height_diff'], u) if (u == 'mm' and pel.get('height_diff') is not None)
               else f"{abs(pel['tilt_deg']):.1f}°")
        detail = ("This can come from sitting off-centre or a saddle twisted on its rails, from tight hips, or from "
                  "a leg-length difference. Check the saddle is straight and centred first. If it persists, see a "
                  "fitter or clinician: leg-length differences should be confirmed before any shimming.")
        if pel.get('camera_roll_suspected'):
            detail += (" Your shoulders lean the same way, so check the camera is level too: a tilted camera "
                       "reads as a tilted pelvis.")
        out.append({'severity': 'info', 'key': 'pelvic_tilt',
                    'title': f"Your {pel['low_side']} hip sits {amt} lower on average", 'detail': detail})

    if legs and not out:
        out.append({'severity': 'ok', 'key': 'summary_ok',
                    'title': 'Knees track evenly and the pelvis is steady',
                    'detail': "Left and right knee paths match within about 10 mm and nothing stands out. Knee "
                              "travel varies a lot between riders (2–8 cm), so use this fit as a baseline and "
                              "compare against it after any cleat or saddle change."})
    return out


def recommendations_from(finds):
    """Adjustment-plan items (same shape as fit_profiles.build_recommendations)."""
    pri = {'watch': 2, 'info': 3}
    return [{'priority': pri[f['severity']], 'metric': f['key'], 'title': f['title'], 'detail': f['detail']}
            for f in finds if f['severity'] in pri]


def checks(fr, graded=True):
    """Metric cards shared by the web report and the PDF: [{key, label, value, unit, status, detail}].

    graded=False (unusable capture) reports every card as 'info'.
    """
    u = fr.get('unit', 'mm')
    out = []
    legs, sym, pel, sway = (fr.get(k) or {} for k in ('legs', 'symmetry', 'pelvis', 'sway'))
    if sym:
        out.append({'key': 'symmetry', 'label': 'Left − right knee travel', 'value': sym.get('excursion_diff'),
                    'unit': u, 'status': 'info', 'signed': True,
                    'detail': "Difference in side-to-side knee travel (+ = left moves more). At the top / 3 o'clock / "
                              f"bottom the left knee sits {sym.get('tdc_diff') or 0:+.0f} / "
                              f"{sym.get('power_diff') or 0:+.0f} / {sym.get('bdc_diff') or 0:+.0f} {u} "
                              "further in than the right."})
    for side in LEGS:
        leg = legs.get(side)
        if not leg:
            continue
        out.append({'key': f'excursion_{side}', 'label': f'{_side(side)} knee lateral travel',
                    'value': leg['excursion'], 'unit': u, 'ci': leg.get('excursion_ci'), 'status': 'info',
                    'detail': "Peak-to-peak side-to-side knee movement relative to the hip–ankle line, from the "
                              "fitted stroke. Riders range from about 2 to 8 cm; it isn't graded, so compare it "
                              "with your own fits before and after a change."})
        out.append({'key': f'shape_{side}', 'label': f'{_side(side)} knee in/out (TDC · 3 o\'clock · BDC)',
                    'value': [leg['at_tdc'], leg['at_power'], leg['at_bdc']], 'unit': u, 'status': 'info',
                    'signed': True,
                    'detail': "Offset from the hip–ankle line: + inward toward the top tube, − outward. "
                              f"Peak inward drift in the power phase: {leg.get('power_medial_max') or 0:+.0f} {u}; "
                              f"knee over the {leg.get('foot_ref', 'foot')} at 3 o'clock: "
                              f"{leg.get('knee_over_foot_90') or 0:+.0f} {u}."})
    if pel:
        out.append({'key': 'pelvic_rock', 'label': 'Pelvic rock (side to side)', 'value': pel.get('rock_deg'),
                    'unit': '°', 'status': pel.get('status', 'ok') if graded else 'info',
                    'detail': "Peak-to-peak roll of the hip line over the stroke. Seated riders roll only a few degrees; "
                              f"flagged above {PELVIC_ROCK_WATCH_DEG:.0f}°."})
        out.append({'key': 'pelvic_tilt', 'label': 'Average pelvic tilt', 'value': pel.get('tilt_deg'), 'unit': '°',
                    'status': 'info', 'signed': True,
                    'detail': "+ = left hip lower. Can reflect saddle sit, saddle alignment or a leg-length difference."
                              + (f" Height difference {pel['height_diff']:+.0f} {u}."
                                 if pel.get('height_diff') is not None else "")})
    if sway:
        out.append({'key': 'sway', 'label': 'Lateral sway (hips · shoulders)',
                    'value': [sway.get('hip'), sway.get('shoulder')], 'unit': u, 'status': 'info',
                    'detail': "Peak-to-peak side-to-side shift per stroke. Sideways pelvic shift has been studied as "
                              "a pain factor; a view from behind shows it best."})
    feet = {s: legs[s].get('ankle_travel') for s in LEGS if legs.get(s)}
    if any(v is not None for v in feet.values()):
        spacing = sway.get('ankle_spacing') if u == 'mm' else None
        out.append({'key': 'ankle', 'label': 'Ankle lateral travel (L · R)',
                    'value': [feet.get('left'), feet.get('right')], 'unit': u, 'status': 'info',
                    'detail': "The pedal holds the foot in place, so large ankle travel points to the foot rolling "
                              "on the pedal (or tracking noise)."
                              + (f" Ankle spacing {spacing:.0f} mm (context: one lab study found slightly better "
                                 "efficiency with narrower stances, 90–120 mm)." if spacing else "")})
    return out


def coach_notes(res):
    """Front-view counterpart of coach.coach_notes (knee tracking, not joint angles)."""
    finds = res.get('findings') or []
    lines = ["Front-view summary: how your knees track and how steady your pelvis is."]
    if any(f['key'] == 'refilm' for f in finds):
        f = next(f for f in finds if f['key'] == 'refilm')
        lines.append(f"{f['title']}. {f['detail']}")
    elif not res.get('recommendations'):
        lines.append("Your knees track evenly left to right and nothing stands out. Knee paths vary a lot between "
                     "riders, so keep this fit as your baseline and re-film after any cleat, insole or saddle "
                     "change to compare.")
    else:
        lines.append("What stands out, most important first:")
        for i, r in enumerate(res['recommendations'], 1):
            lines.append(f"{i}. {r['title']}. {r['detail']}")
    lines.append("Change one thing at a time, ride with it for a few days, then re-film from the same spot. "
                 "Left/right differences and before/after changes mean more than any single number, and comfort "
                 "and pain-free riding come first.")
    return "\n\n".join(lines)


def score_front(res, profile_key, flexibility='average', pains=()):
    """Front-view equivalent of engine.score_result: findings, plan and profile labels (no angle score)."""
    res['profile'] = profile_key
    res['profile_name'] = fp.PROFILES[profile_key]['name']
    res['rider'] = dict(res.get('rider') or {}, flexibility=flexibility, pains=list(pains or ()))
    fr = res.get('frontal') or {}
    problems = capture_problems(res)
    res['findings'] = findings(fr, pains, problems)
    res['recommendations'] = recommendations_from(res['findings'])
    res['checks'] = checks(fr, graded=not problems)
    res['score'] = None
    res.setdefault('metrics', {})
    res.setdefault('statuses', {})
    res.setdefault('ranges', {k: list(v) for k, v in fp.personalize(profile_key, flexibility, pains)[0].items()})
    return res


# --------------------------------------------------------------------------- #
# Drawing
# --------------------------------------------------------------------------- #
C_LEFT = (60, 200, 245)     # amber (BGR)
C_RIGHT = (235, 170, 80)    # blue
LEG_BGR = {'left': C_LEFT, 'right': C_RIGHT}
BONES = [('left_shoulder', 'right_shoulder'), ('left_hip', 'right_hip'),
         ('left_shoulder', 'left_hip'), ('right_shoulder', 'right_hip'),
         ('left_hip', 'left_knee'), ('left_knee', 'left_ankle'), ('left_ankle', 'left_toe'),
         ('right_hip', 'right_knee'), ('right_knee', 'right_ankle'), ('right_ankle', 'right_toe')]


def _paths_px(fits):
    """Fitted knee path per leg in image pixels (closed loop)."""
    grid = np.arange(0, 361, 4.0)
    out = {}
    for side, f in fits.items():
        if f.get('kx') and f.get('ky'):
            out[side] = np.column_stack([kin.eval_harmonic(f['kx']['coef'], grid),
                                         kin.eval_harmonic(f['ky']['coef'], grid)])
    return out


def draw_front(img, lm, paths, focus=None, title=None, note=None):
    scale = max(0.5, min(1.4, max(img.shape[:2]) / 1100.0))
    thick = max(2, int(3 * scale))
    for side, pts in paths.items():
        p = np.round(pts).astype(np.int32)
        cv2.polylines(img, [p], False, (16, 13, 12), thick + 4, cv2.LINE_AA)
        cv2.polylines(img, [p], False, LEG_BGR[side], thick if side == focus else max(1, thick - 1), cv2.LINE_AA)
    if focus and all(k in lm for k in (f'{focus}_hip', f'{focus}_ankle')):
        a, b = engine._pt(lm[f'{focus}_hip']), engine._pt(lm[f'{focus}_ankle'])
        n = 18
        for i in range(0, n, 2):   # dashed hip-ankle reference line
            p = (a[0] + (b[0] - a[0]) * i // n, a[1] + (b[1] - a[1]) * i // n)
            q = (a[0] + (b[0] - a[0]) * (i + 1) // n, a[1] + (b[1] - a[1]) * (i + 1) // n)
            cv2.line(img, p, q, (255, 255, 255), max(1, thick // 2), cv2.LINE_AA)
    for a, b in BONES:
        if a in lm and b in lm:
            cv2.line(img, engine._pt(lm[a]), engine._pt(lm[b]), engine.C_BONE, thick, cv2.LINE_AA)
    for k, v in lm.items():
        side = k.split('_')[0]
        cv2.circle(img, engine._pt(v), int(7 * scale), (16, 13, 12), -1, cv2.LINE_AA)
        cv2.circle(img, engine._pt(v), int(5 * scale), LEG_BGR.get(side, engine.C_JOINT), -1, cv2.LINE_AA)
    if title:
        engine._label(img, title, (int(18 * scale), int(40 * scale)), (255, 255, 255), 0.8 * scale)
    if note:
        engine._label(img, note, (int(18 * scale), int(80 * scale)), LEG_BGR.get(focus, (255, 255, 255)), 0.65 * scale)
    return img


def _nice_step(span, max_ticks):
    """Smallest 1/2/5 x 10^k step giving at most max_ticks ticks over span."""
    span = max(float(span), 1e-9)
    base = 10 ** np.floor(np.log10(span / max_ticks))
    for m in (1, 2, 5, 10):
        if span / (m * base) <= max_ticks:
            return float(m * base)
    return float(10 * base)


def render_trace_panel(fr, width=1400):
    """The classic front-view knee trace (both legs) as a static panel for the PDF and key frames."""
    trace = fr.get('trace') or {}
    W, H = width, int(width * 0.55)
    img = np.full((H, W, 3), posture._BG, np.uint8)
    u = trace.get('unit', fr.get('unit', 'mm'))
    sides = [s for s in LEGS if s in trace]
    if not sides:
        posture._text(img, 'Knee path not available', (W // 2, H // 2), 0.8, posture._TXT, 1, 'c')
        return img
    xs = [v for s in sides for v in trace[s]['x'] + trace[s]['samples']['x'] if v is not None]
    ys = [v for s in sides for v in trace[s]['y'] + trace[s]['samples']['y'] if v is not None]
    pad = 90
    x0, x1, y0, y1 = pad, W - pad, 80, H - 70
    posture._frame(img, x0, y0, x1, y1, 'Knee path, seen from the front')
    span_x = max(max(abs(v) for v in xs) * 1.1, 1e-6)
    ylo, yhi = min(ys), max(ys)
    span_y = max(yhi - ylo, 1e-6) * 1.15
    # equal scaling on both axes so the loops keep their true shape
    k = min((x1 - x0) / (2 * span_x), (y1 - y0) / span_y)
    cxp, cyp = (x0 + x1) / 2, (y0 + y1) / 2
    ymid = (ylo + yhi) / 2
    P = lambda x, y: (int(cxp + x * k), int(cyp - (y - ymid) * k))  # noqa: E731
    cv2.line(img, (int(cxp), y0), (int(cxp), y1), posture._GRID, 1, cv2.LINE_AA)
    posture._text(img, 'bike centre line', (int(cxp) + 6, y1 - 8), 0.42, posture._MUTED)
    step = _nice_step(span_x, 5)
    v = step
    while v < span_x:
        for sgn in (-1, 1):
            xx = P(sgn * v, ymid)[0]
            cv2.line(img, (xx, y1), (xx, y1 + 5), posture._MUTED, 1)
            posture._text(img, f"{sgn * v:g}", (xx, y1 + 20), 0.38, posture._MUTED, 1, 'c')
        v += step
    posture._text(img, f"lateral ({'mm' if u == 'mm' else '% hip width'}) - rider's right | rider's left",
                  (int(cxp), H - 20), 0.42, posture._MUTED, 1, 'c')
    for side in sides:
        col = LEG_BGR[side]
        for x, y in zip(trace[side]['samples']['x'], trace[side]['samples']['y']):
            if x is not None and y is not None:
                cv2.circle(img, P(x, y), 2, tuple(int(c * 0.55) for c in col), -1, cv2.LINE_AA)
        pts = np.array([P(x, y) for x, y in zip(trace[side]['x'], trace[side]['y']) if x is not None and y is not None],
                       np.int32)
        if len(pts) > 2:
            cv2.polylines(img, [pts], True, col, 3, cv2.LINE_AA)
            cv2.circle(img, tuple(pts[0]), 7, col, -1, cv2.LINE_AA)
            posture._text(img, 'TDC', (pts[0][0] + 10, pts[0][1] - 6), 0.42, posture._TXT)
        leg = (fr.get('legs') or {}).get(side) or {}
        lab = f"{_side(side)}: {leg.get('excursion') or 0:.0f} {'mm' if u == 'mm' else '%'} side to side"
        # the trace is drawn as seen from the front: rider's left on the right
        lx = x1 - 20 if side == 'left' else x0 + 20
        posture._text(img, lab, (lx, y0 + 30), 0.55, col, 1, 'r' if side == 'left' else 'l')
    return img


# --------------------------------------------------------------------------- #
# Video entry point
# --------------------------------------------------------------------------- #
def _frontal_ratio(frames):
    """Shoulder width / torso length (median). ~1 for a frontal view, <= 0.35 side-on."""
    vals = []
    for f in frames[:: max(1, len(frames) // 60)]:
        need = ('left_shoulder', 'right_shoulder', 'left_hip', 'right_hip')
        if all(k in f for k in need):
            sep = np.hypot(f['left_shoulder'][0] - f['right_shoulder'][0], f['left_shoulder'][1] - f['right_shoulder'][1])
            ms = np.add(f['left_shoulder'][:2], f['right_shoulder'][:2]) / 2
            mh = np.add(f['left_hip'][:2], f['right_hip'][:2]) / 2
            torso = np.linalg.norm(ms - mh)
            if torso > 1:
                vals.append(sep / torso)
    return float(np.median(vals)) if vals else None


def quality_grade(det_rate, duration, ratio, r2s, lr, method):
    pts = 0
    pts += det_rate < 0.8
    pts += duration < 8
    pts += 2 * (ratio is not None and ratio < FRONTAL_RATIO_MIN)
    r2 = min([v for v in r2s if v is not None], default=None)
    pts += 2 * (r2 is not None and r2 < 0.6) + (r2 is not None and 0.6 <= r2 < 0.8)
    pts += lr is not None and abs(((lr - 180) + 180) % 360 - 180) > 40
    pts += 2 * (method != 'harmonic')
    return 'good' if pts == 0 else 'fair' if pts <= 2 else 'poor'


def analyze_front_video(path, profile_key=fp.DEFAULT_PROFILE, progress_cb=None, target_fps=30, max_seconds=45,
                        max_width=1280, backend='auto', crank_mm=172.5, rider_height_cm=None,
                        flexibility='average', pains=()):
    """Analyse a clip filmed from directly in front of (or behind) the rider. Same contract as engine.analyze_video."""
    def report(frac, msg, stage):
        if progress_cb:
            try:
                progress_cb(frac, msg, stage)
            except TypeError:
                progress_cb(frac, msg)

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise engine.AnalysisError("Unable to open this video. Export it as MP4 (H.264) and try again.")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if not np.isfinite(src_fps) or src_fps <= 1 or src_fps > 240:
        src_fps = 30.0
    total = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    total = max(0, int(total)) if np.isfinite(total) else 0
    stride = max(1, int(round(src_fps / float(target_fps))))
    max_src = int(max_seconds * src_fps) if max_seconds else None
    if max_src and total:
        total = min(total, max_src)

    frames, times, src_indices = [], [], []
    processed = detected = 0
    frame_size = None
    detector = None
    try:
        backend = engine.resolve_backend(backend)
        report(0.02, f"Loading {pb.BACKENDS[backend]['name']}", 'detect')
        try:
            detector = pb.make_backend(backend, mode='video')
        except Exception:
            if backend == 'mediapipe':
                raise
            backend = 'mediapipe'
            detector = pb.make_backend(backend, mode='video')
        src_idx, last_t = -1, -1.0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            src_idx += 1
            if max_src and src_idx >= max_src:
                break
            if src_idx % stride:
                continue
            pos_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            t = pos_ms / 1000.0 if pos_ms and pos_ms > 0 else src_idx / src_fps
            if int(t * 1000) <= int(last_t * 1000):
                t = last_t + stride / src_fps
            last_t = t
            frame = engine._resize(frame, max_width)
            frame_size = frame.shape[1], frame.shape[0]
            processed += 1
            raw = detector.process(frame, ts_ms=int(t * 1000)) or {}
            if backend == 'yolo-pose':
                # COCO feet are estimated for a side view; meaningless from the front
                raw = {k: v for k, v in raw.items() if not k.endswith(('_heel', '_toe'))}
            if raw:
                detected += 1
            frames.append(raw)
            times.append(t)
            src_indices.append(src_idx)
            if processed % 6 == 0:
                frac = (src_idx / total) if total else 0.5
                report(0.05 + 0.75 * min(frac, 1.0), f"Tracking rider · {t:.1f} s", 'track')
    finally:
        cap.release()
        if detector is not None:
            detector.close()

    duration = times[-1] - times[0] if len(times) > 1 else 0.0
    if processed == 0:
        raise engine.AnalysisError("The video is empty or unreadable. Export it as MP4 (H.264) and try again.")
    if detected == 0:
        raise engine.AnalysisError("No rider found. Film from directly in front of (or behind) the rider with "
                                   "hips, knees and feet in frame, in good light, then upload again.")

    report(0.84, "Matching left and right legs", 'model')
    fa = analyze_front(frames, times, rider_height_cm=rider_height_cm)
    tr, fr = fa['tracks'], fa['frontal']
    if not fr['legs'] and np.isfinite(tr['left_knee']).sum() < 10 and np.isfinite(tr['right_knee']).sum() < 10:
        raise engine.AnalysisError("The knees weren't visible clearly enough to measure. Film from directly in "
                                   "front of the rider with hips, knees and feet in view, then upload again.")
    report(0.9, "Modelling knee paths", 'model')

    det_rate = detected / float(processed)
    ratio = _frontal_ratio(frames)
    warnings = []
    if det_rate < 0.6:
        warnings.append(f"The rider was found in only {det_rate:.0%} of frames. Brighter, even light and a plain "
                        "background will make results steadier.")
    if duration < 8:
        warnings.append("The clip is shorter than 8 s. Record 20–30 s of steady pedalling for tighter results.")
    if ratio is not None and ratio < FRONTAL_RATIO_MIN:
        warnings.append("The camera doesn't look square to the front (or back) of the rider: the shoulders "
                        "overlap like a side view. Place the camera on the rider's centre line. If this is a side-on "
                        "clip, choose Side view instead.")
    if fa['method'] != 'harmonic':
        warnings.append("The pedal stroke couldn't be modelled from knee height, so knee paths aren't available. "
                        "Make sure both knees stay in frame and pedal steadily.")
    if not fr['scale'].get('mm_per_px'):
        warnings.append("No rider height was given, so distances are shown as a percentage of hip width "
                        "(the distance between the two hip points). Add your height for millimetres.")
    lr = (fr.get('phase') or {}).get('lr_offset_deg')
    if lr is not None and abs(((lr - 180) + 180) % 360 - 180) > 40:
        warnings.append("The two legs don't look half a stroke apart, so leg tracking may be confused. "
                        "Film with both legs clearly visible against a plain background.")
    if (fr.get('pelvis') or {}).get('camera_roll_suspected'):
        warnings.append("Hips and shoulders tilt the same way: check the camera is level before reading the "
                        "pelvic tilt.")
    if backend == 'yolo-pose':
        warnings.append("The Ultralytics engine has no foot points, so only the ankle is used for foot stability.")

    # ---------------- Key frames ---------------- #
    report(0.93, "Rendering key frames", 'report')
    snaps = {}
    paths = _paths_px(fa['fits'])
    legs = fr.get('legs') or {}
    u = fr.get('unit', 'mm')
    targets = []
    for side in LEGS:
        th = fa['theta'].get(side)
        if th is None or side not in legs:
            continue
        for key, deg, name, off in (('tdc', 0.0, 'top of stroke', legs[side]['at_tdc']),
                                    ('bdc', 180.0, 'bottom of stroke', legs[side]['at_bdc'])):
            diff = np.abs(((th - deg + 180) % 360) - 180)
            diff[~np.isfinite(tr[f'{side}_knee']).all(axis=1)] = np.inf
            if not np.isfinite(diff).any():
                continue
            # Prefer a frame near the middle of the clip among those close to the target phase
            near = np.where(diff <= max(6.0, float(np.nanmin(diff)) + 1))[0]
            n = int(near[np.argmin(np.abs(near - len(th) / 2))]) if len(near) else int(np.nanargmin(diff))
            where = 'inside' if (off or 0) >= 0 else 'outside'
            note = None if off is None else f"Knee {abs(off):.0f} {'mm' if u == 'mm' else '% hip width'} {where} the hip-ankle line"
            targets.append((f'{side[0]}{key}', n, f"{_side(side)} leg · {name}", side, note))
    cap = cv2.VideoCapture(path)
    try:
        for key, n, title, side, note in targets:
            cap.set(cv2.CAP_PROP_POS_FRAMES, src_indices[n])
            ok, img = cap.read()
            if not ok:
                continue
            img = engine._resize(img, max_width)
            lm = {j: tr[j][n] for j in OVERLAY_JOINTS if j in tr and np.all(np.isfinite(tr[j][n]))}
            draw_front(img, lm, paths, focus=side, title=title, note=note)
            snaps[key] = {'title': title, 'jpg': engine._to_jpeg(img, width=1100, quality=88), 'angles': {}}
    finally:
        cap.release()
    if fr.get('trace'):
        snaps['kneetrace'] = {'title': 'Knee paths (front view)', 'angles': {},
                              'jpg': engine._to_jpeg(render_trace_panel(fr), width=1400, quality=88)}

    # ---------------- Overlay track (normalised like the side view) ---------------- #
    fw, fh = frame_size
    joints_out = {j: [None if not np.all(np.isfinite(p)) else [round(p[0] / fw, 4), round(p[1] / fh, 4)]
                      for p in tr[j]] for j in OVERLAY_JOINTS if j in tr}
    lh, rh = tr['left_hip'], tr['right_hip']
    tilt = np.degrees(np.arctan2(lh[:, 1] - rh[:, 1], np.abs(lh[:, 0] - rh[:, 0])))
    th_l = fa['theta'].get('left')
    th_r = fa['theta'].get('right')
    track = {
        'view': 'front',
        'size': [fw, fh],
        't': [round(float(x), 3) for x in times],
        'theta': [None if not np.isfinite(v) else round(float(v), 1) for v in th_l] if th_l is not None else None,
        'theta_right': [None if not np.isfinite(v) else round(float(v), 1) for v in th_r] if th_r is not None else None,
        'joints': joints_out,
        'angles': {'pelvis': [None if not np.isfinite(v) else round(float(v), 1) for v in tilt]},
        'paths': {s: [[round(float(p[0]) / fw, 4), round(float(p[1]) / fh, 4)] for p in pts if np.all(np.isfinite(p))]
                  for s, pts in paths.items()},
        'camera': fr['camera'],
    }

    phase = fr.get('phase') or {}
    res = {
        'mode': 'front',
        'view': 'front',
        'backend': backend,
        'backend_name': pb.BACKENDS[backend]['name'],
        'method': fa['method'],
        'frontal': fr,
        'metrics': {},
        'statuses': {},
        'warnings': warnings,
        'snapshots': snaps,
        'track': track,
        'stroke': None,
        'biomech': {
            'cadence_rpm': phase.get('cadence_rpm'),
            'cycles_detected': phase.get('strokes', 0),
            'scale_source': fr['scale'].get('source'),
            'mm_per_px': fr['scale'].get('mm_per_px'),
            'phase_method': phase.get('method'),
        },
        'quality': {
            'grade': quality_grade(det_rate, duration, ratio, list((phase.get('r2') or {}).values()), lr, fa['method']),
            'detection_rate': det_rate,
            'frames_analysed': processed,
            'fps': fa['fps'],
            'duration_s': duration,
            'swaps_fixed': fr.get('swaps_fixed', 0),
            'frontal_ratio': ratio,
            'phase_r2': phase.get('r2'),
            'lr_offset_deg': lr,
        },
        'extra': {'duration_s': duration, 'frames_analysed': processed, 'detection_rate': det_rate,
                  'camera': fr['camera']},
        'rider': {'crank_mm': crank_mm, 'height_cm': rider_height_cm},
        'posture': None,
    }
    score_front(res, profile_key, flexibility, pains)
    report(1.0, "Done", 'report')
    return res


__all__ = ['analyze_front', 'analyze_front_video', 'score_front', 'findings', 'checks', 'coach_notes',
           'capture_problems', 'render_trace_panel']

if __name__ == '__main__':  # pragma: no cover - manual smoke test
    import json
    import sys
    r = analyze_front_video(sys.argv[1], rider_height_cm=float(sys.argv[2]) if len(sys.argv) > 2 else None)
    r['snapshots'] = {k: v['title'] for k, v in r['snapshots'].items()}
    print(json.dumps({k: r[k] for k in ('frontal', 'findings', 'quality', 'warnings', 'snapshots')}, indent=1,
                     default=str))
    os._exit(0)
