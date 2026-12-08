"""
Rider and bike measurements: turn the video's angles into an absolute, actionable fit.

Inputs (all optional):
    rider['inseam_cm']          barefoot, book pressed up firmly, floor to book top
    rider['crank_mm']           crank arm length
    bike['saddle_height_mm']    centre of the bottom bracket (BB) to the top of the saddle,
                                measured along the seat tube
    bike['saddle_setback_mm']   horizontal distance the saddle nose sits behind the BB
                                (negative = ahead of the BB, common on tri bikes)
    bike['bar_drop_mm']         saddle top to handlebar top (negative = bars above the saddle)
    bike['stem_mm']             stem length
    bike['reach_mm']            saddle nose to the centre of the handlebar

`assess(res)` writes res['bike_fit'] and is called at the end of engine.score_result, so it
runs for new jobs, photos and rescoring alike. The video measurement always takes precedence;
the inseam formulas below are a sanity band only.

Saddle-height methods (all heights converted to BB -> top of saddle):

* LeMond: 0.883 x inseam, BB to top of saddle. Attributed to Cyrille Guimard and published in
  G. LeMond & K. Gordis, "Greg LeMond's Complete Book of Bicycling" (Putnam, 1987).
* Hamley & Thomas 109%: 1.09 x inseam from the pedal axle to the top of the saddle with the crank
  in line with the seat tube (Hamley E.J., Thomas V., "Physiological and postural factors in the
  calibration of the bicycle ergometer", J Physiol 1967;191(2):55P-56P). Pedal-based, so the crank
  length is subtracted to get BB-based height. Gregor & Broker (1991, Exerc Sport Sci Rev 19:127-169)
  widened this to a 106-109% band. Peveler's comparison found no difference between LeMond and
  Hamley heights (Peveler W.W. et al., "Comparing methods for setting saddle height in trained
  cyclists", JEPonline 2005;8(1):51-55).
* Holmes method: 25-35 deg of knee flexion with the pedal at bottom dead centre, measured statically
  with a goniometer (Holmes J.C., Pruitt A.L., Whalen N.J., "Lower extremity overuse in bicycling",
  Clin Sports Med 1994;13(1):187-203). Riding adds ~5-6 deg of flexion over the static value
  (Farrell et al. 2003, Knee 10:103-109), so the dynamic equivalent is ~30-40 deg, i.e. a knee
  angle of 140-150 deg, which is the knee-extension target the video already uses
  (Ferrer-Roca V., Roig A., Galilea P., Garcia-Lopez J., "Influence of saddle height on lower limb
  kinematics in well-trained cyclists: static vs. dynamic evaluation in bike fitting",
  J Strength Cond Res 2012;26(11):3025-3029; the static/dynamic mapping, the 30-40 deg band and the
  regression below were read in the ISBS 2011 proceedings version, "Static versus dynamic evaluation
  in bike fitting: influence of saddle height on lower limb kinematics", Portuguese J Sport Sci
  11(Suppl 2):227-230).
* Ferrer-Roca regression: SH(cm, pedal axle to saddle top) = 22.1 + 0.896 x inseam(cm)
  - 0.15 x knee flexion(deg), fitted on 23 elite male road cyclists (R^2 = 0.937). Evaluated at the
  dynamic 30-40 deg band for their mean inseam (~84.5 cm) it gives 108.6-110.4% of inseam.

Why the video wins: 109% of inseam put the knee outside 25-35 deg in 73% of riders (Peveler W.W.,
Green J.M., "Effects of saddle height on economy and anaerobic power in well-trained cyclists",
J Strength Cond Res 2011;25(3):629-633; also Peveler 2008, JSCR 22(4):1355-1359), 106-109% didn't
guarantee 30-40 deg dynamically (Ferrer-Roca 2012), and a systematic review calls the methods "not
well established" and recommends the knee-angle method (Bini R., Hume P.A., Croft J.L., "Effects of
bicycle saddle height on knee injury risk and cycling performance", Sports Med 2011;41(6):463-476).

Crank length:

* Martin J.C., Spirduso W.W. (2001) "Determinants of maximal cycling power: crank length, pedaling
  rate and pedal speed", Eur J Appl Physiol 84(5):413-418: the optimum for maximal power was ~20% of
  leg length or 41% of tibia length, but power varied < 4% from 120 to 220 mm, and standard 170 mm
  cranks cost at most ~0.5% vs optimal. Power is not a reason to change; joint angles are.
* Small reductions in crank length lowered hip and knee flexion with no loss of power (Reynolds,
  Chidley, Briley, Outram, "The impact of minor crank length adjustments on lower body cycling
  kinematics", Sports Biomech 2025, doi:10.1080/14763141.2025.2511755).
* Inseam rule of thumb: 21-21.6% of inseam (K. Palm's 0.216 x inseam, used by L. Zinn): a fitter
  convention, shown only as a cross-check next to 20% of leg length. We take leg = LEG_PER_INSEAM x
  inseam (thigh + shank); Martin & Spirduso's own leg-length measure isn't stated in the sources we
  could read, so treat the lower bound as approximate.
* We suggest shorter cranks only when the closed hip angle or the knee bend at the top of the stroke
  is out of range, or the rider reports front-of-hip pain, and never longer cranks. The size comes
  from `crank_simulation`, which re-poses the measured leg on a shorter crank (saddle raised by the
  same amount so extension at the bottom is unchanged).

Handlebar drop: hamstring flexibility predicts how much drop riders run (Holliday W., Swart J.,
"Anthropometrics, flexibility and training history as determinants for bicycle configuration",
Sports Med Health Sci 2021;3(2):93-100). There's no numeric threshold, so it's context only.

Leg-length cross-check: Winter's segment proportions put thigh + shank (hip to ankle joint) at
0.491 x stature (kinematics.THIGH_SHANK_FRACTION_OF_HEIGHT). In ANSUR II (US Army, 2012; 4,082 men,
1,986 women) crotch height averages 0.4815 x stature (men) and 0.4802 (women), SD ~0.015. So thigh +
shank ~= 1.02 x inseam. The book-pressed cycling inseam reads ~1-2 cm above standing crotch height,
so the true ratio is likely ~1.0; LEG_PER_INSEAM keeps 1.02 and the check is tolerant (+/-12%).
Because the crotch-height-to-stature ratio varies by ~3% between people, a measured inseam is a
better scale reference than height, and kinematics.analyze prefers it when given.
"""
import math

import numpy as np

from src import fit_profiles as fp
from src import kinematics as kin

# ---------------------------------------------------------------- constants
LEMOND_FACTOR = 0.883
HAMLEY_FACTOR = 1.09
GREGOR_BAND = (1.06, 1.09)
HOLMES_STATIC_FLEX = (25, 35)      # deg knee flexion at BDC, static goniometer
DYNAMIC_FLEX = (30, 40)            # deg, the riding equivalent (Ferrer-Roca et al.)
LEG_PER_INSEAM = kin.LEG_PER_INSEAM
LEG_CHECK_TOL = 0.12
MARTIN_LEG_FRACTION = 0.20         # Martin & Spirduso 2001, of leg length
PALM_INSEAM_FRACTION = 0.216       # Palm / Zinn rule of thumb, of inseam
CRANK_SIZES = (145, 150, 155, 160, 162.5, 165, 167.5, 170, 172.5, 175, 177.5, 180)
FORMULA_TOLERANCE_MM = 10          # current height this close to the formula band counts as "within"
SEAT_TUBE_DEG = 73.0               # typical seat-tube angle: saddle raises move up and slightly back

# Accepted input ranges (validated server-side)
LIMITS = {
    'inseam_cm': (55.0, 110.0, "Enter an inseam between 55 and 110 cm."),
    'saddle_height_mm': (450.0, 1000.0, "Enter a saddle height between 450 and 1000 mm (centre of the bottom "
                                        "bracket to the top of the saddle)."),
    'saddle_setback_mm': (-80.0, 150.0, "Enter a saddle setback between -80 and 150 mm."),
    'bar_drop_mm': (-150.0, 250.0, "Enter a handlebar drop between -150 and 250 mm."),
    'stem_mm': (30.0, 160.0, "Enter a stem length between 30 and 160 mm."),
    'reach_mm': (300.0, 800.0, "Enter a saddle-to-bar reach between 300 and 800 mm."),
}
BIKE_KEYS = ('saddle_height_mm', 'saddle_setback_mm', 'bar_drop_mm', 'stem_mm', 'reach_mm')

SOURCES = [
    {'key': 'lemond', 'text': "LeMond G., Gordis K. Greg LeMond's Complete Book of Bicycling. Putnam, 1987."},
    {'key': 'hamley', 'text': "Hamley E.J., Thomas V. Physiological and postural factors in the calibration of the "
                              "bicycle ergometer. J Physiol 1967;191(2):55P-56P."},
    {'key': 'holmes', 'text': "Holmes J.C., Pruitt A.L., Whalen N.J. Lower extremity overuse in bicycling. "
                              "Clin Sports Med 1994;13(1):187-203."},
    {'key': 'ferrer', 'text': "Ferrer-Roca V., Roig A., Galilea P., Garcia-Lopez J. Influence of saddle height on "
                              "lower limb kinematics in well-trained cyclists: static vs. dynamic evaluation in "
                              "bike fitting. J Strength Cond Res 2012;26(11):3025-3029."},
    {'key': 'peveler', 'text': "Peveler W.W., Green J.M. Effects of saddle height on economy and anaerobic power in "
                               "well-trained cyclists. J Strength Cond Res 2011;25(3):629-633."},
    {'key': 'bini', 'text': "Bini R., Hume P.A., Croft J.L. Effects of bicycle saddle height on knee injury risk "
                            "and cycling performance. Sports Med 2011;41(6):463-476."},
    {'key': 'martin', 'text': "Martin J.C., Spirduso W.W. Determinants of maximal cycling power: crank length, "
                              "pedaling rate and pedal speed. Eur J Appl Physiol 2001;84(5):413-418."},
    {'key': 'reynolds', 'text': "Reynolds et al. The impact of minor crank length adjustments on lower body cycling "
                                "kinematics. Sports Biomech 2025. doi:10.1080/14763141.2025.2511755."},
    {'key': 'holliday', 'text': "Holliday W., Swart J. Anthropometrics, flexibility and training history as "
                                "determinants for bicycle configuration. Sports Med Health Sci 2021;3(2):93-100."},
]


# ---------------------------------------------------------------- inputs
def _num(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def validate(**vals):
    """Return an error message for the first out-of-range value, else None. None values are skipped."""
    for k, v in vals.items():
        if v is None or k not in LIMITS:
            continue
        lo, hi, msg = LIMITS[k]
        f = _num(v)
        if f is None or not lo <= f <= hi:
            return msg
    return None


def bike_dict(**vals):
    """The stored `bike` block (None for anything not measured)."""
    return {k: _num(vals.get(k)) for k in BIKE_KEYS}


# ---------------------------------------------------------------- saddle formulas
def lemond_mm(inseam_cm):
    """LeMond: 0.883 x inseam, BB to top of saddle (mm)."""
    return LEMOND_FACTOR * inseam_cm * 10.0


def hamley_mm(inseam_cm, crank_mm, factor=HAMLEY_FACTOR):
    """Hamley & Thomas: factor x inseam measured from the pedal axle; minus the crank = BB-based (mm)."""
    return factor * inseam_cm * 10.0 - crank_mm


def ferrer_roca_mm(inseam_cm, knee_flex_deg, crank_mm):
    """Ferrer-Roca et al. regression (pedal axle based, cm) converted to BB-based mm."""
    return (22.1 + 0.896 * inseam_cm - 0.15 * knee_flex_deg) * 10.0 - crank_mm


def saddle_formulas(inseam_cm, crank_mm=172.5):
    """Formula estimates of BB-to-saddle-top height. Returns (rows, band) where band = [lo, hi] mm."""
    if not inseam_cm:
        return [], None
    crank_mm = crank_mm or 172.5
    lemond = lemond_mm(inseam_cm)
    h_lo, h_hi = (hamley_mm(inseam_cm, crank_mm, f) for f in GREGOR_BAND)
    fr = [ferrer_roca_mm(inseam_cm, a, crank_mm) for a in DYNAMIC_FLEX[::-1]]  # 40 deg -> lower saddle
    rows = [
        {'key': 'lemond', 'name': 'LeMond (0.883 × inseam)', 'mm': round(lemond, 1), 'range': None,
         'source': 'lemond'},
        {'key': 'hamley', 'name': 'Hamley & Thomas (109% of inseam, minus crank)', 'mm': round(h_hi, 1),
         'range': [round(h_lo, 1), round(h_hi, 1)], 'note': '106–109% band (Gregor & Broker)', 'source': 'hamley'},
        {'key': 'ferrer', 'name': 'Ferrer-Roca (inseam and 30–40° knee bend)',
         'mm': round(sum(fr) / 2, 1), 'range': [round(fr[0], 1), round(fr[1], 1)], 'source': 'ferrer'},
    ]
    vals = [lemond, h_lo, h_hi]
    return rows, [round(min(vals), 1), round(max(vals), 1)]


def _verdict(value, band, tol=FORMULA_TOLERANCE_MM):
    if value is None or not band:
        return None
    lo, hi = band
    if value < lo - tol:
        return 'below'
    if value > hi + tol:
        return 'above'
    return 'within'


# ---------------------------------------------------------------- crank simulation
def _track_px(track, name):
    """(N, 2) pixel array for a normalised joint track (NaN where missing)."""
    fw, fh = track['size']
    pts = track['joints'].get(name) or []
    return np.array([[p[0] * fw, p[1] * fh] if p else [np.nan, np.nan] for p in pts], float)


def _two_link_knee(H, A, L1, L2, fwd):
    """Knee position for hip H and ankle A (two-link IK), on the forward side of the hip-ankle line."""
    v = A - H
    d = float(np.hypot(*v))
    d = min(max(d, abs(L1 - L2) + 1e-6), L1 + L2 - 1e-6)
    u = v / max(np.hypot(*v), 1e-9)
    a = (L1 ** 2 - L2 ** 2 + d ** 2) / (2 * d)
    hgt = math.sqrt(max(L1 ** 2 - a ** 2, 0.0))
    M = H + a * u
    perp = np.array([-u[1], u[0]])
    k1, k2 = M + hgt * perp, M - hgt * perp
    return k1 if (k1[0] - k2[0]) * fwd > 0 else k2


def crank_simulation(res, sizes=None):
    """
    Predict knee bend and the most-closed hip angle at the top of the stroke for other crank lengths.

    Uses the measured geometry: thigh and shank lengths, median hip and shoulder positions, the crank
    centre, and the foot's offset from the pedal at every crank angle (ankle minus modelled pedal,
    averaged in 10 deg bins, so ankling is kept). For a crank r' the saddle is raised by (r - r')
    along the seat tube so extension at the bottom is unchanged, then the leg is re-solved as a
    two-link chain around the whole stroke. The model's own prediction for the current crank is
    subtracted, so only the *change* is applied to the measured angles. Returns None when the fit
    has no usable track, scale or crank angle.
    """
    track = res.get('track') or {}
    bio = res.get('biomech') or {}
    metrics = res.get('metrics') or {}
    crank_mm = _num((res.get('rider') or {}).get('crank_mm')) or 172.5
    s, L1, L2 = bio.get('mm_per_px'), bio.get('thigh_px'), bio.get('shank_px')
    if (res.get('mode') != 'video' or not s or not L1 or not L2 or not track.get('theta')
            or not track.get('joints') or not track.get('size')
            or not metrics.get('knee_flex') or not metrics.get('hip_closed')):
        return None
    try:
        theta = np.array([np.nan if v is None else v for v in track['theta']], float)
        hip, sho, ank, ball = (_track_px(track, j) for j in ('hip', 'shoulder', 'ankle', 'ball'))
    except (TypeError, KeyError, ValueError, IndexError):
        return None
    if not (len(theta) == len(hip) == len(ank) == len(sho)):
        return None
    fwd = 1.0 if track.get('facing', 'right') == 'right' else -1.0
    fw, fh = track['size']
    crank = track.get('crank')
    if crank:
        C = np.array([crank['cx'] * fw, crank['cy'] * fh])
    else:
        ok = np.all(np.isfinite(ball), axis=1)
        if ok.sum() < 20:
            return None
        C = np.median(ball[ok], axis=0)
    r = crank_mm / s

    def pedal(th, rr):
        t = np.radians(th)
        return np.stack([C[0] + fwd * rr * np.sin(t), C[1] - rr * np.cos(t)], axis=-1)

    ok = np.isfinite(theta) & np.all(np.isfinite(ank), axis=1)
    if ok.sum() < 30:
        return None
    H0 = np.nanmedian(hip, axis=0)
    S0 = np.nanmedian(sho, axis=0)
    if not (np.all(np.isfinite(H0)) and np.all(np.isfinite(S0))):
        return None
    # Foot offset (ankle - pedal) by crank angle, 10-degree bins, empty bins from the overall mean
    off_all = ank[ok] - pedal(theta[ok], r)
    bins = (theta[ok] // 10).astype(int) % 36
    mean_off = off_all.mean(axis=0)
    offs = np.array([off_all[bins == b].mean(axis=0) if np.any(bins == b) else mean_off for b in range(36)])
    grid = np.arange(0, 360, 5.0)
    off_g = offs[(grid // 10).astype(int) % 36]
    tube = np.array([-fwd * math.cos(math.radians(SEAT_TUBE_DEG)), -math.sin(math.radians(SEAT_TUBE_DEG))])

    def model(rr):
        lift = (r - rr) * tube  # px: saddle raised by the crank shortening, along the seat tube
        H, S = H0 + lift, S0 + lift
        A = pedal(grid, rr) + off_g
        knees, hips = [], []
        for a in A:
            d = float(np.hypot(*(a - H)))
            knees.append(kin.knee_for_reach(L1, L2, min(d, L1 + L2)))
            K = _two_link_knee(H, a, L1, L2, fwd)
            hips.append(float(kin.angle3(S, H, K)))
        return min(knees), min(hips)

    k0, h0 = model(r)
    kf, hc = metrics['knee_flex'], metrics['hip_closed']
    sizes = sizes or sorted({c for c in CRANK_SIZES if crank_mm - 20 <= c <= crank_mm + 5} | {crank_mm})
    rows = []
    for c in sizes:
        k, hp = model(c / s)
        rows.append({'crank_mm': c, 'saddle_change_mm': round(crank_mm - c, 1),
                     'knee_flex': round(kf + (k - k0), 1), 'hip_closed': round(hc + (hp - h0), 1)})
    return rows


# ---------------------------------------------------------------- crank advice
def _std_size_at_most(mm):
    sizes = [c for c in CRANK_SIZES if c <= mm + 1e-6]
    return sizes[-1] if sizes else CRANK_SIZES[0]


def crank_advice(res, sim=None):
    """
    Cautious crank-length guidance. Suggests shorter cranks only when the closed hip angle or the
    knee bend at the top of the stroke is below its target, or the rider reports front-of-hip pain.
    Never longer. The inseam rules of thumb are shown as a cross-check, not a trigger.
    """
    rider = res.get('rider') or {}
    crank_mm = _num(rider.get('crank_mm')) or 172.5
    inseam = _num(rider.get('inseam_cm'))
    metrics = res.get('metrics') or {}
    ranges = res.get('ranges') or {}
    pains = set(rider.get('pains') or ())

    guide = None
    if inseam:
        guide = [round(MARTIN_LEG_FRACTION * LEG_PER_INSEAM * inseam * 10, 1),
                 round(PALM_INSEAM_FRACTION * inseam * 10, 1)]

    hc = metrics.get('hip_closed') or None
    kf = metrics.get('knee_flex') or None
    ke = metrics.get('knee_ext') or None
    reasons, need = [], {}
    # Same margins as the plan's own hip and knee items, so a sub-degree shortfall never means new cranks
    if hc is not None and 'hip_closed' in ranges and hc < ranges['hip_closed'][0] - 2:
        lo, hi = ranges['hip_closed']
        reasons.append(f"your hip closes to {hc:.0f}° at the top of the stroke (target {lo:g}–{hi:g}°)")
        need['hip_closed'] = lo
    ke_ok = ke is not None and 'knee_ext' in ranges and ranges['knee_ext'][0] - 3 <= ke <= ranges['knee_ext'][1] + 3
    if kf is not None and 'knee_flex' in ranges and kf < ranges['knee_flex'][0] - 3 and ke_ok:
        lo, hi = ranges['knee_flex']
        reasons.append(f"your knee closes to {kf:.0f}° at the top (target {lo:g}–{hi:g}°) with saddle height "
                       "about right")
        need['knee_flex'] = lo
    if 'hip' in pains:
        reasons.append("you get front-of-hip pain, which a closed hip at the top of the stroke can cause")

    out = {'current_mm': crank_mm, 'guide_mm': guide, 'reasons': reasons, 'suggest_mm': None,
           'status': 'ok', 'sim': sim, 'enough': None, 'gain': None}
    if guide:
        if crank_mm > guide[1] + 5:
            out['guide_note'] = (f"Your {crank_mm:g} mm cranks are longer than the inseam rules of thumb "
                                 f"({guide[0]:.0f}–{guide[1]:.0f} mm).")
        elif crank_mm < guide[0] - 5:
            out['guide_note'] = (f"Your {crank_mm:g} mm cranks are shorter than the inseam rules of thumb "
                                 f"({guide[0]:.0f}–{guide[1]:.0f} mm). That's fine: shorter cranks cost little power.")
        else:
            out['guide_note'] = (f"Your {crank_mm:g} mm cranks fit the inseam rules of thumb "
                                 f"({guide[0]:.0f}–{guide[1]:.0f} mm).")

    if not reasons:
        out['summary'] = (f"No clear reason to change your {crank_mm:g} mm cranks. Within about ±10 mm, crank length "
                          "barely changes power (Martin & Spirduso 2001), so change it for joint angles or comfort, "
                          "not speed.")
        return out

    out['status'] = 'consider'
    shorter = [row for row in (sim or []) if row['crank_mm'] < crank_mm and crank_mm - row['crank_mm'] <= 15]
    pick = None
    if shorter and need:
        # Longest crank (smallest change) whose predicted angles reach the targets
        for row in sorted(shorter, key=lambda x: -x['crank_mm']):
            if all(row[k] >= lo for k, lo in need.items()):
                pick = row
                break
        out['enough'] = pick is not None
        if pick is None:
            pick = min(shorter, key=lambda x: abs(crank_mm - x['crank_mm'] - 10))
    suggest = pick['crank_mm'] if pick else _std_size_at_most(crank_mm - 5)
    out['suggest_mm'] = suggest
    if pick:
        out['gain'] = {'knee_flex': pick['knee_flex'], 'hip_closed': pick['hip_closed']}
    delta = crank_mm - suggest
    text = (f"Consider trying {suggest:g} mm cranks ({delta:g} mm shorter): " + "; ".join(reasons)
            + f". Raise the saddle by the same {delta:g} mm so leg extension at the bottom stays the same.")
    if pick:
        text += (f" The simulation predicts about {pick['knee_flex']:.0f}° of knee bend and a {pick['hip_closed']:.0f}° "
                 "hip angle at the top")
        text += "." if out['enough'] in (True, None) else ", which may not be enough on its own: also check bar height."
    out['summary'] = text
    return out


# ---------------------------------------------------------------- assessment
def saddle_step(res):
    """Signed saddle change (mm) the plan recommends, using the same clamp as the plan text."""
    metrics = res.get('metrics') or {}
    ke = metrics.get('knee_ext')
    ranges = res.get('ranges') or {}
    if not ke or 'knee_ext' not in ranges:
        return None
    return fp.saddle_step_mm(ke, ranges['knee_ext'], (res.get('biomech') or {}).get('saddle_adj_mm'))


def leg_check(biomech, inseam_cm):
    """Compare video thigh + shank with inseam (skipped when the scale came from the inseam itself)."""
    bio = biomech or {}
    if not inseam_cm or not bio.get('thigh_mm') or not bio.get('shank_mm'):
        return None
    leg = bio['thigh_mm'] + bio['shank_mm']
    src = str(bio.get('scale_source') or '')
    if src.startswith('inseam'):
        # 'inseam (84 cm)': the scale was set at analysis time; an inseam edited since needs checking
        try:
            used = float(src.split('(')[1].split()[0])
        except (IndexError, ValueError):
            used = None
        if used is not None and abs(used - inseam_cm) < 0.05:
            return {'status': 'scaled', 'leg_mm': round(leg, 0),
                    'text': f"Millimetres are scaled from your {inseam_cm:g} cm inseam."}
    expect = LEG_PER_INSEAM * inseam_cm * 10
    ratio = leg / expect
    ok = abs(ratio - 1) <= LEG_CHECK_TOL
    text = (f"Video thigh + shank {leg:.0f} mm vs about {expect:.0f} mm expected from your inseam "
            f"({(ratio - 1) * 100:+.0f}%). ")
    text += ("Consistent: the millimetre scale looks right." if ok else
             "That's a big gap: check your inseam and height, or film side-on so the leg isn't foreshortened. "
             "Millimetre values may be off by a similar share.")
    if bio.get('scale_source'):
        text += " Re-analyse the video with your inseam to scale from it."
    return {'status': 'ok' if ok else 'warn', 'leg_mm': round(leg, 0), 'expected_mm': round(expect, 0),
            'ratio': round(ratio, 3), 'text': text}


def assess(res):
    """Build res['bike_fit'] from res['rider'], res['bike'], metrics and biomech. Safe on old sessions."""
    rider = res.get('rider') or {}
    bike = res.get('bike') or {}
    inseam = _num(rider.get('inseam_cm'))
    crank = _num(rider.get('crank_mm')) or 172.5
    current = _num(bike.get('saddle_height_mm'))
    metrics = res.get('metrics') or {}
    ranges = res.get('ranges') or {}
    bio = res.get('biomech') or {}
    video = res.get('mode') == 'video'

    rows, band = saddle_formulas(inseam, crank)
    ke = metrics.get('knee_ext') or None
    step = saddle_step(res) if video else None
    adj_raw = bio.get('saddle_adj_mm') if video else None
    target = None
    if current is not None and step is not None:
        target = current + step
    capped = bool(step) and adj_raw is not None and abs(adj_raw) > fp.MAX_SINGLE_SADDLE_CHANGE_MM
    video_block = None
    if ke:
        flex = 180.0 - ke
        video_block = {
            'knee_ext': round(ke, 1), 'knee_flex_bdc': round(flex, 1),
            'holmes_static': list(HOLMES_STATIC_FLEX), 'dynamic_band': list(DYNAMIC_FLEX),
            'target_knee': list(ranges.get('knee_ext', ())),
            'in_dynamic_band': DYNAMIC_FLEX[0] <= flex <= DYNAMIC_FLEX[1],
            'step_mm': None if step is None else round(step, 1),
            'adj_raw_mm': None if adj_raw is None else round(adj_raw, 1),
            'capped': capped,
        }
    try:
        sim = crank_simulation(res)
    except Exception:  # pragma: no cover - never let the optional simulator break scoring
        sim = None

    out = {
        'inputs': {'inseam_cm': inseam, 'crank_mm': crank, 'saddle_height_mm': current,
                   **{k: _num(bike.get(k)) for k in BIKE_KEYS if k != 'saddle_height_mm'}},
        'formulas': rows,
        'formula_band_mm': band,
        'current_vs_formulas': _verdict(current, band),
        'video': video_block,
        'target_saddle_mm': None if target is None else round(target, 0),
        'target_vs_formulas': _verdict(target, band),
        'leg_check': leg_check(bio, inseam),
        'crank': crank_advice(res, sim) if metrics else None,
        'sources': SOURCES,
    }
    out['notes'] = _notes(out, rider.get('flexibility'))
    out = _finite(out)
    res['bike_fit'] = out
    return out


def _finite(obj):
    """Plain Python values with NaN/inf as None, so the block is always strict JSON."""
    if isinstance(obj, dict):
        return {k: _finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_finite(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return float(obj) if math.isfinite(obj) else None
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def _notes(bf, flexibility=None):
    """Plain-language summary lines for the card and the PDF."""
    notes = []
    inp = bf['inputs']
    cur = inp['saddle_height_mm']
    band = bf['formula_band_mm']
    v = bf['video'] or {}
    tgt = bf['target_saddle_mm']
    if cur is not None and tgt is not None:
        if v.get('step_mm') == 0:
            notes.append(f"Keep your saddle at {cur:.0f} mm: your knee extension is already in range.")
        else:
            verb = 'Raise' if tgt > cur else 'Lower'
            notes.append(f"{verb} your saddle from {cur:.0f} mm to about {tgt:.0f} mm "
                         "(centre of the bottom bracket to the top of the saddle)"
                         + (", as a first step. Re-film after." if v.get('capped') else "."))
    if band:
        lo, hi = band
        if cur is not None:
            rel = bf['current_vs_formulas']
            notes.append(f"Inseam formulas suggest {lo:.0f}–{hi:.0f} mm; your saddle is "
                         + {'within': 'inside that range.', 'below': 'below it.', 'above': 'above it.'}[rel])
            if abs(cur - (lo + hi) / 2) > 60:
                notes.append("That's a large gap. Check you measured from the centre of the bottom bracket "
                             "to the top of the saddle, along the seat tube.")
        else:
            notes.append(f"Inseam formulas suggest a saddle height of about {lo:.0f}–{hi:.0f} mm.")
        if tgt is not None and bf['target_vs_formulas'] != 'within':
            notes.append("The video target sits outside the formula range. Go with the video: it measures your "
                         "actual knee angle, while the formulas ignore foot, shoe, pedal and saddle differences.")
    drop = inp.get('bar_drop_mm')
    if drop is not None and drop > 0 and flexibility == 'limited':
        notes.append(f"Your bars sit {drop:.0f} mm below the saddle. Hamstring flexibility predicts how much drop "
                     "riders can hold (Holliday & Swart 2021), so with limited flexibility, raise the bars if your "
                     "back or neck complains.")
    return notes


def annotate_recommendations(recs, bike_fit):
    """Add absolute targets (saddle height, stem length) to the matching plan items (in place)."""
    bf = bike_fit or {}
    inp = bf.get('inputs') or {}
    tgt, cur = bf.get('target_saddle_mm'), inp.get('saddle_height_mm')
    stem = inp.get('stem_mm')
    for r in recs:
        title = r.get('title', '')
        if (tgt is not None and cur is not None and tgt != cur and r.get('metric') == 'knee_ext'
                and title.startswith(('Raise your saddle', 'Lower your saddle')) and 'target_mm' not in r):
            r['title'] = f"{title} (to about {tgt:.0f} mm)"
            r['detail'] = (f"{r['detail']} Your saddle is at {cur:.0f} mm now, so set it to about {tgt:.0f} mm "
                           "from the centre of the bottom bracket to the top of the saddle.")
            r['target_mm'] = tgt
        elif stem and r.get('metric') == 'shoulder' and title in ('Reach looks short', 'Reach looks long'):
            new = stem + 10 if title.endswith('short') else stem - 10
            r['detail'] = f"{r['detail']} With your {stem:g} mm stem, that means trying a {new:g} mm stem."
    return recs


def crank_recommendation(bike_fit):
    """A low-priority plan item when shorter cranks have a clear reason (or None)."""
    c = (bike_fit or {}).get('crank') or {}
    if c.get('status') != 'consider':
        return None
    return {'priority': 3, 'metric': None, 'title': f"Consider {c['suggest_mm']:g} mm cranks",
            'detail': c['summary'] + " It's an optional change: small reductions keep power the same "
                                     "(Martin & Spirduso 2001; Reynolds et al. 2025)."}
