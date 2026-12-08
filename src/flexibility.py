"""
Measured flexibility tests: an alternative to the self-reported flexibility answer.

Holliday & Swart 2021 (Sports Med Health Sci 3(2):93-100, doi:10.1016/j.smhs.2021.02.007) found that
hamstring length (knee extension angle test) and lumbar flexion (modified Schober test) predict saddle
height, and hamstring length predicts handlebar drop. OpenVelo measures two of their tests from one
side-on photo each, plus a typed-in Schober value:

- Active knee extension (AKE) test: lying on your back, hold the thigh at 90 deg of hip flexion and
  straighten the knee as far as you can (Gajdosik & Lusin 1983). Reported as the knee extension
  deficit, 180 deg minus the hip-knee-ankle angle. Over 20 deg is the conventional cut-off for tight
  hamstrings on the active test (cut-offs in the literature range 15-60 deg; Yildirim 2018 measured
  33.0 deg for men and 23.4 deg for women). Within 10 deg of straight is Holliday & Swart's benchmark
  for good flexibility (their test was passive, so for an active test this band is derived).
- Standing toe touch (fingertip to floor): bend forward with straight knees, arms and fingers hanging
  straight down. No published cut-offs: the bands mirror the self-report wording (can't reach the
  toes / fingertips reach the toes / palms on the floor) and Holliday & Swart's cyclists, who averaged
  -0.2 +/- 9.6 cm (on a 20 cm box, negative = past the box top). Heuristic.
- Modified Schober: marks 5 cm below and 10 cm above the lumbosacral junction (Macrae & Wright 1969);
  an increase under 5 cm on bending is the conventional sign of restricted lumbar flexion. One-sided
  here: it can only move the result toward "limited" (the 5 cm cut-off has many false positives,
  Taheri 2024).

Precedence: a valid knee extension test decides the category; without one, a valid toe touch; without
either, the self-report. A Schober increase under 5 cm then moves the result one step toward limited.
Nothing here is stored on its own: values reach a fit only via create_job / rescore (rider.flexibility_test).
"""
import base64
import math

import cv2
import numpy as np

from src import core, engine
from src import fit_profiles as fp
from src import pose_backends as pb

TESTS = {
    'kea': {
        'label': 'Knee extension test',
        'short': 'knee extension',
        'what': 'Hamstring length',
    },
    'toe_touch': {
        'label': 'Toe touch',
        'short': 'toe touch',
        'what': 'Hamstrings and lower back together',
    },
}

# Knee extension deficit (deg): <= FLEXIBLE is flexible, > LIMITED is limited, between is average.
KEA_LIMITED_DEG = 20      # conventional active-test cut-off for hamstring tightness
KEA_FLEXIBLE_DEG = 10     # Holliday & Swart 2021 benchmark ("within 10 deg of full extension"), derived
KEA_HIP_TOL_DEG = 15      # the thigh must be within this of 90 deg hip flexion for a valid test
KEA_FLAT_MAX_DEG = 30     # trunk and the other thigh must lie within this of horizontal (supine, other leg flat)
# Fingertip-to-floor (cm, + = fingertips above the floor). Heuristic, see module docstring.
FTF_LIMITED_CM = 5        # fingertips more than 5 cm above the floor: can't reach the toes
FTF_FLEXIBLE_CM = -10     # reach 10 cm past the floor or more (palms on the floor)
TOE_KNEE_MIN_DEG = 165    # knees must be straight
TOE_MIN_HIP_FLEX_DEG = 45  # otherwise it isn't a forward bend
# Modified Schober increase (cm): under this is restricted lumbar flexion.
SCHOBER_NORMAL_CM = 5.0
SCHOBER_MAX_CM = 12.0     # anything larger is almost certainly the total stretched distance (15 + increase)

# Anthropometric segment lengths as fractions of standing height (Drillis & Contini, via Winter 2009)
SHANK_PER_HEIGHT = 0.246  # knee to ankle
HAND_PER_HEIGHT = 0.108   # wrist to middle fingertip
ANKLE_PER_HEIGHT = 0.039  # ankle joint height above the floor
DEFAULT_HEIGHT_CM = 175.0

CONF = 0.5                # joints below this visibility count as not seen
SIDE_ON_MAX = 0.35        # shoulder separation / torso length above this: camera not side-on

ORDER = ['limited', 'average', 'flexible']

SOURCES = {
    'holliday': "Holliday W, Swart J. Anthropometrics, flexibility and training history as determinants for "
                "bicycle configuration. Sports Med Health Sci 2021;3(2):93-100. doi:10.1016/j.smhs.2021.02.007",
    'gajdosik': "Gajdosik R, Lusin G. Hamstring muscle tightness: reliability of an active-knee-extension test. "
                "Phys Ther 1983;63(7):1085-1090",
    'yildirim': "Yildirim MS, Tuna F, Demirbag Kabayel D, Sut N. The cut-off values for the diagnosis of hamstring "
                "shortness and related factors. Balkan Med J 2018;35(5):388-393",
    'olivencia': "Olivencia O, et al. The reliability and minimal detectable change of the Ely and active knee "
                 "extension tests. Int J Sports Phys Ther 2020 (AKE MDC95 = 12 deg)",
    'macrae': "Macrae IF, Wright V. Measurement of back movement. Ann Rheum Dis 1969;28(6):584-589",
    'taheri': "Taheri N, et al. Schober test is not a valid assessment tool for lumbar mobility. "
              "Sci Rep 2024;14. doi:10.1038/s41598-024-54787-2",
}


def config():
    """Thresholds for the browser (it previews the result; the server recomputes it on save)."""
    return {
        'kea': {'limited_above_deg': KEA_LIMITED_DEG, 'flexible_at_most_deg': KEA_FLEXIBLE_DEG,
                'hip_tolerance_deg': KEA_HIP_TOL_DEG, 'flat_max_deg': KEA_FLAT_MAX_DEG},
        'toe_touch': {'limited_above_cm': FTF_LIMITED_CM, 'flexible_at_most_cm': FTF_FLEXIBLE_CM,
                      'knee_min_deg': TOE_KNEE_MIN_DEG, 'min_hip_flexion_deg': TOE_MIN_HIP_FLEX_DEG},
        'schober': {'normal_min_cm': SCHOBER_NORMAL_CM, 'max_cm': SCHOBER_MAX_CM},
        'tests': TESTS,
    }


# --------------------------------------------------------------------------- #
# Classification (pure, from the numbers)
# --------------------------------------------------------------------------- #
def classify_kea(deficit_deg):
    if deficit_deg is None:
        return None
    if deficit_deg > KEA_LIMITED_DEG:
        return 'limited'
    return 'flexible' if deficit_deg <= KEA_FLEXIBLE_DEG else 'average'


def classify_toe_touch(ftf_cm):
    if ftf_cm is None:
        return None
    if ftf_cm > FTF_LIMITED_CM:
        return 'limited'
    return 'flexible' if ftf_cm <= FTF_FLEXIBLE_CM else 'average'


def kea_valid(t):
    """
    A knee extension result counts only with the thigh near 90 deg of hip flexion, lying on the back
    (trunk near horizontal) with the other leg flat. Trunk/other-thigh angles are checked when known.
    """
    hip = t.get('hip_flexion_deg')
    flat = all(t.get(k) is None or t[k] <= KEA_FLAT_MAX_DEG for k in ('trunk_deg', 'other_thigh_deg'))
    return t.get('deficit_deg') is not None and hip is not None and abs(hip - 90) <= KEA_HIP_TOL_DEG and flat


def toe_touch_valid(t):
    """A toe touch counts only with straight knees and a real forward bend."""
    knee, hip = t.get('knee_angle_deg'), t.get('hip_flexion_deg')
    return (t.get('ftf_cm') is not None and knee is not None and knee >= TOE_KNEE_MIN_DEG
            and (hip is None or hip >= TOE_MIN_HIP_FLEX_DEG))


def _round(v):
    """Half-up rounding, matching the browser's Math.round (Python's round() is half-to-even)."""
    return int(math.floor(v + 0.5))


def _summary_kea(t):
    return f"knee extension deficit {_round(t['deficit_deg'])}°"


def _summary_toe(t):
    v = t['ftf_cm']
    if v > 0.5:
        return f"fingertips {_round(v)} cm above the floor"
    if v < -0.5:
        return f"reach {_round(-v)} cm past the floor"
    return "fingertips reach the floor"


def resolve(self_report, tests=None):
    """
    Effective flexibility category from the self-report and any measured tests.

    Returns (category, record). record is None when nothing was measured, else the dict stored as
    rider.flexibility_test: {source, category, self_report, basis, tests, summary, schober_adjusted}.
    """
    self_report = self_report if self_report in fp.FLEXIBILITY else 'average'
    tests = tests or {}
    kea, toe, sch = tests.get('kea'), tests.get('toe_touch'), tests.get('schober_cm')
    if not (kea or toe or sch is not None):
        return self_report, None

    parts, basis = [], None
    if kea:
        kea = dict(kea, valid=kea_valid(kea))
        kea['category'] = classify_kea(kea['deficit_deg']) if kea['valid'] else None
    if toe:
        toe = dict(toe, valid=toe_touch_valid(toe))
        toe['category'] = classify_toe_touch(toe['ftf_cm']) if toe['valid'] else None
    if kea and kea['valid']:
        category, basis = kea['category'], 'kea'
        parts.append(_summary_kea(kea))
    elif toe and toe['valid']:
        category, basis = toe['category'], 'toe_touch'
        parts.append(_summary_toe(toe))
    else:
        category = self_report
    adjusted = False
    if sch is not None and sch < SCHOBER_NORMAL_CM:
        stepped = ORDER[max(0, ORDER.index(category) - 1)]
        adjusted = stepped != category
        category = stepped
        parts.append(f"lumbar flexion +{sch:.1f} cm (modified Schober)")
    elif sch is not None:
        parts.append(f"lumbar flexion +{sch:.1f} cm (modified Schober)")
    if basis is None and not adjusted:
        source = 'self'      # measurements didn't change the self-report (invalid photo test, normal Schober)
    else:
        source = 'measured'
    out_tests = {}
    if kea:
        out_tests['kea'] = kea
    if toe:
        out_tests['toe_touch'] = toe
    if sch is not None:
        out_tests['schober_cm'] = sch
    record = {'source': source, 'category': category, 'self_report': self_report, 'basis': basis,
              'schober_adjusted': adjusted, 'tests': out_tests, 'summary': '; '.join(parts)}
    return category, record


def describe(rider):
    """'Limited (measured: knee extension deficit 32°)' or 'Average (self-reported)' for reports."""
    rider = rider or {}
    rec = rider.get('flexibility_test') or {}
    cat = rec.get('category') or rider.get('flexibility') or 'average'
    label = fp.FLEXIBILITY.get(cat, fp.FLEXIBILITY['average'])['label']
    if rec.get('source') == 'measured' and rec.get('summary'):
        return f"{label} (measured: {rec['summary']})"
    if rec.get('summary'):
        return f"{label} (self-reported; {rec['summary']})"
    return f"{label} (self-reported)"


# --------------------------------------------------------------------------- #
# Validating what the browser sends back (create_job form field / rescore body)
# --------------------------------------------------------------------------- #
def _num(d, key, lo, hi, required=False):
    v = d.get(key)
    if v is None:
        if required:
            raise ValueError(f"Missing {key}.")
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ValueError(f"{key} must be a number.")
    if not lo <= v <= hi:
        raise ValueError(f"{key} must be between {lo} and {hi}.")
    return round(float(v), 1)


def validate(payload):
    """
    Clean a flexibility-test payload: {"tests": {"kea": {...}, "toe_touch": {...}, "schober_cm": n},
    "self_report": "average"}. Returns (self_report or None, tests). Raises ValueError with a message.
    Categories and validity are never taken from the client: resolve() recomputes them.
    """
    if not isinstance(payload, dict):
        raise ValueError("Flexibility test must be an object.")
    tests = payload.get('tests', {})
    if not isinstance(tests, dict):
        raise ValueError("Flexibility tests must be an object.")
    out = {}
    if tests.get('kea') is not None:
        k = tests['kea']
        if not isinstance(k, dict):
            raise ValueError("Knee extension test must be an object.")
        out['kea'] = {'deficit_deg': _num(k, 'deficit_deg', 0, 120, True),
                      'hip_flexion_deg': _num(k, 'hip_flexion_deg', 0, 180),
                      'knee_angle_deg': _num(k, 'knee_angle_deg', 0, 180),
                      'trunk_deg': _num(k, 'trunk_deg', 0, 90),
                      'other_thigh_deg': _num(k, 'other_thigh_deg', 0, 90)}
        out['kea'] = {a: b for a, b in out['kea'].items() if b is not None}
        if k.get('side') in ('left', 'right'):
            out['kea']['side'] = k['side']
    if tests.get('toe_touch') is not None:
        t = tests['toe_touch']
        if not isinstance(t, dict):
            raise ValueError("Toe touch test must be an object.")
        out['toe_touch'] = {'ftf_cm': _num(t, 'ftf_cm', -60, 150, True),
                            'hip_flexion_deg': _num(t, 'hip_flexion_deg', 0, 180),
                            'knee_angle_deg': _num(t, 'knee_angle_deg', 0, 180),
                            'ftf_pct_height': _num(t, 'ftf_pct_height', -40, 90)}
        out['toe_touch'] = {a: b for a, b in out['toe_touch'].items() if b is not None}
        if t.get('height_assumed') is not None:
            out['toe_touch']['height_assumed'] = bool(t['height_assumed'])
    if tests.get('schober_cm') is not None:
        v = tests['schober_cm']
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
            raise ValueError("Enter the modified Schober increase in cm (0 or more).")
        if v > SCHOBER_MAX_CM:
            raise ValueError(f"A Schober increase of {v:g} cm is too large. Enter the increase: the stretched "
                             "distance between the marks minus 15 cm (usually 4 to 9 cm).")
        out['schober_cm'] = round(float(v), 1)
    self_report = payload.get('self_report')
    return (self_report if self_report in fp.FLEXIBILITY else None), out


# --------------------------------------------------------------------------- #
# Geometry from one photo's keypoints ({name: (x, y, conf[, z])}, image y grows downward)
# --------------------------------------------------------------------------- #
def _angle(a, b, c):
    """Included angle at b (deg)."""
    v1 = np.array(a[:2], float) - np.array(b[:2], float)
    v2 = np.array(c[:2], float) - np.array(b[:2], float)
    n = np.linalg.norm(v1) * np.linalg.norm(v2)
    if n < 1e-9:
        return None
    return float(np.degrees(np.arccos(np.clip(np.dot(v1, v2) / n, -1, 1))))


def _seen(kp, name, size, conf=CONF):
    """The keypoint if it is confident and inside the frame, else None."""
    p = kp.get(name)
    if p is None or (len(p) > 2 and p[2] < conf):
        return None
    w, h = size
    if not (0 <= p[0] <= w and 0 <= p[1] <= h):
        return None
    return p


def _mid(kp, part, size, conf=CONF):
    pts = [p for p in (_seen(kp, f'left_{part}', size, conf), _seen(kp, f'right_{part}', size, conf)) if p]
    return tuple(np.mean([p[:2] for p in pts], axis=0)) if pts else None


def _leg(kp, side, size):
    pts = [_seen(kp, f'{side}_{j}', size) for j in ('hip', 'knee', 'ankle')]
    return pts if all(pts) else None


def measure_kea(kp, size):
    """
    Active knee extension test from one supine, side-on photo.

    The tested leg is the raised one (knee and ankle highest in the image), whichever way the rider
    lies. Hip flexion = 180 - angle(shoulders, hip, knee); knee extension deficit = 180 - angle(hip, knee,
    ankle). Raises engine.AnalysisError when the raised leg can't be seen.
    """
    legs = {s: _leg(kp, s, size) for s in ('left', 'right')}
    legs = {s: v for s, v in legs.items() if v}
    if not legs:
        raise engine.AnalysisError("Couldn't see the hip, knee and ankle of the raised leg. Take the photo side-on "
                                   "with your whole body in frame, in good light.")
    # Raised leg: highest knee + ankle (smallest y)
    side = min(legs, key=lambda s: legs[s][1][1] + legs[s][2][1])
    hip, knee, ankle = legs[side]
    warnings = []
    knee_angle = _angle(hip, knee, ankle)
    shoulder = _seen(kp, f'{side}_shoulder', size) or _mid(kp, 'shoulder', size)
    trunk = other_thigh = None
    if shoulder is not None:
        incl = _angle(shoulder, hip, knee)
        hip_flex = None if incl is None else 180.0 - incl
        trunk = core.calculate_angle_horizontal(hip[:2], shoulder[:2])
    else:
        # No trunk: assume it lies flat, so hip flexion is the thigh's angle from horizontal
        hip_flex = core.calculate_angle_horizontal(hip[:2], knee[:2])
        warnings.append("Your shoulders weren't visible, so the hip angle assumes your back lies flat.")
    if trunk is not None and trunk > KEA_FLAT_MAX_DEG:
        warnings.append("This doesn't look like you're lying on your back, so it isn't graded. Lie flat on the "
                        "floor, then hold the thigh upright.")
    other = 'right' if side == 'left' else 'left'
    if other in legs:
        other_thigh = core.calculate_angle_horizontal(legs[other][0][:2], legs[other][1][:2])
        if other_thigh > KEA_FLAT_MAX_DEG:
            warnings.append("Keep the other leg flat on the floor: lifting or bending it tilts the pelvis and "
                            "flatters the result, so this photo isn't graded.")
    deficit = None if knee_angle is None else max(0.0, 180.0 - knee_angle)
    out = {'test': 'kea', 'side': side, 'knee_angle_deg': _r(knee_angle), 'deficit_deg': _r(deficit),
           'hip_flexion_deg': _r(hip_flex), 'trunk_deg': _r(trunk), 'other_thigh_deg': _r(other_thigh)}
    if hip_flex is not None and abs(hip_flex - 90) > KEA_HIP_TOL_DEG:
        warnings.append(f"Your hip is at {hip_flex:.0f}° instead of 90°, so this isn't a valid knee extension test "
                        f"({'a lower thigh slackens the hamstrings and flatters the result' if hip_flex < 90 else 'a thigh pulled past vertical exaggerates the tightness'}). "
                        "Hold the thigh upright (hip at 90°) and take the photo again.")
    out['valid'] = kea_valid(out)
    out['category'] = classify_kea(out['deficit_deg']) if out['valid'] else None
    out['points'] = {'hip': hip[:2], 'knee': knee[:2], 'ankle': ankle[:2],
                     'shoulder': None if shoulder is None else tuple(shoulder[:2])}
    out['warnings'] = warnings
    return out


def measure_toe_touch(kp, size, height_cm=None):
    """
    Standing toe touch (fingertip to floor) from one side-on photo.

    Fingertips are estimated from the lowest wrist and an average hand length (arms and fingers hang
    straight down, as in the clinical test), so palms flat on the floor read as a reach past the floor.
    The cm scale comes from the shank (knee to ankle = 24.6% of height). Floor = lowest heel/toe point.
    """
    legs = {s: _leg(kp, s, size) for s in ('left', 'right')}
    legs = {s: v for s, v in legs.items() if v}
    if not legs:
        raise engine.AnalysisError("Couldn't see your hip, knee and ankle. Take the photo side-on with your whole body, "
                                   "feet included, in frame.")
    conf = {s: sum(p[2] if len(p) > 2 else 1.0 for p in v) for s, v in legs.items()}
    side = max(conf, key=conf.get)
    hip, knee, ankle = legs[side]
    wrists = [w for w in (_seen(kp, 'left_wrist', size, 0.3), _seen(kp, 'right_wrist', size, 0.3)) if w]
    if not wrists:
        raise engine.AnalysisError("Couldn't see your hands. Keep your arms hanging straight down and your hands in frame.")
    wrist = max(wrists, key=lambda w: w[1])
    warnings = []
    shank_px = float(np.mean([np.hypot(v[1][0] - v[2][0], v[1][1] - v[2][1]) for v in legs.values()]))
    if shank_px < 5:
        raise engine.AnalysisError("The leg is too small in the photo to measure. Move closer.")
    assumed = height_cm is None
    h_cm = float(height_cm) if height_cm else DEFAULT_HEIGHT_CM
    px_per_cm = shank_px / (SHANK_PER_HEIGHT * h_cm)
    feet = [p for n in ('left_heel', 'right_heel', 'left_toe', 'right_toe') for p in [_seen(kp, n, size, 0.3)] if p]
    if feet:
        floor_y = max(p[1] for p in feet)
    else:
        floor_y = max(v[2][1] for v in legs.values()) + ANKLE_PER_HEIGHT * h_cm * px_per_cm
        warnings.append("Your feet weren't clear, so the floor is estimated from the ankles.")
    # + = fingertips above the floor (image y grows downward)
    ftf_cm = (floor_y - wrist[1]) / px_per_cm - HAND_PER_HEIGHT * h_cm
    knee_angle = _angle(hip, knee, ankle)
    shoulder = _seen(kp, f'{side}_shoulder', size) or _mid(kp, 'shoulder', size)
    hip_flex = None
    if shoulder is not None:
        incl = _angle(shoulder, hip, knee)
        hip_flex = None if incl is None else 180.0 - incl
    if knee_angle is not None and knee_angle < TOE_KNEE_MIN_DEG:
        warnings.append(f"Your knees are bent ({180 - knee_angle:.0f}° short of straight). Keep them straight and "
                        "take the photo again: bent knees flatter the result.")
    if hip_flex is not None and hip_flex < TOE_MIN_HIP_FLEX_DEG:
        warnings.append("This doesn't look like a forward bend. Bend forward as far as you can, arms hanging down.")
    if assumed:
        warnings.append(f"No height given, so centimetres assume {DEFAULT_HEIGHT_CM:.0f} cm. Add your height for a "
                        "better estimate (the category barely changes).")
    # Also as % of height: the scale-free number (cm only rescale it with the height)
    out = {'test': 'toe_touch', 'side': side, 'ftf_cm': _r(ftf_cm), 'ftf_pct_height': _r(100 * ftf_cm / h_cm),
           'knee_angle_deg': _r(knee_angle), 'hip_flexion_deg': _r(hip_flex), 'height_assumed': assumed}
    out['valid'] = toe_touch_valid(out)
    out['category'] = classify_toe_touch(out['ftf_cm']) if out['valid'] else None
    out['points'] = {'hip': hip[:2], 'knee': knee[:2], 'ankle': ankle[:2], 'wrist': wrist[:2],
                     'shoulder': None if shoulder is None else tuple(shoulder[:2]),
                     'fingertip': (wrist[0], wrist[1] + HAND_PER_HEIGHT * h_cm * px_per_cm), 'floor_y': floor_y}
    out['warnings'] = warnings
    return out


def _r(v):
    return None if v is None else round(float(v), 1)


def measure(kp, size, test, height_cm=None):
    """Run one test on keypoints and add the shared quality checks (side-on, joint confidence)."""
    if test == 'kea':
        out = measure_kea(kp, size)
    elif test == 'toe_touch':
        out = measure_toe_touch(kp, size, height_cm)
    else:
        raise ValueError(f"Unknown test '{test}'")
    ratio = engine._shoulder_overlap([kp])
    if ratio is not None and ratio > SIDE_ON_MAX:
        out['warnings'].append("The camera doesn't look side-on (both shoulders are visible). Put it level with "
                               "you, square to your side, so angles aren't foreshortened.")
    out['side_overlap'] = None if ratio is None else round(ratio, 2)
    names = [f"{out['side']}_{j}" for j in ('hip', 'knee', 'ankle')]
    confs = [kp[n][2] for n in names if n in kp and len(kp[n]) > 2]
    out['confidence'] = round(float(min(confs)), 2) if confs else None
    if out['confidence'] is not None and out['confidence'] < 0.7:
        out['warnings'].append("The leg joints were hard to see. Fitted clothing, bright light and a plain "
                               "background give a steadier reading.")
    out['quality'] = 'poor' if not out['valid'] else 'good' if not out['warnings'] else 'fair'
    return out


# --------------------------------------------------------------------------- #
# Photo -> measurement + annotated JPEG
# --------------------------------------------------------------------------- #
def _line(img, a, b, col, th):
    cv2.line(img, engine._pt(a), engine._pt(b), (16, 13, 12), th + 3, cv2.LINE_AA)
    cv2.line(img, engine._pt(a), engine._pt(b), col, th, cv2.LINE_AA)


def _dot(img, p, scale, col=engine.C_JOINT):
    cv2.circle(img, engine._pt(p), int(8 * scale), (16, 13, 12), -1, cv2.LINE_AA)
    cv2.circle(img, engine._pt(p), int(6 * scale), col, -1, cv2.LINE_AA)


def annotate(img, m):
    """Draw the measured segments and values onto a copy of the photo."""
    vis = img.copy()
    scale = max(0.5, min(1.4, max(vis.shape[:2]) / 1100.0))
    th = max(2, int(3 * scale))
    p = m['points']
    status = {'flexible': 'ok', 'average': 'ok', 'limited': 'fix'}.get(m.get('category'), 'watch')
    col = engine.STATUS_BGR[status]
    if p.get('shoulder') is not None:
        _line(vis, p['shoulder'], p['hip'], engine.C_BONE, th)
    _line(vis, p['hip'], p['knee'], engine.C_BONE, th)
    _line(vis, p['knee'], p['ankle'], col, th)
    if m['test'] == 'kea':
        # Dashed "fully straight" continuation of the thigh
        thigh = np.array(p['knee'], float) - np.array(p['hip'], float)
        shank_len = np.hypot(*(np.array(p['ankle'], float) - np.array(p['knee'], float)))
        n = np.linalg.norm(thigh)
        if n > 1e-6:
            end = np.array(p['knee'], float) + thigh / n * shank_len
            for i in range(0, 10, 2):
                a = np.array(p['knee']) + (end - p['knee']) * i / 10
                b = np.array(p['knee']) + (end - p['knee']) * (i + 1) / 10
                cv2.line(vis, engine._pt(a), engine._pt(b), engine.C_JOINT, max(1, th - 1), cv2.LINE_AA)
        for k in ('hip', 'knee', 'ankle'):
            _dot(vis, p[k], scale)
        engine._label(vis, f"Deficit {m['deficit_deg']:.0f}°", (int(p['knee'][0] + 14 * scale), int(p['knee'][1] - 12 * scale)),
                      col, 0.55 * scale + 0.15)
        if m.get('hip_flexion_deg') is not None:
            engine._label(vis, f"Hip {m['hip_flexion_deg']:.0f}°", (int(p['hip'][0] + 14 * scale), int(p['hip'][1] + 28 * scale)),
                          (255, 255, 255), 0.5 * scale + 0.1)
        title = "Knee extension test"
    else:
        _line(vis, p['wrist'], p['fingertip'], engine.C_JOINT, max(1, th - 1))
        w = vis.shape[1]
        fy = int(round(p['floor_y']))
        cv2.line(vis, (0, fy), (w, fy), engine.C_JOINT, max(1, th - 1), cv2.LINE_AA)
        ft = p['fingertip']
        cv2.line(vis, (int(ft[0]), int(ft[1])), (int(ft[0]), fy), col, th, cv2.LINE_AA)
        for k in ('hip', 'knee', 'ankle', 'wrist'):
            _dot(vis, p[k], scale)
        _dot(vis, ft, scale, col)
        v = m['ftf_cm']
        txt = f"Fingertips +{v:.0f} cm" if v > 0.5 else f"Reach {-v:.0f} cm past floor" if v < -0.5 else "Fingertips at floor"
        engine._label(vis, txt, (int(ft[0] + 14 * scale), int((ft[1] + fy) / 2)), col, 0.55 * scale + 0.15)
        if m.get('hip_flexion_deg') is not None:
            engine._label(vis, f"Hip flexion {m['hip_flexion_deg']:.0f}°", (int(p['hip'][0] + 14 * scale), int(p['hip'][1] - 12 * scale)),
                          (255, 255, 255), 0.5 * scale + 0.1)
        title = "Toe touch"
    engine._label(vis, title, (int(18 * scale), int(40 * scale)), (255, 255, 255), 0.8 * scale)
    return vis


def analyze_photo(path_or_bytes, test, height_cm=None, backend='auto', max_width=1600):
    """
    Pose one photo and measure a flexibility test. Returns a JSON-friendly dict with the values,
    category (None when the photo isn't a valid test), warnings and an annotated JPEG as a data URL.
    Raises engine.AnalysisError (unreadable image, nobody found, joints not visible).
    """
    if test not in TESTS:
        raise ValueError(f"Unknown test '{test}'")
    img = engine._resize(engine.load_image(path_or_bytes), max_width)
    backend = engine.resolve_backend(backend)
    detector = pb.make_backend(backend, mode='image')
    try:
        raw = detector.process(img)
    finally:
        detector.close()
    if not raw:
        raise engine.AnalysisError("Nobody found in this photo. Take it side-on, with your whole body in frame, in "
                                   "good light.")
    size = (img.shape[1], img.shape[0])
    m = measure(raw, size, test, height_cm)
    jpg = engine._to_jpeg(annotate(img, m), width=1100, quality=85)
    m.pop('points', None)
    m['backend'] = backend
    m['image'] = 'data:image/jpeg;base64,' + base64.b64encode(jpg).decode('ascii') if jpg else None
    return m
