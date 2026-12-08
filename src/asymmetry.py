"""
Left vs right: compare a side-view fit of each leg.

A side view measures the leg nearer the camera (result['extra']['side']), so a rider who
films both sides gets one fit per leg. This module lines the two up metric by metric.

Evidence and heuristics:
* There is no kinematic norm for left/right differences. Force asymmetry of 11-21% between
  the dominant and non-dominant leg is common in healthy cyclists (Bini & Hume 2015,
  PMID 26470634), so some difference is normal.
* A difference is flagged "Different" only when |L - R| exceeds both 3 deg and the sum of the
  two fits' 95% half-widths (stroke-bootstrap precision). This is a heuristic, not a
  published threshold: the 3 deg floor sits at the low end of 2D video's typical accuracy
  against 3D capture (fit_profiles.ACCURACY_DEG), and each clip has its own camera placement.
* Leg-length differences: fitter convention is to confirm a structural difference first and
  shim about half of it (BikeRadar); OpenVelo only says a fitter may do this.
"""
import math

MIN_DIFF_DEG = 3.0

# (key, label, where): where is 'metrics' (with metric_detail CI), 'biomech' or 'ankle' (extended.ankle)
ROWS = (
    ('knee_ext', 'Knee extension (bottom of stroke)', 'metrics'),
    ('knee_flex', 'Knee bend (top of stroke)', 'metrics'),
    ('hip_closed', 'Hip angle (most closed)', 'metrics'),
    ('ankle_range', 'Ankle range', 'biomech'),
    ('knee_at_bdc', 'Knee at bottom (180°)', 'biomech'),
    ('ankle_three', "Ankle at 3 o'clock", 'ankle'),
    ('ankle_bdc', 'Ankle at bottom', 'ankle'),
    ('heel_drop_three', "Heel drop at 3 o'clock", 'ankle'),
    ('heel_drop_bdc', 'Heel drop at bottom', 'ankle'),
)

NOTES = [
    "Heuristic: a difference is marked Different only when it is over 3° and larger than the two fits' "
    "95% ranges added together. There is no published norm for left/right joint angles.",
    "Some asymmetry is normal: the dominant leg commonly produces 11–21% more force (Bini & Hume 2015).",
    "A knee-extension difference that shows up again on a second pair of clips can point to a leg-length "
    "difference or to cleat setup (fore-aft, stack, float). Have a fitter confirm it before changing "
    "anything; for a confirmed leg-length difference a fitter may shim about half of it.",
    "Film both sides the same way (same camera distance and height, same effort) so the clips are comparable.",
]


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def measured_side(res):
    """'left' | 'right' for a side-view video fit (the leg nearer the camera), else None."""
    if not isinstance(res, dict) or res.get('mode') != 'video':
        return None
    side = res.get('near_side') or (res.get('extra') or {}).get('side')
    return side if side in ('left', 'right') else None


def _half(ci):
    if isinstance(ci, (list, tuple)) and len(ci) == 2 and all(_num(x) for x in ci):
        return abs(ci[1] - ci[0]) / 2.0
    return None


def _value(res, key, where):
    """(value, ci half-width or None) for one row, tolerant of fits saved without the field."""
    if where == 'metrics':
        v = (res.get('metrics') or {}).get(key)
        if not _num(v) or v <= 0:   # 0 = not measured
            return None, None
        return float(v), _half(((res.get('metric_detail') or {}).get(key) or {}).get('ci'))
    if where == 'biomech':
        v = (res.get('biomech') or {}).get(key)
        if not _num(v):
            return None, None
        return float(v), _half(((res.get('metric_detail') or {}).get(key) or {}).get('ci'))
    ankle = ((res.get('extended') or {}).get('ankle') or {}).get(key) or {}
    v = ankle.get('value')
    return (float(v), _half(ankle.get('ci'))) if _num(v) else (None, None)


def flag(left, right, half_l=None, half_r=None):
    """(delta L - R, threshold, different?) for one measurement."""
    delta = left - right
    threshold = max(MIN_DIFF_DEG, (half_l or 0.0) + (half_r or 0.0))
    return delta, threshold, abs(delta) > threshold


def compare(a, b):
    """
    Left vs right comparison of two fits. Returns a JSON-friendly dict:
      {'applicable': bool, 'reason': str|None, 'left_id', 'right_id', 'rows': [...], 'notes': [...],
       'warnings': [...]}
    Each row: {'key', 'label', 'left', 'right', 'delta', 'left_ci', 'right_ci', 'threshold', 'different'}.
    """
    sa, sb = measured_side(a), measured_side(b)
    out = {'applicable': False, 'reason': None, 'left_id': None, 'right_id': None, 'rows': [], 'notes': [],
           'warnings': []}
    if sa is None or sb is None:
        out['reason'] = "Left vs right needs two side-view video fits."
        return out
    if sa == sb:
        out['reason'] = f"Both fits measure the {sa} leg. Film your other side to compare left and right."
        return out
    if a.get('id') == 'demo' or b.get('id') == 'demo':
        out['reason'] = "The sample fit is a different rider, so it can't be compared left vs right."
        return out
    left, right = (a, b) if sa == 'left' else (b, a)
    out.update(applicable=True, left_id=left.get('id'), right_id=right.get('id'), notes=list(NOTES))
    for key, label, where in ROWS:
        lv, lh = _value(left, key, where)
        rv, rh = _value(right, key, where)
        if lv is None or rv is None:
            continue
        delta, thr, diff = flag(lv, rv, lh, rh)
        out['rows'].append({'key': key, 'label': label, 'left': round(lv, 1), 'right': round(rv, 1),
                            'delta': round(delta, 1), 'left_ci': None if lh is None else round(lh, 1),
                            'right_ci': None if rh is None else round(rh, 1), 'threshold': round(thr, 1),
                            'different': bool(diff)})
    if left.get('backend') and right.get('backend') and left['backend'] != right['backend']:
        out['warnings'].append(f"These fits used different pose engines ({left.get('backend_name') or left['backend']} "
                               f"and {right.get('backend_name') or right['backend']}), which place joints "
                               "slightly differently.")
    ml = bool((left.get('markers') or {}).get('used_as_primary'))
    mr = bool((right.get('markers') or {}).get('used_as_primary'))
    if ml != mr:
        out['warnings'].append(f"Only the {'left' if ml else 'right'} fit measured the knee and hip from stickers, so part "
                               "of any difference is the sticker vs markerless offset. Compare fits made the same way.")
    el =(left.get('rider') or {}).get('effort')
    er = (right.get('rider') or {}).get('effort')
    if el and er and el != er:
        out['warnings'].append("The two clips were filmed at different efforts, which changes knee extension.")
    return out
