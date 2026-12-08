"""
Riding-style reference ranges and plain-language fit recommendations.

Ranges are commonly cited dynamic bike-fit guidelines (side-view, 2D). They are
starting points, not medical advice. Comfort and injury history always win.
"""

# Degrees of knee angle change per mm of saddle height is roughly 0.35-0.45
# for most riders, i.e. ~2.5 mm of saddle per degree of knee extension.
MM_PER_KNEE_DEGREE = 2.5
MAX_SINGLE_SADDLE_CHANGE_MM = 15

METRICS = {
    "knee_ext": {
        "label": "Knee extension (bottom of stroke)",
        "short": "Knee extension",
        "explain": "How straight your leg gets at the bottom of the pedal stroke. "
                   "Mostly controlled by saddle height.",
    },
    "knee_flex": {
        "label": "Knee bend (top of stroke)",
        "short": "Knee bend at top",
        "explain": "How bent your knee is at the top of the stroke. Too small = knee "
                   "is cramped (saddle low/forward or cranks too long).",
    },
    "hip_closed": {
        "label": "Hip angle (most closed)",
        "short": "Hip angle at top",
        "explain": "Angle between torso and thigh at the top of the stroke. Too closed "
                   "chokes breathing and power; too open is less aero.",
    },
    "torso": {
        "label": "Torso angle (vs. horizontal)",
        "short": "Torso",
        "explain": "How low your back is. Lower = more aero, higher = more comfortable. "
                   "Mostly controlled by handlebar height and reach.",
    },
    "shoulder": {
        "label": "Shoulder angle (arm vs. torso)",
        "short": "Shoulder",
        "explain": "Angle between upper arm and torso. Tells you if the bars are too "
                   "close (small) or too far (large).",
    },
    "elbow": {
        "label": "Elbow bend",
        "short": "Elbow",
        "explain": "A slight bend absorbs road buzz. Locked-out elbows usually mean "
                   "the reach is too long.",
    },
}

PROFILES = {
    "road_endurance": {
        "short": "Endurance road",
        "name": "Road: endurance / comfort",
        "emoji": "🚲",
        "blurb": "Sportives, long rides, commuting. Comfort first.",
        "ranges": {
            "knee_ext": (140, 150),
            "knee_flex": (65, 80),
            "hip_closed": (50, 65),
            "torso": (45, 55),
            "shoulder": (80, 95),
            "elbow": (150, 165),
        },
    },
    "road_race": {
        "short": "Race road",
        "name": "Road: race / aggressive",
        "emoji": "🏁",
        "blurb": "Racing, crits, fast group rides. Lower and longer.",
        "ranges": {
            "knee_ext": (140, 150),
            "knee_flex": (65, 80),
            "hip_closed": (45, 55),
            "torso": (35, 45),
            "shoulder": (85, 100),
            "elbow": (150, 165),
        },
    },
    "tri_tt": {
        "short": "Triathlon / TT",
        "name": "Triathlon / Time trial",
        "emoji": "⏱️",
        "blurb": "Aero bars, long steady efforts. Aero but sustainable.",
        "ranges": {
            "knee_ext": (140, 150),
            "knee_flex": (65, 80),
            "hip_closed": (40, 55),
            "torso": (10, 28),
            "shoulder": (80, 100),
            "elbow": (85, 115),
        },
    },
    "mtb_gravel": {
        "short": "Gravel / MTB",
        "name": "MTB / Gravel",
        "emoji": "⛰️",
        "blurb": "Off-road control, more upright, wider bars.",
        "ranges": {
            "knee_ext": (138, 148),
            "knee_flex": (65, 80),
            "hip_closed": (55, 70),
            "torso": (45, 60),
            "shoulder": (75, 90),
            "elbow": (140, 160),
        },
    },
}

DEFAULT_PROFILE = "road_endurance"

# Hip bounce per pedal stroke (mm): up to OK is fine, above FIX triggers a saddle-height recommendation.
HIP_ROCK_OK_MM = 10
HIP_ROCK_FIX_MM = 15

FLEXIBILITY = {
    "limited": {"label": "Limited", "help": "Can't touch toes with straight legs"},
    "average": {"label": "Average", "help": "Fingertips reach toes"},
    "flexible": {"label": "Flexible", "help": "Palms reach the floor"},
}

# Effort while filming. Knee targets come from Swart & Holliday 2019 (knee flexion at BDC: 33-43 deg at
# low effort, 30-40 deg at high effort, i.e. 137-147 / 140-150 deg in OpenVelo's convention) plus
# Millour et al. 2019 (BDC reads ~3 deg more flexed than peak extension). Easy/steady keep the
# established 140-150 deg peak-extension target; hard shifts it up 3 deg (143-153 deg). That hard
# band is *derived* from those two papers, not a directly published range.
EFFORTS = {
    "easy": {"label": "Easy", "help": "Recovery or easy endurance pace", "bdc_band": "low"},
    "steady": {"label": "Steady (tempo)", "help": "Your normal working effort on a ride", "bdc_band": "low"},
    "hard": {"label": "Hard", "help": "Threshold, race pace or intervals", "bdc_band": "high"},
}
DEFAULT_EFFORT = "steady"
HARD_EFFORT_KNEE_SHIFT = 3
# Knee angle at bottom dead centre (180 deg crank), Swart & Holliday 2019. Context only, never graded.
KNEE_BDC_BANDS = {"low": (137, 147), "high": (140, 150)}
KNEE_BDC_SOURCE = "Swart & Holliday 2019"
HARD_EFFORT_NOTE = ("Hard effort while filming: knee-extension target raised 3°. Derived from Swart & Holliday "
                    "2019's effort-specific knee bands at the bottom of the stroke plus Millour 2019's ~3° gap "
                    "between the bottom and peak extension; not a directly published range.")

# The ± on each angle is precision (stroke bootstrap). Typical systematic error of 2D markerless video
# against 3D motion capture is roughly this many degrees: knee angles differ by ~2 deg 2D vs 3D
# (Fonda 2014) and MediaPipe vs markers by 3-9 deg across hip, knee and ankle (Bini 2023). Shown as a
# note only: it never changes a status.
ACCURACY_DEG = (3, 5)
ACCURACY_SOURCES = "Fonda 2014; Bini 2023"


def accuracy_note(acc=ACCURACY_DEG):
    """One-line precision vs accuracy note for the measurements card and the PDF."""
    lo, hi = acc
    return (f"± is precision: how consistent the angle is across your pedal strokes. Accuracy against 3D motion "
            f"capture is typically about ±{lo:g}–{hi:g}° for 2D video ({ACCURACY_SOURCES}), so compare your own "
            "fits filmed the same way rather than chasing single degrees.")


def check_effort(effort):
    """Normalised effort key, or None when unknown. Empty/missing means the default (steady)."""
    key = (effort or DEFAULT_EFFORT).strip().lower() if isinstance(effort, str) or effort is None else None
    return key if key in EFFORTS else None


def effort_targets(effort=DEFAULT_EFFORT):
    """Effort context stored with a side-view result: the knee-at-BDC reference band (ungraded)."""
    effort = check_effort(effort) or DEFAULT_EFFORT
    band = EFFORTS[effort]["bdc_band"]
    return {
        "effort": effort, "label": EFFORTS[effort]["label"],
        "knee_bdc": list(KNEE_BDC_BANDS[band]), "knee_bdc_effort": band, "knee_bdc_source": KNEE_BDC_SOURCE,
        "knee_ext_shift": HARD_EFFORT_KNEE_SHIFT if effort == "hard" else 0,
        "derived": effort == "hard",
    }


PAINS = {
    "knee_front": "Front of knee",
    "knee_back": "Back of knee",
    "lower_back": "Lower back",
    "hip": "Front of hip",
    "neck_shoulders": "Neck & shoulders",
    "hands": "Hands or wrists",
    "saddle": "Saddle discomfort",
}


def personalize(profile_key, flexibility="average", pains=(), effort=DEFAULT_EFFORT):
    """
    Shift the discipline's target ranges for the rider (MyVeloFit-style).

    Less flexible riders need a more open hip and a more upright torso; pain
    points bias the window toward the side that unloads the sore area; a hard
    effort while filming raises the knee-extension window (see EFFORTS).
    Returns (ranges, notes) where notes explain each shift.
    """
    ranges = {k: list(v) for k, v in PROFILES[profile_key]["ranges"].items()}
    notes = []

    def shift(key, lo=0, hi=0):
        ranges[key][0] += lo
        ranges[key][1] += hi

    if flexibility == "limited":
        shift("hip_closed", 5, 5)
        shift("torso", 5, 5)
        notes.append("Limited flexibility: hip and torso targets opened by 5°.")
    elif flexibility == "flexible":
        shift("hip_closed", -3, -3)
        shift("torso", -3, -3)
        notes.append("Good flexibility: hip and torso targets lowered by 3°.")

    if check_effort(effort) == "hard":
        shift("knee_ext", HARD_EFFORT_KNEE_SHIFT, HARD_EFFORT_KNEE_SHIFT)
        notes.append(HARD_EFFORT_NOTE)

    pains = set(pains or ())
    if "knee_front" in pains:
        shift("knee_ext", 2, 0)
        shift("knee_flex", 3, 0)
        notes.append("Front-of-knee pain: favour a slightly higher saddle (less knee bend).")
    if "knee_back" in pains:
        shift("knee_ext", 0, -3)
        notes.append("Back-of-knee pain: avoid over-extension at the bottom of the stroke.")
    if "lower_back" in pains:
        shift("hip_closed", 3, 3)
        shift("torso", 3, 3)
        notes.append("Lower-back pain: hip and torso targets opened by 3°.")
    if "neck_shoulders" in pains or "hands" in pains:
        shift("shoulder", 0, -5)
        shift("torso", 2, 2)
        notes.append("Neck, shoulder or hand pain: shorter reach and a slightly higher front end.")

    for k, v in ranges.items():
        if v[0] > v[1]:
            v[0] = v[1]
    return {k: tuple(v) for k, v in ranges.items()}, notes


def status_for(value, rng, tolerance=3.0):
    """Return 'ok', 'watch' (just outside) or 'fix' (clearly outside)."""
    if value is None or value <= 0:
        return "na"
    lo, hi = rng
    if lo <= value <= hi:
        return "ok"
    dist = lo - value if value < lo else value - hi
    return "watch" if dist <= tolerance else "fix"


def _mid(rng):
    return (rng[0] + rng[1]) / 2.0


def saddle_step_mm(knee_ext, knee_range, geo_mm=None):
    """
    Signed saddle change (mm, + = raise) the plan recommends for this knee extension, or 0 in range.

    Uses the geometric estimate when available, else ~2.5 mm per degree, clamped to 2-15 mm so a
    single change stays small. The plan text, absolute target and simulator all read this value.
    """
    if not knee_ext or knee_ext <= 0:
        return None
    lo, hi = knee_range
    if lo <= knee_ext <= hi:
        return 0.0
    if knee_ext < lo:
        mm = abs(geo_mm) if geo_mm else (_mid(knee_range) - knee_ext) * MM_PER_KNEE_DEGREE
        return min(max(mm, 2), MAX_SINGLE_SADDLE_CHANGE_MM)
    mm = abs(geo_mm) if geo_mm else (knee_ext - _mid(knee_range)) * MM_PER_KNEE_DEGREE
    return -min(max(mm, 2), MAX_SINGLE_SADDLE_CHANGE_MM)


def build_recommendations(metrics, profile_key, extra=None, ranges=None):
    """
    metrics: dict with keys from METRICS (degrees). Missing / 0 values are skipped.
    extra:   optional dict e.g. {'torso_range': deg, 'mode': 'video'|'image'}
    Returns an ordered list of dicts: {priority, title, detail, metric}
      priority 1 = do this first (saddle height), 3 = nice to have.
    """
    extra = extra or {}
    ranges = ranges or PROFILES[profile_key]["ranges"]
    recs = []

    def get(k):
        v = metrics.get(k)
        return v if v is not None and v > 0 else None

    # 1. Saddle height: always the first thing to get right.
    ke = get("knee_ext")
    if ke is not None:
        lo, hi = ranges["knee_ext"]
        geo = extra.get("saddle_adj_mm")
        if ke < lo:
            mm = abs(saddle_step_mm(ke, ranges["knee_ext"], geo))
            recs.append({
                "priority": 1, "metric": "knee_ext",
                "title": f"Raise your saddle ~{mm:.0f} mm",
                "detail": f"Your knee only opens to {ke:.0f}° at the bottom (target {lo}–{hi}°). "
                          "A low saddle overloads the front of the knee and wastes power. "
                          "Raise it in 3–5 mm steps and re-test.",
            })
        elif ke > hi:
            mm = abs(saddle_step_mm(ke, ranges["knee_ext"], geo))
            recs.append({
                "priority": 1, "metric": "knee_ext",
                "title": f"Lower your saddle ~{mm:.0f} mm",
                "detail": f"Your knee opens to {ke:.0f}° at the bottom (target {lo}–{hi}°). "
                          "Over-extension often causes hip rocking and pain behind the knee. "
                          "Lower it in 3–5 mm steps and re-test.",
            })

    # 2. Knee at top of stroke (only meaningful once saddle height is sane).
    kf = get("knee_flex")
    if kf is not None and (ke is None or ranges["knee_ext"][0] - 3 <= ke <= ranges["knee_ext"][1] + 3):
        lo, hi = ranges["knee_flex"]
        if kf < lo - 3:
            recs.append({
                "priority": 2, "metric": "knee_flex",
                "title": "Knee is cramped at the top of the stroke",
                "detail": f"Knee closes to {kf:.0f}° (target {lo}–{hi}°). Consider sliding the saddle "
                          "back a few mm or trying shorter cranks (e.g. 165–170 mm).",
            })

    # 3. Hip angle.
    hc = get("hip_closed")
    if hc is not None:
        lo, hi = ranges["hip_closed"]
        if hc < lo - 2:
            recs.append({
                "priority": 2, "metric": "hip_closed",
                "title": "Open up your hip angle",
                "detail": f"Your hip closes to {hc:.0f}° (target {lo}–{hi}°). Try raising the bars "
                          "(spacers / stem flip), shorter cranks, or (on a tri bike) moving the "
                          "saddle slightly forward.",
            })
        elif hc > hi + 5:
            recs.append({
                "priority": 3, "metric": "hip_closed",
                "title": "You have room to get lower",
                "detail": f"Hip angle of {hc:.0f}° is more open than needed for this style "
                          f"(target {lo}–{hi}°). If you want more speed, drop the bars gradually.",
            })

    # 4. Torso / bar height.
    to = get("torso")
    if to is not None:
        lo, hi = ranges["torso"]
        if to > hi + 3:
            recs.append({
                "priority": 3, "metric": "torso",
                "title": "Position is more upright than typical for this style",
                "detail": f"Torso at {to:.0f}° (typical {lo}–{hi}°). Fine if comfort is the goal; "
                          "otherwise lower the bars 5–10 mm at a time.",
            })
        elif to < lo - 3:
            recs.append({
                "priority": 2, "metric": "torso",
                "title": "Position is very low: check it's sustainable",
                "detail": f"Torso at {to:.0f}° (typical {lo}–{hi}°). If you feel neck/back strain or "
                          "can't hold it for long, raise the bars slightly.",
            })

    # 5. Reach (shoulder angle).
    sh = get("shoulder")
    if sh is not None:
        lo, hi = ranges["shoulder"]
        if sh < lo - 3:
            recs.append({
                "priority": 2, "metric": "shoulder",
                "title": "Reach looks short",
                "detail": f"Shoulder angle {sh:.0f}° (target {lo}–{hi}°). You may feel cramped. "
                          "A 10 mm longer stem (or extending aerobar pads forward) is a common fix.",
            })
        elif sh > hi + 3:
            recs.append({
                "priority": 2, "metric": "shoulder",
                "title": "Reach looks long",
                "detail": f"Shoulder angle {sh:.0f}° (target {lo}–{hi}°). Stretching for the bars loads "
                          "the neck and shoulders. Try a 10 mm shorter stem or move pads back.",
            })

    # 6. Elbows.
    el = get("elbow")
    if el is not None:
        lo, hi = ranges["elbow"]
        if el > hi + 5:
            recs.append({
                "priority": 3, "metric": "elbow",
                "title": "Soften your elbows",
                "detail": f"Elbows are nearly locked ({el:.0f}°). Keep a slight bend to absorb bumps; "
                          "if you can't, reach is probably too long.",
            })

    # 7. Hip rock (video only, from the crank-phase model).
    rock = extra.get("hip_rock_mm")
    if rock is not None and rock > HIP_ROCK_FIX_MM and (ke is None or ke >= ranges["knee_ext"][0]):
        recs.append({
            "priority": 2, "metric": "knee_ext",
            "title": "Hips rock on the saddle",
            "detail": f"Your hips move about {rock:.0f} mm up and down each stroke. More than ~{HIP_ROCK_FIX_MM} mm "
                      "usually means the saddle is a touch high or the cleats are too far forward.",
        })

    # 8. Pain-specific guidance.
    pains = set(extra.get("pains") or ())
    if "saddle" in pains:
        recs.append({
            "priority": 3, "metric": None,
            "title": "Check saddle tilt and width",
            "detail": "Saddle discomfort is often tilt (start level, then 1–2° nose down) or a saddle "
                      "too narrow for your sit bones, rather than height.",
        })
    if "knee_front" in pains or "knee_back" in pains:
        recs.append({
            "priority": 3, "metric": None,
            "title": "Check cleat position",
            "detail": "Knee pain that persists with a good saddle height often comes from cleat "
                      "rotation or fore-aft position. Ball of the foot over the pedal spindle is the start point.",
        })

    # 9. Stability (video only).
    tr = extra.get("torso_range")
    if tr is not None and tr > 10:
        recs.append({
            "priority": 2, "metric": "torso",
            "title": "Upper body is moving a lot",
            "detail": f"Your torso angle varies by {tr:.0f}° while pedalling. Rocking usually means the "
                      "saddle is too high, or you're filming during a very hard effort.",
        })

    recs.sort(key=lambda r: r["priority"])
    return recs


def fit_score(metrics, profile_key, ranges=None):
    """0-100 score: share of metrics in range, with partial credit for 'watch'."""
    ranges = ranges or PROFILES[profile_key]["ranges"]
    weights = {"knee_ext": 3, "knee_flex": 1, "hip_closed": 2, "torso": 1, "shoulder": 1.5, "elbow": 0.5}
    total = got = 0.0
    for k, w in weights.items():
        s = status_for(metrics.get(k), ranges[k])
        if s == "na":
            continue
        total += w
        got += w * {"ok": 1.0, "watch": 0.6, "fix": 0.15}[s]
    if total == 0:
        return None
    return int(round(100 * got / total))
