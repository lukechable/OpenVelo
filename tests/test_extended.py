"""
Tests for the "More measurements" side-view metrics (src/extended.py), on
synthetic riders with known answers.
"""
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src import extended as ext  # noqa: E402
from src import kinematics as kin  # noqa: E402
from src import pose_backends as pb  # noqa: E402
from src import report  # noqa: E402

FPS = 30.0


# --------------------------------------------------------------------------- #
# Synthetic crank motion
# --------------------------------------------------------------------------- #
def _crank_angle_series(seconds=20.0, rpm=90.0, mod=0.0, fps=FPS):
    """
    Crank angle (deg, 0 = TDC) sampled at fps for a crank whose speed varies with
    angle as w(theta) = w0 * (1 + mod * cos(2 theta)): slow near TDC/BDC when mod < 0.
    """
    w0 = rpm * 6.0                      # deg/s
    dt = 1e-4
    th, t, out, times = 0.0, 0.0, [], []
    next_sample = 0.0
    while t <= seconds:
        if t >= next_sample - 1e-12:
            out.append(th)
            times.append(t)
            next_sample += 1.0 / fps
        th += w0 * (1 + mod * np.cos(np.radians(2 * th))) * dt
        t += dt
    return np.array(out), np.array(times)


def _stroke_ids(theta_unwrapped):
    return np.floor((theta_unwrapped - theta_unwrapped.min()) / 360.0).astype(int)


def _ball_points(theta_unw, r=60.0, centre=(300.0, 400.0), jitter=0.0, seed=0):
    th = np.radians(theta_unw)
    pts = np.column_stack([centre[0] + r * np.sin(th), centre[1] - r * np.cos(th)])   # facing right
    if jitter:
        pts += np.random.default_rng(seed).normal(0, jitter, pts.shape)
    return pts


# --------------------------------------------------------------------------- #
# Geometry conventions
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize('fwd', [1.0, -1.0])
def test_neck_angle_sign_and_zero(fwd):
    # Torso 20 deg above horizontal, pointing the way the rider faces
    hip = np.array([[100.0, 300.0]])
    u = np.array([fwd * np.cos(np.radians(20)), -np.sin(np.radians(20))])
    sh = hip + 200 * u
    for tilt, expect in ((0.0, 0.0), (25.0, 25.0), (-10.0, -10.0)):
        a = np.radians(20 + tilt)
        ear = sh + 60 * np.array([fwd * np.cos(a), -np.sin(a)])
        rel, line = ext.neck_series({'hip': hip, 'shoulder': sh, 'ear': ear}, fwd)
        assert abs(rel[0] - expect) < 1e-6
        assert abs(line[0] - (20 + tilt)) < 1e-6


def test_signed_angle_wrist_bend():
    fore = np.array([[1.0, 0.0]])                 # forearm pointing forward (facing right)
    up = np.array([[np.cos(np.radians(15)), -np.sin(np.radians(15))]])
    assert abs(ext.signed_angle(fore, up, 1.0)[0] - 15) < 1e-6
    # Mirrored rider (facing left): same physical bend reads the same sign
    assert abs(ext.signed_angle(fore * [-1, 1], up * [-1, 1], -1.0)[0] - 15) < 1e-6


# --------------------------------------------------------------------------- #
# Pedalling smoothness and cadence variation
# --------------------------------------------------------------------------- #
def _smooth_for(mod, jitter=0.0):
    theta_unw, t = _crank_angle_series(mod=mod)
    pts = _ball_points(theta_unw, jitter=jitter)
    raw = kin.crank_angle(pts, 300.0, 400.0, 1.0)
    return ext.smoothness_metrics(raw, t, _stroke_ids(theta_unw))


def test_smoothness_constant_cadence_is_uniform():
    sm = _smooth_for(0.0)
    assert sm['uniformity_pct'] < 1.0 and sm['reliable']
    assert abs(sm['mean_rpm'] - 90) < 1.0


def test_smoothness_recovers_known_dead_spots():
    # 10% slower at TDC and BDC, 10% faster at 3 and 9 o'clock -> (max - min) / mean = 20%
    sm = _smooth_for(-0.10)
    assert abs(sm['uniformity_pct'] - 20.0) < 1.5 and sm['reliable']
    assert min(abs(sm['dead_spot_at'] - 0), abs(sm['dead_spot_at'] - 180), abs(sm['dead_spot_at'] - 360)) <= 5
    assert min(abs(sm['fastest_at'] - 90), abs(sm['fastest_at'] - 270)) <= 5


def test_smoothness_noise_floor_with_foot_jitter():
    # 2 px of foot jitter on a 60 px crank circle at constant cadence must not read as a dead spot
    sm = _smooth_for(0.0, jitter=2.0)
    assert sm['uniformity_pct'] < 5.0


@pytest.mark.parametrize('qx, tilt', [(0.9, 0.0), (0.8, 30.0)])
def test_smoothness_ignores_oblique_camera_ellipse(qx, tilt):
    # Camera a little off side-on: the pedal circle is seen as an ellipse. Angles measured
    # around a circle then speed up and slow down 2x per revolution with no real change in
    # crank speed; the ellipse must be normalised away rather than reported as dead spots.
    theta_unw, t = _crank_angle_series(mod=0.0)
    pts = _ball_points(theta_unw, centre=(0.0, 0.0))
    pts[:, 0] *= qx
    a = np.radians(tilt)
    pts = pts @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) + [300.0, 400.0]
    circ = kin.fit_circle_robust(pts)
    raw = ext.crank_angle_normalised(pts, circ, 1.0)
    sm = ext.smoothness_metrics(raw, t, _stroke_ids(theta_unw))
    assert sm['uniformity_pct'] < 2.0
    # ...while a real dead-spot pattern on an oblique view is still recovered
    theta_unw, t = _crank_angle_series(mod=-0.10)
    pts = _ball_points(theta_unw, centre=(0.0, 0.0))
    pts[:, 0] *= qx
    pts = pts @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) + [300.0, 400.0]
    raw = ext.crank_angle_normalised(pts, kin.fit_circle_robust(pts), 1.0)
    sm = ext.smoothness_metrics(raw, t, _stroke_ids(theta_unw))
    assert abs(sm['uniformity_pct'] - 20.0) < 2.0


def test_cadence_variation_from_interpolated_crossings():
    theta_unw, t = _crank_angle_series(seconds=12, rpm=90)
    cad = ext.cadence_metrics(theta_unw % 360, t)
    assert cad['strokes'] >= 15 and cad['cv_pct'] < 0.5
    assert abs(cad['min_rpm'] - 90) < 1 and abs(cad['max_rpm'] - 90) < 1
    durs = ext.stroke_durations(theta_unw % 360, t)
    assert np.allclose(durs, 60 / 90, atol=0.005)


# --------------------------------------------------------------------------- #
# Consistency drift
# --------------------------------------------------------------------------- #
def _rider_angles(seconds=24.0, drift_knee=0.0, noise=1.5, seed=3):
    theta_unw, t = _crank_angle_series(seconds=seconds, rpm=75)
    th = theta_unw % 360
    rng = np.random.default_rng(seed)
    ramp = drift_knee * (t - t[0]) / (t[-1] - t[0])
    ang = {
        'knee': 108 + 36 * np.cos(np.radians(th - 180)) + ramp + rng.normal(0, noise, len(t)),
        'hip': 70 + 18 * np.cos(np.radians(th - 200)) + rng.normal(0, noise, len(t)),
        'torso': 40 + 1.0 * np.cos(np.radians(2 * th)) + rng.normal(0, noise, len(t)),
    }
    return th, t, _stroke_ids(theta_unw), ang


def test_drift_not_flagged_without_change():
    th, t, sid, ang = _rider_angles()
    d = ext.drift_metrics(ang, th, sid, t)
    assert d['available'] and d['strokes'] >= 20
    for key in ('knee_ext', 'hip_closed', 'torso'):
        it = d['items'][key]
        assert not it['flagged'] and abs(it['change']) < 1.5
        assert it['ci'][0] <= it['change'] <= it['ci'][1]


def test_drift_flags_real_change():
    th, t, sid, ang = _rider_angles(drift_knee=-5.0)
    d = ext.drift_metrics(ang, th, sid, t)
    it = d['items']['knee_ext']
    assert it['flagged'] and abs(it['change'] + 5.0) < 1.0
    assert it['ci'][1] < 0
    assert not d['items']['hip_closed']['flagged']


def test_drift_needs_enough_strokes_and_uses_back_roundness():
    th, t, sid, ang = _rider_angles(seconds=5.0)
    short = ext.drift_metrics(ang, th, sid, t)
    assert short['available'] is False and 'at least' in short['reason']
    th, t, sid, ang = _rider_angles()
    strokes = [{'t0': float(s), 't1': float(s) + 0.7, 'roundness': 4.0 + 0.25 * s} for s in range(16)]
    d = ext.drift_metrics(ang, th, sid, t, post={'strokes': strokes})
    br = d['items']['back_roundness']
    assert br['unit'] == 'pp' and br['flagged'] and abs(br['change'] - 3.75) <= 0.06


# --------------------------------------------------------------------------- #
# Ankle and wrist
# --------------------------------------------------------------------------- #
def test_ankle_and_heel_drop_at_crank_angles():
    th, t, sid, _ = _rider_angles(noise=0.0)
    ang = {'ankle': 105 + 10 * np.cos(np.radians(th - 180)),          # 115 at BDC, 105 at 3 o'clock
           'foot': 12 * np.sin(np.radians(th / 2)) ** 2 - 2}          # toe-down positive: 4 at 90, 10 at BDC
    a = ext.ankle_metrics(ang, th, sid)
    assert abs(a['ankle_bdc']['value'] - 115) < 0.3 and abs(a['ankle_three']['value'] - 105) < 0.3
    assert abs(a['heel_drop_three']['value'] + 4) < 0.5 and abs(a['heel_drop_bdc']['value'] + 10) < 0.5


def test_wrist_skips_backends_without_hand_points():
    n = 60
    tracks = {'wrist': np.tile([[200.0, 100.0]], (n, 1)), 'elbow': np.tile([[150.0, 120.0]], (n, 1))}
    frames = [{'right_wrist': (200.0, 100.0, 0.9)}] * n
    val, why = ext.wrist_metrics(frames, tracks, np.linspace(0, 720, n) % 360, np.repeat([0, 1], 30), 1.0, FPS)
    assert val is None and 'hand points' in why


# --------------------------------------------------------------------------- #
# Full engine path (fake detector) and report
# --------------------------------------------------------------------------- #
def _pose(t, hand_bend_deg=20.0):
    """Synthetic side-on pedalling rider (facing right) with hand points, at time t."""
    def knee_for(hip, ank, thigh=75.0, shank=70.0):
        d = np.linalg.norm(ank - hip)
        a = (thigh ** 2 - shank ** 2 + d ** 2) / (2 * d)
        hh = np.sqrt(max(thigh ** 2 - a ** 2, 0))
        u = (ank - hip) / d
        return hip + a * u - hh * np.array([u[1], -u[0]])
    hip, c, r = np.array([150.0, 100.0]), np.array([160.0, 165.0]), 25.0
    elbow, wrist = np.array([255.0, 95.0]), np.array([280.0, 110.0])
    fore = (wrist - elbow) / np.linalg.norm(wrist - elbow)
    a = np.radians(hand_bend_deg)   # rotate "up" (counter-clockwise on screen) by the bend
    hand_dir = np.array([fore[0] * np.cos(a) + fore[1] * np.sin(a), -fore[0] * np.sin(a) + fore[1] * np.cos(a)])
    out = {}
    for side, ph in (('right', 0.0), ('left', np.pi)):
        phi = 2 * np.pi * 1.5 * t + ph
        ank = c + r * np.array([np.sin(phi), -np.cos(phi)])
        pts = {'hip': hip, 'knee': knee_for(hip, ank), 'ankle': ank, 'heel': ank + [-12, 4], 'toe': ank + [22, 6],
               'shoulder': np.array([230.0, 60.0]), 'elbow': elbow, 'wrist': wrist,
               'ear': np.array([250.0, 40.0]),
               'index': wrist + 12 * hand_dir + [0, -2], 'pinky': wrist + 12 * hand_dir + [0, 2]}
        z = -0.2 if side == 'right' else 0.2
        for k, v in pts.items():
            out[f'{side}_{k}'] = (float(v[0]), float(v[1]), 0.95, z)
    out['nose'] = (262.0, 42.0, 0.95, 0.0)
    return out


class _Detector:
    def __init__(self):
        self.last_mask = None

    def process(self, frame, ts_ms=0):
        return _pose(ts_ms / 1000.0)

    def close(self):
        pass


def _video(tmp_path, n=300, size=(320, 240)):
    import cv2
    p = str(tmp_path / 'ride.avi')
    vw = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*'MJPG'), 30.0, size)
    for _ in range(n):
        vw.write(np.full((size[1], size[0], 3), 90, np.uint8))
    vw.release()
    return p


def test_engine_adds_extended_without_changing_scores(tmp_path, monkeypatch):
    from src import engine
    monkeypatch.setattr(pb, 'make_backend', lambda name, mode='video': _Detector())
    res = engine.analyze_video(_video(tmp_path), backend='mediapipe', profile_key='road_endurance')
    e = res['extended']
    json.dumps(e, allow_nan=False)
    # Ear sits 45 deg above the shoulder; the torso line is ~27 deg: head raised ~18 deg
    hip, sh, ear = np.array([150.0, 100.0]), np.array([230.0, 60.0]), np.array([250.0, 40.0])
    want = ext.signed_angle((sh - hip)[None], (ear - sh)[None], 1.0)[0]
    assert abs(e['neck']['value'] - want) < 0.5
    assert abs(e['wrist']['value'] - 20.0) < 3.0
    assert e['cadence']['cv_pct'] < 2.0 and abs(e['cadence']['min_rpm'] - 90) < 3
    assert e['drift']['available'] and not any(it['flagged'] for it in e['drift']['items'].values())
    # Purely informational: re-scoring with and without the extended block gives identical results
    before = {k: res[k] for k in ('score', 'statuses', 'recommendations', 'posture_check')}
    engine.score_result(res, 'road_endurance')
    res.pop('extended')
    engine.score_result(res, 'road_endurance')
    assert {k: res[k] for k in before} == before


def test_report_includes_extended_and_tolerates_old_fits():
    base = {'mode': 'video', 'profile': 'road_endurance', 'score': 80, 'metrics': {'knee_ext': 146.0},
            'statuses': {'knee_ext': 'ok'}, 'recommendations': [], 'warnings': [],
            'biomech': {'hip_sway_mm': 7.2}}
    full = dict(base, extended={
        'ankle': {'ankle_three': {'value': 101.0}, 'ankle_bdc': {'value': 115.0},
                  'heel_drop_three': {'value': -10.0}, 'heel_drop_bdc': {'value': -21.0}},
        'neck': {'value': 2.5, 'line_deg': 20.0}, 'wrist': {'value': -19.0},
        'cadence': {'cv_pct': 1.2, 'min_rpm': 80.0, 'max_rpm': 82.0},
        'smoothness': {'reliable': False, 'uniformity_pct': 50.0, 'dead_spot_at': 10.0},
        'drift': {'available': True, 'strokes': 12, 'items': {
            'knee_ext': {'change': -3.4, 'ci': [-5.0, -1.0], 'flagged': True, 'unit': 'deg'},
            'back_roundness': {'change': 0.4, 'ci': None, 'flagged': False, 'unit': 'pp'}}}})
    for res in (full, base, dict(base, extended=None), dict(base, mode='image')):
        assert report.generate_fit_report(res, {}).startswith(b'%PDF')
    assert len(report.generate_fit_report(full, {})) > len(report.generate_fit_report(base, {}))
