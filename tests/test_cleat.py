"""
Tests for the cleat fore-aft / pedal-spindle search (src/cleat.py) on synthetic
riders whose true spindle position in the shoe is known.
"""
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src import cleat  # noqa: E402
from src import kinematics as kin  # noqa: E402
from src import report  # noqa: E402


def _rider(a=0.62, b=0.08, fwd=1.0, r=60.0, L=96.0, fps=30.0, seconds=15.0, rpm=88.0, noise=1.5, seed=0,
           pitch0=8.0, amp1=11.0, amp2=3.0, squash=1.0):
    """
    Heel/toe tracks (px) of a shoe whose pedal spindle sits at heel + a*(toe-heel) + b*|toe-heel|*n,
    on a crank of radius r, with ~22 deg of ankling, Gaussian keypoint jitter and the pipeline's
    smoothing. squash < 1 compresses x (camera turned off square).
    """
    rng = np.random.default_rng(seed)
    t = np.arange(0, seconds, 1 / fps)
    th = rpm * 6.0 * t
    thr = np.radians(th)
    spindle = np.column_stack([400 + fwd * r * np.sin(thr), 300 - r * np.cos(thr)])
    phi = np.radians(pitch0 + amp1 * np.sin(thr + np.radians(40)) + amp2 * np.sin(2 * thr))  # toe-down +
    u = np.column_stack([fwd * np.cos(phi), np.sin(phi)])
    n = fwd * np.column_stack([-u[:, 1], u[:, 0]])
    heel = spindle - a * L * u - b * L * n
    toe = heel + L * u
    for p in (heel, toe):
        p[:, 0] = 400 + (p[:, 0] - 400) * squash
    heel = kin.smooth(heel + rng.normal(0, noise, heel.shape), fps)
    toe = kin.smooth(toe + rng.normal(0, noise, toe.shape), fps)
    return heel, toe, th % 360, np.floor(th / 360).astype(int), fps, spindle


def _search(**kw):
    fwd = kw.get('fwd', 1.0)
    heel, toe, theta, sid, fps, _ = _rider(**kw)
    return cleat.search(heel, toe, fwd, theta, sid, fps)


# --------------------------------------------------------------------------- #
# Geometry
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize('fwd, toe_dx', [(1.0, 100.0), (-1.0, -100.0)])
def test_sole_normal_points_down_for_a_level_foot(fwd, toe_dx):
    heel = np.array([[300.0, 400.0]])
    toe = heel + [[toe_dx, 0.0]]
    _, L, n = cleat.foot_frame(heel, toe, fwd)
    assert L[0] == pytest.approx(100.0)
    assert n[0] == pytest.approx([0.0, 1.0])        # image y is down: toward the pedal
    p = cleat.spindle_point(heel, toe, fwd, 0.6, 0.1)
    assert p[0] == pytest.approx([300.0 + 0.6 * toe_dx, 410.0])


def test_spindle_point_follows_the_foot_when_it_pitches():
    """A toe-down foot (facing right) puts the sole normal down and backward."""
    heel = np.array([[0.0, 0.0]])
    toe = np.array([[np.cos(np.radians(30)), np.sin(np.radians(30))]]) * 100
    _, _, n = cleat.foot_frame(heel, toe, 1.0)
    assert n[0, 1] > 0.8 and n[0, 0] < 0


# --------------------------------------------------------------------------- #
# Recovery
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize('fwd', [1.0, -1.0])
def test_recovers_a_known_spindle(fwd):
    out = _search(a=0.62, b=0.08, fwd=fwd)
    assert out['accepted'], out['reason']
    assert abs(out['a'] - 0.62) <= 0.03
    assert abs(out['b'] - 0.08) <= 0.03
    assert out['a_ci'][0] <= 0.62 <= out['a_ci'][1]
    assert out['confidence'] in ('high', 'moderate')
    assert 'behind the ball of the foot' in out['interpretation'] and 'Paton 2009' in out['interpretation']


def test_recovers_a_mid_foot_cleat():
    out = _search(a=0.55, b=0.12)
    assert out['accepted'], out['reason']
    assert abs(out['a'] - 0.55) <= 0.03 and abs(out['b'] - 0.12) <= 0.03
    assert 'mid-foot' in out['interpretation']


def test_default_ball_of_foot_is_not_reported_as_a_change():
    out = _search(a=cleat.DEFAULT_A, b=0.0)
    assert not out['accepted'] and out['a'] is None and out['offset_mm'] is None
    assert 'ball of the foot' in out['reason']
    assert abs(out['diagnostics']['best_a'] - cleat.DEFAULT_A) <= 0.02


def test_offset_mm_uses_scale_and_sign():
    heel, toe, theta, sid, fps, _ = _rider(a=0.62, b=0.08)
    s = 172.5 / 60.0                       # mm per px, from an independent scale
    out = cleat.search(heel, toe, 1.0, theta, sid, fps, mm_per_px=s, crank_mm=172.5, scale_independent=True)
    assert out['accepted']
    # spindle behind the ball: negative, about (0.62 - 0.72) x 96 px x s = -27.6 mm
    assert out['offset_mm'] == pytest.approx((out['a'] - 0.72) * 96 * s, abs=2.0)
    assert out['offset_mm'] < -15
    assert out['diagnostics']['radius_term'] is True


# --------------------------------------------------------------------------- #
# Rejection
# --------------------------------------------------------------------------- #
def test_rejects_noisy_foot_tracking():
    out = _search(a=0.62, b=0.08, noise=6.0)
    assert not out['accepted'] and out['a'] is None


def test_rejects_short_clip():
    out = _search(seconds=4.0)
    assert not out['accepted'] and 'strokes' in out['reason']


def test_rejects_low_frame_rate():
    out = _search(fps=15.0)
    assert not out['accepted'] and 'frame rate' in out['reason']


def test_rejects_without_ankling():
    out = _search(amp1=2.0, amp2=0.5)
    assert not out['accepted'] and 'foot angle' in out['reason']


def test_rejects_when_camera_not_side_on():
    heel, toe, theta, sid, fps, _ = _rider()
    out = cleat.search(heel, toe, 1.0, theta, sid, fps, side_overlap=0.5)
    assert not out['accepted'] and 'side-on' in out['reason']


@pytest.mark.parametrize('squash', [0.98, 0.97, 0.96])
@pytest.mark.parametrize('seed', [0, 1])
def test_slightly_oblique_camera_is_rejected_or_bracketed(squash, seed):
    """An oval pedal path can mimic a foot offset: either no answer, or a range that holds the truth."""
    out = _search(a=0.62, b=0.08, squash=squash, seed=seed)
    tol = cleat.FINE_DA      # one fine-grid step
    assert (not out['accepted']) or (out['a_ci'][0] - tol <= 0.62 <= out['a_ci'][1] + tol)


@pytest.mark.parametrize('scale_err', [0.85, 1.15])
def test_scale_error_does_not_block_or_bias_much(scale_err):
    """Body-proportion scales can be ~5-15 % off; the crank-length term is only a tie-breaker."""
    heel, toe, theta, sid, fps, _ = _rider(a=0.62, b=0.08)
    out = cleat.search(heel, toe, 1.0, theta, sid, fps, mm_per_px=172.5 / 60.0 * scale_err, crank_mm=172.5,
                       scale_independent=True)
    assert out['accepted'], out['reason']
    assert abs(out['a'] - 0.62) <= 0.03 and out['a_ci'][0] <= 0.62 <= out['a_ci'][1]


def test_bootstrap_off_does_not_crash_when_accepted():
    heel, toe, theta, sid, fps, _ = _rider()
    out = cleat.search(heel, toe, 1.0, theta, sid, fps, bootstrap=False)
    assert out['accepted'] and out['a_ci'] is not None


# --------------------------------------------------------------------------- #
# compute(): kinematics result in, JSON-safe dict out
# --------------------------------------------------------------------------- #
def _kin_res(fwd=1.0, mm_per_px=2.0, scale_source='rider height (178 cm)', nan_frames=True, **kw):
    heel, toe, theta, sid, fps, spindle = _rider(fwd=fwd, **kw)
    knee = spindle + [fwd * 25.0, -220.0]           # knee 25 px ahead of the spindle, always
    if nan_frames:
        heel[5:8] = np.nan
        knee[40] = np.nan
    return {'theta': theta, 'method': 'harmonic', 'fps': fps, 'stroke_id': sid,
            'tracks': {'heel': heel, 'toe': toe, 'knee': knee},
            'derived': {'facing': 'right' if fwd > 0 else 'left', 'mm_per_px': mm_per_px,
                        'scale_source': scale_source}}


@pytest.mark.parametrize('fwd', [1.0, -1.0])
def test_compute_recomputes_knee_vs_spindle(fwd):
    out = cleat.compute(_kin_res(fwd=fwd), crank_mm=172.5)
    json.dumps(out, allow_nan=False)
    assert out['accepted'], out['reason']
    assert out['kops_mm'] == pytest.approx(25.0 * 2.0, abs=6.0)


def test_compute_is_json_safe_and_tolerant():
    for res in (_kin_res(noise=6.0), _kin_res(seconds=4.0), _kin_res(scale_source='crank circle (172.5 mm)'),
                _kin_res(mm_per_px=None, scale_source=None)):
        out = cleat.compute(res, crank_mm=172.5)
        json.dumps(out, allow_nan=False)
        assert set(out) >= {'a', 'b', 'a_ci', 'accepted', 'reason', 'offset_mm', 'interpretation', 'confidence'}
    assert cleat.compute({'theta': None, 'method': 'percentile'}) is None
    out = cleat.compute(_kin_res(), synthetic_feet=True)
    assert not out['accepted'] and 'estimates the foot' in out['reason']
    # all-NaN feet
    res = _kin_res()
    res['tracks']['heel'][:] = np.nan
    out = cleat.compute(res)
    json.dumps(out, allow_nan=False)
    assert not out['accepted']


def test_crank_scale_is_not_used_for_the_radius_term():
    out = cleat.compute(_kin_res(scale_source='crank circle (172.5 mm)'), crank_mm=172.5)
    assert out['diagnostics'].get('radius_term') is False


# --------------------------------------------------------------------------- #
# Presentation (CLI / PDF), including fits saved before this existed
# --------------------------------------------------------------------------- #
def test_kops_display_prefers_found_spindle_only_when_accepted():
    assert cleat.kops_display({'kops_mm': 40.0}) == (40.0, 'estimated ball of the foot')
    assert cleat.kops_display({'kops_mm': 40.0, 'cleat': None})[0] == 40.0
    assert cleat.kops_display({'kops_mm': 40.0, 'cleat': {'accepted': False, 'kops_mm': None}})[0] == 40.0
    assert cleat.kops_display({'kops_mm': 40.0, 'cleat': {'accepted': True, 'kops_mm': 12.0}}) == \
        (12.0, 'found pedal spindle')
    assert cleat.kops_display(None) == (None, 'estimated ball of the foot')
    assert cleat.summary_line(None) is None
    assert 'not located' in cleat.summary_line({'accepted': False, 'reason': 'x'})


def test_report_shows_cleat_and_tolerates_old_fits():
    base = {'mode': 'video', 'profile': 'road_endurance', 'score': 80, 'metrics': {'knee_ext': 146.0},
            'statuses': {'knee_ext': 'ok'}, 'recommendations': [], 'warnings': [],
            'biomech': {'hip_sway_mm': 7.2, 'kops_mm': 30.0}}
    found = cleat.compute(_kin_res(), crank_mm=172.5)
    rejected = cleat.compute(_kin_res(noise=6.0), crank_mm=172.5)
    for c in (found, rejected, None):
        res = dict(base, biomech=dict(base['biomech'], cleat=c))
        assert report.generate_fit_report(res, {}).startswith(b'%PDF')
    assert report.generate_fit_report(base, {}).startswith(b'%PDF')


def test_engine_adds_cleat_without_changing_scores(tmp_path, monkeypatch):
    from src import engine
    from src import pose_backends as pb
    from test_extended import _Detector, _video
    monkeypatch.setattr(pb, 'make_backend', lambda name, mode='video': _Detector())
    res = engine.analyze_video(_video(tmp_path), backend='mediapipe', profile_key='road_endurance')
    assert 'cleat' in res['biomech']
    json.dumps(res['biomech']['cleat'], allow_nan=False)
    before = {k: res[k] for k in ('score', 'statuses', 'recommendations', 'metrics')}
    res['biomech'].pop('cleat')
    engine.score_result(res, 'road_endurance')
    assert {k: res[k] for k in before} == before
