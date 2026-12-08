"""
OpenVelo Unit & Integration Test Suite.
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src import core
from src import kinematics as kin
from src import fit_profiles as fp
from src import pose_backends as pb
from src import report
from src import coach
from src import posture


def test_calculate_angle():
    # 90 degree right angle: (0, 1) -> (0, 0) -> (1, 0)
    ang = core.calculate_angle([0, 1], [0, 0], [1, 0])
    assert abs(ang - 90.0) < 1e-4

    # Straight line 180 degrees: (-1, 0) -> (0, 0) -> (1, 0)
    ang180 = core.calculate_angle([-1, 0], [0, 0], [1, 0])
    assert abs(ang180 - 180.0) < 1e-4


def test_horizontal_angle_folding():
    # Facing right 45 deg slope
    ang_r = core.calculate_angle_horizontal([0, 0], [1, 1])
    assert abs(ang_r - 45.0) < 1e-4

    # Facing left equivalent slope (should be folded into 0-90 acute angle)
    ang_l = core.calculate_angle_horizontal([0, 0], [-1, 1])
    assert abs(ang_l - 45.0) < 1e-4


def test_circle_fit():
    # Known circle at (10, 20) with radius 5, plus one gross outlier the robust fit must ignore
    angles = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    pts = np.column_stack([10 + 5 * np.cos(angles), 20 + 5 * np.sin(angles)])
    pts = np.vstack([pts, [[40.0, 40.0]]])
    fit = kin.fit_circle_robust(pts)
    assert fit is not None
    assert abs(fit['cx'] - 10.0) < 0.05 and abs(fit['cy'] - 20.0) < 0.05
    assert abs(fit['r'] - 5.0) < 0.05
    assert fit['coverage'] == 1.0


def test_crank_angle_convention():
    # Rider facing right: 12 o'clock = 0 deg, forward (3 o'clock) = 90, bottom = 180
    pts = np.array([[0, -1], [1, 0], [0, 1], [-1, 0]], float)
    th = kin.crank_angle(pts, 0, 0, fwd=1.0)
    assert np.allclose(th, [0, 90, 180, 270])
    # Facing left mirrors the forward direction
    assert np.allclose(kin.crank_angle(pts, 0, 0, fwd=-1.0), [0, 270, 180, 90])


def test_harmonic_fit_recovers_true_extremes_from_sparse_noisy_samples():
    # 20 strokes sampled at ~20 frames/stroke with jitter: no frame lands exactly on the peak
    rng = np.random.default_rng(0)
    theta = (np.arange(400) * 18.7) % 360
    truth = lambda t: 105 + 38 * np.cos(np.radians(t - 175)) + 4 * np.cos(np.radians(2 * (t - 175)))  # noqa: E731
    y = truth(theta) + rng.normal(0, 2.0, len(theta))
    fit = kin.harmonic_fit(theta, y)
    st = kin.curve_stats(fit['coef'])
    grid = np.arange(0, 360, 0.5)
    assert abs(st['max'] - truth(grid).max()) < 0.8
    assert abs(st['min'] - truth(grid).min()) < 0.8
    assert fit['r2'] > 0.98
    stroke = (np.arange(400) // 20).astype(int)
    ci = kin.bootstrap_ci(theta, y, stroke, lambda c: float(np.max(kin.eval_harmonic(c, kin.GRID))))
    assert ci[0] < st['max'] < ci[1] and ci[1] - ci[0] < 2.0


def test_viterbi_repairs_left_right_swaps():
    # Two limbs moving on opposite sides of a circle; the pose model swaps labels for 3 frames
    t = np.linspace(0, 4 * np.pi, 120)
    near = np.stack([np.column_stack([100 * np.cos(t), 100 * np.sin(t)])] * 2, axis=1)
    far = -near
    L, R = near.copy(), far.copy()
    L[50:53], R[50:53] = far[50:53], near[50:53]
    swapped = kin.viterbi_identity(L, R, scale=100.0)
    assert swapped[50:53].all() and swapped.sum() == 3


def test_personalized_ranges():
    base = fp.PROFILES['road_endurance']['ranges']
    ranges, notes = fp.personalize('road_endurance', 'limited', ['lower_back'])
    assert ranges['hip_closed'][0] == base['hip_closed'][0] + 8
    assert ranges['torso'][1] == base['torso'][1] + 8
    assert len(notes) == 2
    same, _ = fp.personalize('road_endurance')
    assert same == {k: tuple(v) for k, v in base.items()}


def test_fit_profiles_and_scoring():
    # Test optimal road endurance values
    metrics_optimal = {
        'knee_ext': 145.0,
        'knee_flex': 72.0,
        'hip_closed': 55.0,
        'torso': 50.0,
        'shoulder': 88.0,
        'elbow': 158.0,
    }
    score = fp.fit_score(metrics_optimal, 'road_endurance')
    assert score is not None and score >= 90

    # Test out of range saddle (low knee extension)
    metrics_low_saddle = dict(metrics_optimal, knee_ext=125.0)
    recs = fp.build_recommendations(metrics_low_saddle, 'road_endurance')
    assert any("Raise your saddle" in r['title'] for r in recs)


def test_pose_backends_available():
    avail = pb.available()
    assert 'mediapipe' in avail
    assert 'rtmpose' in avail
    assert 'yolo-pose' in avail


def test_yolo_foot_estimate():
    kp = {'right_knee': (100.0, 100.0, 0.9), 'right_ankle': (100.0, 200.0, 0.9)}
    pb.estimate_foot(kp, facing=1.0)
    assert kp['right_toe'][0] > kp['right_ankle'][0] > kp['right_heel'][0]
    pb.estimate_foot(kp, facing=-1.0)
    assert kp['right_toe'][0] < kp['right_ankle'][0] < kp['right_heel'][0]


def test_coach_notes():
    recs = [{'title': 'Raise saddle ~5 mm', 'detail': 'Low knee angle'}]
    text = coach.coach_notes(recs, 'Race road')
    assert "1. Raise saddle ~5 mm" in text and "Golden rule" in text
    assert "leave it alone" in coach.coach_notes([], 'Race road')


def test_pdf_generation_bytes():
    result = {
        'mode': 'video',
        'profile': 'road_endurance',
        'score': 85,
        'metrics': {'knee_ext': 146.0, 'torso': 48.0, 'shoulder': 88.0},
        'statuses': {'knee_ext': 'ok', 'torso': 'ok', 'shoulder': 'ok'},
        'recommendations': [{'title': 'Fit looks great', 'detail': 'All in range'}],
        'warnings': [],
    }
    pdf_bytes = report.generate_fit_report(result, snapshot_paths={})
    assert isinstance(pdf_bytes, bytes)
    assert len(pdf_bytes) > 1000
    assert pdf_bytes.startswith(b'%PDF')


def _torso_mask(bulge_px):
    """Side-on torso (rider facing right): hip at (100, 300), shoulder at (400, 200)."""
    import cv2
    m = np.zeros((500, 600), np.float32)
    hip, sh = np.array([100., 300.]), np.array([400., 200.])
    n, L = posture.dorsal_normal(hip, sh, 'right')
    s = np.linspace(0, 1, 50)[:, None]
    back = hip + s * (sh - hip) + n * (40 + bulge_px * np.sin(np.pi * s))
    chest = hip + s * (sh - hip) - n * 40
    cv2.fillPoly(m, [np.vstack([back, chest[::-1]]).astype(np.int32)], 1.0)
    return m, hip, sh


def test_back_roundness_flat_vs_rounded():
    flat = posture.back_profile(*_torso_mask(0), 'right')
    hunched = posture.back_profile(*_torso_mask(30), 'right')
    assert flat is not None and hunched is not None
    assert posture.roundness_index(flat[1]) < posture.NEUTRAL_MAX
    assert posture.roundness_index(hunched[1]) >= posture.ROUNDED_MIN
    assert posture.verdict_for(posture.roundness_index(hunched[1])) == 'rounded'


def test_posture_summary_strokes_and_timing():
    mask, hip, sh = _torso_mask(30)
    prof = posture.back_profile(mask, hip, sh, 'right')
    times = np.arange(90) / 30.0
    stroke_id = np.repeat([0, 1, 2], 30)
    post = posture.summarize([prof] * 90, times, stroke_id, fps=30.0)
    assert post['verdict'] == 'rounded' and len(post['strokes']) == 3
    assert post['timing']['avg'] == 1.0
    assert posture.back_recommendation(post)['metric'] == 'back'


def test_analysis_video_panel_draws_progressively():
    from src import video_export
    mask, hip, sh = _torso_mask(30)
    prof = posture.back_profile(mask, hip, sh, 'right')
    times = np.arange(90) / 30.0
    tracks = {'hip': np.column_stack([np.zeros(90), 300 + 5 * np.sin(times * 9)]),
              'shoulder': np.column_stack([np.zeros(90), np.full(90, 200.0)])}
    post = posture.summarize([prof] * 90, times, np.repeat([0, 1, 2], 30), tracks, fps=30.0)
    panel = video_export._Panel(post, times[-1])
    early, _ = panel.draw(0.5)
    late, texts = panel.draw(2.9)
    assert early.shape == (video_export.OUT_H, video_export.PANEL_W, 3)
    assert (late != panel.base).sum() > (early != panel.base).sum()
    assert any('Stroke' in t[1] for t in texts)


def test_trunk_falls_back_to_far_side_when_near_is_low_confidence():
    # MediaPipe/RTMPose always report every landmark, so "missing" means low confidence
    frames = [{'left_hip': (900.0, 900.0, 0.05), 'right_hip': (100.0, 200.0, 0.9),
               'left_shoulder': (300.0, 50.0, 0.9), 'right_shoulder': (320.0, 60.0, 0.9)}] * 5
    tracks, conf, _ = kin.near_side_tracks(frames, 'left')
    assert np.allclose(tracks['hip'], [100.0, 200.0]) and conf['hip'][0] >= kin.CONF_MIN
    assert np.allclose(tracks['shoulder'], [300.0, 50.0])


def test_smooth_phase_short_series_does_not_crash():
    th = (np.arange(12) * 30.0) % 360
    assert np.allclose(kin.smooth_phase(th, fps=60.0), th)


# --------------------------------------------------------------------------- #
# Regression tests: engine / report / pose_backends robustness
# --------------------------------------------------------------------------- #
def _iorobust_portrait_jpgs(tmp_path, keys, size=(72, 128)):
    import cv2
    paths = {}
    for k in keys:
        p = str(tmp_path / f"{k}.jpg")
        cv2.imwrite(p, np.full((size[1], size[0], 3), 128, np.uint8))
        paths[k] = p
    return paths


def test_iorobust_pdf_portrait_snapshots_stay_on_page(tmp_path, monkeypatch):
    # Portrait (9:16) phone clips: the third key frame used to be drawn below the page edge
    from fpdf import FPDF
    placed = []
    orig = FPDF.image

    def spy(self, *a, **kw):
        info = orig(self, *a, **kw)
        top = kw.get('y') if kw.get('y') is not None else self.get_y() - info.rendered_height
        placed.append((top + info.rendered_height, self.page_break_trigger))
        return info
    monkeypatch.setattr(FPDF, 'image', spy)
    base = {'mode': 'video', 'profile': 'road_endurance', 'score': 85, 'metrics': {'knee_ext': 146.0},
            'statuses': {'knee_ext': 'ok'}, 'recommendations': [], 'warnings': []}
    report.generate_fit_report(dict(base), _iorobust_portrait_jpgs(tmp_path, ('bdc', 'tdc', 'front')))
    report.generate_fit_report(dict(base, mode='image'), _iorobust_portrait_jpgs(tmp_path, ('photo',)))
    assert len(placed) == 4
    assert all(bottom <= limit + 0.5 for bottom, limit in placed)


def test_iorobust_pdf_unicode_rider_name():
    base = {'mode': 'video', 'profile': 'road_endurance', 'score': 85, 'metrics': {'knee_ext': 146.0},
            'statuses': {'knee_ext': 'ok'}, 'recommendations': [{'title': 'T ✓', 'detail': '中文 →'}],
            'warnings': []}
    for name in ('Zoë 😀', '山田太郎', 'a\nb\x00'):
        assert report.generate_fit_report(dict(base), {}, rider_name=name, coach_text='## 🚴 ✓').startswith(b'%PDF')


def test_iorobust_rtmpose_tracker_gets_model_mode(monkeypatch):
    # rtmlib <= 0.0.15 PoseTracker passes its own default mode to the solution, overriding the partial
    import types
    seen = {}

    class FakeTracker:
        def __init__(self, solution, mode='balanced', **kw):
            seen['mode'] = solution(mode=mode).mode

    class FakeBody:
        def __init__(self, mode='balanced', **kw):
            self.mode = mode
    monkeypatch.setitem(sys.modules, 'rtmlib', types.SimpleNamespace(BodyWithFeet=FakeBody, PoseTracker=FakeTracker))
    pb.RTMPoseBackend('video', 'x')
    assert seen['mode'] == 'performance'


def _iorobust_pose(t, w=320, h=240):
    """Synthetic side-on pedalling rider (facing right) at time t."""
    def knee_for(hip, ank, thigh=75.0, shank=70.0):
        d = np.linalg.norm(ank - hip)
        a = (thigh ** 2 - shank ** 2 + d ** 2) / (2 * d)
        hh = np.sqrt(max(thigh ** 2 - a ** 2, 0))
        u = (ank - hip) / d
        return hip + a * u + hh * np.array([u[1], -u[0]]) * -1
    hip, c, r = np.array([150.0, 100.0]), np.array([160.0, 165.0]), 25.0
    out = {}
    for side, ph in (('right', 0.0), ('left', np.pi)):
        phi = 2 * np.pi * 1.5 * t + ph
        ank = c + r * np.array([np.sin(phi), -np.cos(phi)])
        kn = knee_for(hip, ank)
        z = -0.2 if side == 'right' else 0.2
        pts = {'hip': hip, 'knee': kn, 'ankle': ank, 'heel': ank + [-12, 4], 'toe': ank + [22, 6],
               'shoulder': np.array([230.0, 60.0]), 'elbow': np.array([255.0, 95.0]),
               'wrist': np.array([280.0, 110.0]), 'ear': np.array([250.0, 40.0])}
        for k, v in pts.items():
            out[f'{side}_{k}'] = (float(v[0]), float(v[1]), 0.95, z)
    out['nose'] = (262.0, 42.0, 0.95, 0.0)
    return out


class _IorobustDetector:
    def __init__(self, fail_at=None):
        self.last_mask, self.closed, self.n, self.fail_at = None, False, 0, fail_at

    def process(self, frame, ts_ms=0):
        self.n += 1
        if self.fail_at is not None and self.n >= self.fail_at:
            raise RuntimeError("boom")
        self.last_mask = np.ones(frame.shape[:2], np.float32)
        return _iorobust_pose(ts_ms / 1000.0)

    def close(self):
        self.closed = True


def _iorobust_video(tmp_path, n=90, size=(320, 240)):
    import cv2
    p = str(tmp_path / 'clip.avi')
    vw = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*'MJPG'), 30.0, size)
    for _ in range(n):
        vw.write(np.full((size[1], size[0], 3), 90, np.uint8))
    vw.release()
    return p


def test_iorobust_video_back_track_is_strict_json(tmp_path, monkeypatch):
    # Back contours may have NaN interior stations; they must not leak into the JSON track
    import json
    from src import engine
    det = _IorobustDetector()
    monkeypatch.setattr(pb, 'make_backend', lambda name, mode='video': det)

    def fake_back(mask, raw, facing):
        hip, sh = np.array(raw['right_hip'][:2]), np.array(raw['right_shoulder'][:2])
        contour = hip + posture.STATIONS[:, None] * (sh - hip) + np.array([0.0, -8.0])
        contour[4] = np.nan   # an even station, kept by the track decimation
        off = np.full(len(contour), 0.05)
        off[4] = np.nan
        return contour, off
    monkeypatch.setattr(engine, '_back_profile', fake_back)
    res = engine.analyze_video(_iorobust_video(tmp_path), backend='mediapipe')
    assert det.closed
    back = res['track'].get('back')
    assert back and any(b for b in back)
    json.dumps(back, allow_nan=False)


def test_iorobust_video_detector_closed_on_error(tmp_path, monkeypatch):
    from src import engine
    det = _IorobustDetector(fail_at=5)
    monkeypatch.setattr(pb, 'make_backend', lambda name, mode='video': det)
    try:
        engine.analyze_video(_iorobust_video(tmp_path, n=20), backend='mediapipe')
        raised = False
    except RuntimeError:
        raised = True
    assert raised and det.closed


# --------------------------------------------------------------------------- #
# Web access control (needs httpx for FastAPI's TestClient)
# --------------------------------------------------------------------------- #
def _web_client(monkeypatch, token=None, hosts=('localhost', '127.0.0.1', '::1')):
    import pytest
    pytest.importorskip('httpx')
    from fastapi.testclient import TestClient
    from src.web import app as web
    monkeypatch.setattr(web, 'ACCESS_TOKEN', token)
    monkeypatch.setattr(web, 'ALLOWED_HOSTS', list(hosts))
    return TestClient(web.app, base_url='http://localhost:8501')


def test_web_rejects_unknown_host_header(monkeypatch):
    c = _web_client(monkeypatch)
    assert c.get('/api/config').status_code == 200
    assert c.get('/api/config', headers={'Host': 'attacker.example'}).status_code == 400
    assert c.get('/api/config', headers={'Host': '[::1]:8501'}).status_code == 200


def test_web_blocks_cross_origin_writes(monkeypatch):
    c = _web_client(monkeypatch)
    for origin in ('https://evil.example', 'null'):
        r = c.post('/api/jobs', data={'sample_id': 'videos/testvideo1.mp4'}, headers={'Origin': origin})
        assert r.status_code == 403, origin
        assert c.delete('/api/sessions/x', headers={'Origin': origin}).status_code == 403
    # same-origin request passes the guard (and then fails validation on the bad profile)
    r = c.post('/api/jobs', data={'profile': 'nope'}, headers={'Origin': 'http://localhost:8501'})
    assert r.status_code == 400


def test_web_access_token_flow(monkeypatch):
    c = _web_client(monkeypatch, token='s3cret-token', hosts=('*',))
    assert c.get('/api/config').status_code == 401
    assert c.get('/').status_code == 401
    assert c.get('/static/style.css').status_code == 200
    assert c.get('/?token=wrong').status_code == 401
    r = c.get('/?token=s3cret-token', follow_redirects=False)
    assert r.status_code == 303 and r.headers['location'] == '/'
    assert 'httponly' in r.headers['set-cookie'].lower()
    assert c.get('/api/config').status_code == 200          # cookie now stored by the client
    c.cookies.clear()
    assert c.get('/api/config', headers={'Authorization': 'Bearer s3cret-token'}).status_code == 200


# --------------------------------------------------------------------------- #
# Rider & bike measurements (src/bike_fit.py)
# --------------------------------------------------------------------------- #
from src import bike_fit as bf  # noqa: E402

DEMO_JSON = os.path.join(os.path.dirname(__file__), '..', 'assets', 'demo', 'result.json')


def _demo():
    import json
    with open(DEMO_JSON, encoding='utf-8') as f:
        return json.load(f)


def _bike_res(knee_ext=135.0, adj=9.0, saddle=735.0, inseam=84.0, profile='road_endurance', **metrics):
    ranges, _ = fp.personalize(profile)
    m = {'knee_ext': knee_ext, 'knee_flex': 70.0, 'hip_closed': 55.0, 'torso': 50.0, 'shoulder': 88.0, 'elbow': 155.0}
    m.update(metrics)
    return {'mode': 'video', 'profile': profile, 'metrics': m, 'ranges': {k: list(v) for k, v in ranges.items()},
            'biomech': {'saddle_adj_mm': adj}, 'rider': {'crank_mm': 172.5, 'inseam_cm': inseam},
            'bike': {'saddle_height_mm': saddle}}


def test_saddle_height_formulas():
    assert abs(bf.lemond_mm(84) - 741.72) < 1e-6                      # 0.883 x 840
    assert abs(bf.hamley_mm(84, 172.5) - (915.6 - 172.5)) < 1e-6      # 109% pedal-based minus crank
    assert abs(bf.hamley_mm(84, 172.5, 1.06) - (890.4 - 172.5)) < 1e-6
    # Ferrer-Roca: SH(cm) = 22.1 + 0.896 E - 0.15 KA, pedal-based. The paper quotes 108.6-110.4% of inseam
    # at 30-40 deg for its sample (mean inseam (10 x 87 + 13 x 82.5) / 23 = 84.46 cm)
    pct = [(bf.ferrer_roca_mm(84.46, a, 0) / 844.6) for a in (40, 30)]
    assert abs(pct[0] - 1.086) < 0.002 and abs(pct[1] - 1.104) < 0.002
    rows, band = bf.saddle_formulas(84, 172.5)
    assert [r['key'] for r in rows] == ['lemond', 'hamley', 'ferrer']
    assert band == [717.9, 743.1]
    assert bf.saddle_formulas(None) == ([], None)


def test_measurement_validation():
    assert bf.validate(inseam_cm=84, saddle_height_mm=735, saddle_setback_mm=-20, bar_drop_mm=-30,
                       stem_mm=100, reach_mm=520) is None
    assert bf.validate(inseam_cm=None, saddle_height_mm=None) is None
    assert 'inseam' in bf.validate(inseam_cm=30)
    assert 'saddle height' in bf.validate(saddle_height_mm=1500)
    assert 'setback' in bf.validate(saddle_setback_mm=400)
    assert 'drop' in bf.validate(bar_drop_mm=float('nan'))
    assert 'stem' in bf.validate(stem_mm=5)


def test_saddle_step_matches_plan_and_absolute_target():
    rng = (140, 150)
    assert fp.saddle_step_mm(145, rng, 5) == 0.0
    assert fp.saddle_step_mm(135, rng, 9.4) == 9.4
    assert fp.saddle_step_mm(155, rng, -30) == -15             # capped to one safe step
    assert fp.saddle_step_mm(139.5, rng, 0.5) == 2             # minimum useful step
    assert fp.saddle_step_mm(139.5, rng, None) == (145 - 139.5) * fp.MM_PER_KNEE_DEGREE

    res = _bike_res(knee_ext=135, adj=9.4)
    out = bf.assess(res)
    assert out['target_saddle_mm'] == 744 and out['video']['step_mm'] == 9.4
    assert out['current_vs_formulas'] == 'within'
    recs = fp.build_recommendations(res['metrics'], 'road_endurance', {'saddle_adj_mm': 9.4, 'mode': 'video'},
                                    ranges=res['ranges'])
    bf.annotate_recommendations(recs, out)
    saddle = [r for r in recs if r['metric'] == 'knee_ext'][0]
    assert saddle['title'] == 'Raise your saddle ~9 mm (to about 744 mm)'
    assert '735 mm now' in saddle['detail'] and saddle['target_mm'] == 744

    capped = bf.assess(_bike_res(knee_ext=160, adj=-24))
    assert capped['target_saddle_mm'] == 720 and capped['video']['capped']
    assert any('first step' in n for n in capped['notes'])
    keep = bf.assess(_bike_res(knee_ext=146, adj=None))
    assert keep['target_saddle_mm'] == 735 and keep['notes'][0].startswith('Keep your saddle at 735 mm')
    # Photo fits get the formulas but no video-derived target
    photo = _bike_res(knee_ext=146)
    photo['mode'] = 'image'
    assert bf.assess(photo)['target_saddle_mm'] is None


def test_bike_fit_tolerates_old_results():
    out = bf.assess({'metrics': {}, 'ranges': {}})
    assert out['formulas'] == [] and out['target_saddle_mm'] is None and out['crank'] is None
    d = _demo()
    d.pop('bike', None)
    out = bf.assess(d)
    assert out['inputs']['inseam_cm'] is None and out['video']['knee_ext'] > 0


def test_leg_length_cross_check():
    bio = {'thigh_mm': 430.0, 'shank_mm': 427.0, 'scale_source': 'rider height (178 cm)'}
    ok = bf.leg_check(bio, 84)
    assert ok['status'] == 'ok' and abs(ok['ratio'] - 857 / (1.02 * 840)) < 1e-3
    assert bf.leg_check(dict(bio, thigh_mm=560.0, shank_mm=520.0), 84)['status'] == 'warn'
    assert bf.leg_check(dict(bio, scale_source='inseam (84 cm)'), 84)['status'] == 'scaled'
    # Inseam edited after an inseam-scaled analysis: cross-check against the new value, suggest re-analysing
    edited = bf.leg_check(dict(bio, scale_source='inseam (84 cm)'), 100)
    assert edited['status'] == 'warn' and 'Re-analyse' in edited['text']
    assert bf.leg_check(bio, None) is None


def test_crank_simulation_on_demo_geometry():
    d = _demo()
    sim = bf.crank_simulation(d)
    by = {r['crank_mm']: r for r in sim}
    cur = by[172.5]
    assert abs(cur['knee_flex'] - d['metrics']['knee_flex']) <= 0.05     # calibrated to the measurement
    assert abs(cur['hip_closed'] - d['metrics']['hip_closed']) <= 0.05
    # Shorter cranks (saddle raised to match) open the knee and hip at the top, monotonically
    shorter = [by[c] for c in sorted(by) if c <= 172.5]
    assert all(a['knee_flex'] > b['knee_flex'] for a, b in zip(shorter, shorter[1:]))
    assert all(a['hip_closed'] > b['hip_closed'] for a, b in zip(shorter, shorter[1:]))
    gain5 = by[167.5]['knee_flex'] - cur['knee_flex']
    assert 0.8 < gain5 < 3.0 and by[167.5]['saddle_change_mm'] == 5
    d['mode'] = 'image'
    assert bf.crank_simulation(d) is None


def test_crank_advice_is_cautious():
    sim = [{'crank_mm': c, 'saddle_change_mm': 172.5 - c, 'knee_flex': 70 + (172.5 - c) * 0.3,
            'hip_closed': 47 + (172.5 - c) * 0.2} for c in (160, 162.5, 165, 167.5, 170, 172.5, 175)]
    # In range: no change, even for a short inseam (rules of thumb are only a cross-check)
    ok = bf.crank_advice(_bike_res(knee_ext=145, inseam=72, hip_closed=55), sim)
    assert ok['status'] == 'ok' and ok['suggest_mm'] is None and 'longer than the inseam' in ok['guide_note']
    # Closed hip in a TT position: the smallest change that reaches the target
    # A sub-degree shortfall isn't a reason to buy cranks (same margins as the plan's hip/knee items)
    near = bf.crank_advice(_bike_res(knee_ext=145, profile='tri_tt', hip_closed=39.5, knee_flex=63.0), sim)
    assert near['status'] == 'ok' and near['suggest_mm'] is None
    res = _bike_res(knee_ext=145, profile='tri_tt', hip_closed=37.0)
    adv = bf.crank_advice(res, [dict(r, hip_closed=r['hip_closed'] - 9) for r in sim])
    assert adv['status'] == 'consider' and adv['suggest_mm'] == 162.5 and adv['enough'] is True  # 40 deg reached
    assert 'Raise the saddle by the same 10 mm' in adv['summary']
    # Not reachable within 15 mm: suggest ~10 mm shorter and say it may not be enough
    adv = bf.crank_advice(res, [dict(r, hip_closed=r['hip_closed'] - 20) for r in sim])
    assert adv['suggest_mm'] == 162.5 and adv['enough'] is False and 'may not be enough' in adv['summary']
    # Front-of-hip pain alone is a reason; never suggest longer cranks
    res = _bike_res(knee_ext=145, hip_closed=60)
    res['rider']['pains'] = ['hip']
    adv = bf.crank_advice(res, sim)
    assert adv['status'] == 'consider' and adv['suggest_mm'] < 172.5
    adv = bf.crank_advice(res, None)
    assert adv['suggest_mm'] == 167.5
    rec = bf.crank_recommendation({'crank': adv})
    assert rec['priority'] == 3 and rec['title'] == 'Consider 167.5 mm cranks'


def test_stem_and_bar_drop_context():
    res = _bike_res(knee_ext=145, shoulder=75.0)
    res['bike']['stem_mm'] = 100
    res['bike']['bar_drop_mm'] = 80
    res['rider']['flexibility'] = 'limited'
    out = bf.assess(res)
    recs = fp.build_recommendations(res['metrics'], 'road_endurance', {}, ranges=res['ranges'])
    bf.annotate_recommendations(recs, out)
    reach = [r for r in recs if r['metric'] == 'shoulder'][0]
    assert 'try a 110 mm stem' in reach['detail'].replace('trying', 'try')
    assert any('Holliday & Swart' in n for n in out['notes'])


def test_score_result_adds_targets_and_pdf_section():
    from src import engine
    d = _demo()
    engine.set_measurements(d, 84, {'saddle_height_mm': 735.0})
    engine.score_result(d, 'tri_tt', 'average', [])
    assert d['bike_fit']['inputs']['saddle_height_mm'] == 735 and d['bike_fit']['formula_band_mm']
    import json
    json.dumps(d['bike_fit'], allow_nan=False)
    pdf = report.generate_fit_report(d, {}, coach_text='x')
    assert pdf[:4] == b'%PDF' and len(pdf) > 1500


def test_video_job_uses_inseam_scale_and_stores_bike(tmp_path, monkeypatch):
    import json
    from src import engine
    det = _IorobustDetector()
    monkeypatch.setattr(pb, 'make_backend', lambda name, mode='video': det)
    res = engine.analyze_video(_iorobust_video(tmp_path), backend='mediapipe', rider_height_cm=175,
                               inseam_cm=80, bike={'saddle_height_mm': 700.0})
    bio = res['biomech']
    assert bio['scale_source'] == 'inseam (80 cm)'
    assert abs(bio['thigh_mm'] + bio['shank_mm'] - 1.02 * 800) < 1.0
    assert res['rider']['inseam_cm'] == 80 and res['bike']['saddle_height_mm'] == 700
    assert res['bike_fit']['target_saddle_mm'] is not None
    assert res['bike_fit']['leg_check']['status'] == 'scaled'
    json.dumps(res['bike_fit'], allow_nan=False)
    # Rescoring with a different inseam keeps the analysis-time scale but no longer claims it's from the new one
    engine.set_measurements(res, 90)
    engine.score_result(res, res['profile'])
    assert res['bike_fit']['leg_check']['status'] != 'scaled' and 'Re-analyse' in res['bike_fit']['leg_check']['text']


def _session_client(monkeypatch, tmp_path):
    import json
    c = _web_client(monkeypatch)
    from src.web import app as web
    monkeypatch.setattr(web, 'SESSIONS_DIR', str(tmp_path))
    d = _demo()
    d.pop('bike_fit', None)
    d['id'] = 'old-fit'
    os.makedirs(tmp_path / 'old-fit')
    with open(tmp_path / 'old-fit' / 'result.json', 'w', encoding='utf-8') as f:
        json.dump(d, f)
    return c


def test_web_rescore_with_bike_inputs(monkeypatch, tmp_path):
    import json
    c = _session_client(monkeypatch, tmp_path)
    # An old session (no bike data) still loads, with an input-free check added on the fly
    old = c.get('/api/sessions/old-fit').json()
    assert old['bike_fit']['inputs']['saddle_height_mm'] is None
    body = {'profile': 'tri_tt', 'inseam_cm': 84, 'saddle_height_mm': 735, 'bar_drop_mm': 90}
    r = c.post('/api/sessions/old-fit/rescore', json=body)
    assert r.status_code == 200
    data = r.json()
    assert data['rider']['inseam_cm'] == 84 and data['bike']['saddle_height_mm'] == 735
    assert data['bike_fit']['target_saddle_mm'] is not None and data['bike_fit']['formula_band_mm']
    with open(tmp_path / 'old-fit' / 'result.json', encoding='utf-8') as f:
        assert json.load(f)['bike']['bar_drop_mm'] == 90
    # Leaving fields out keeps them (the riding-style dropdown); explicit null clears one
    kept = c.post('/api/sessions/old-fit/rescore', json={'profile': 'road_race'}).json()
    assert kept['bike']['saddle_height_mm'] == 735 and kept['rider']['inseam_cm'] == 84
    cleared = c.post('/api/sessions/old-fit/rescore', json={'profile': 'road_race', 'saddle_height_mm': None}).json()
    assert cleared['bike']['saddle_height_mm'] is None and cleared['bike']['bar_drop_mm'] == 90
    assert cleared['bike_fit']['target_saddle_mm'] is None
    # Out-of-range values are rejected before anything is saved
    assert c.post('/api/sessions/old-fit/rescore', json={'profile': 'tri_tt', 'inseam_cm': 300}).status_code == 400
    assert c.get('/api/sessions/old-fit/report.pdf').status_code == 200


def test_web_job_validates_measurements(monkeypatch):
    c = _web_client(monkeypatch)
    for field, value in (('inseam', '20'), ('saddle_height_mm', '2000'), ('bar_drop_mm', '900'), ('stem_mm', '1')):
        r = c.post('/api/jobs', data={'sample_id': 'videos/testvideo1.mp4', field: value})
        assert r.status_code == 400, field
        assert c.post('/api/analyze', data={'sample_id': 'images/1.jpg', field: value}).status_code == 400
