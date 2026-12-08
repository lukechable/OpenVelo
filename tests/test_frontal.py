"""Front-view (frontal plane) analysis: synthetic rider, findings, web validation and JSON safety."""
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src import frontal  # noqa: E402
from src import report  # noqa: E402

HEIGHT_CM = 175.0
SHANK_PX = 0.246 * HEIGHT_CM * 10      # 1 px = 1 mm in the synthetic scene
HALF_HIP = 90.0
CX, HIP_Y = 640.0, 300.0
RPM, FPS, SECONDS = 90.0, 30.0, 20.0

# Ground truth (mm; + = knee outward, - = inward toward the top tube)
LEFT_OFF = lambda th: -5 + 12 * np.cos(th)                    # noqa: E731  ptp 24, TDC +7, BDC -17
RIGHT_OFF = lambda th: -15 + 15 * np.cos(th) + 5 * np.sin(th)  # noqa: E731  ptp 31.6, TDC 0, 90deg -10
TILT_MEAN_MM, TILT_AMP_MM = 6.0, 6.0                          # left hip lower by 6 mm, rocking +-6 mm
HIP_SWAY, SH_SWAY = 5.0, 8.0


def synth_front(camera='front', noise=1.0, swap_every=37, seed=3, drop_toe=False):
    """Two legs circling with known lateral knee offsets and a pelvic tilt, seen from the front or rear."""
    rng = np.random.default_rng(seed)
    n = int(SECONDS * FPS)
    times = np.arange(n) / FPS
    # rider's left appears on the image right from the front, on the image left from behind
    side_x = {'left': 1.0, 'right': -1.0} if camera == 'front' else {'left': -1.0, 'right': 1.0}
    frames = []
    for i, t in enumerate(times):
        th_l = 2 * np.pi * RPM / 60 * t
        th = {'left': th_l, 'right': th_l + np.pi}
        f = {}
        sway = HIP_SWAY * np.sin(th_l)
        dy = TILT_MEAN_MM + TILT_AMP_MM * np.sin(th_l)            # left hip y - right hip y
        for side in ('left', 'right'):
            sx = side_x[side]
            hip = np.array([CX + sx * HALF_HIP + sway, HIP_Y + (dy / 2 if side == 'left' else -dy / 2)])
            knee_y = HIP_Y + 260 - 110 * np.cos(th[side])         # highest (smallest y) at phase 0
            ankle = np.array([CX + sx * (HALF_HIP + 10), knee_y + SHANK_PX])
            frac = (knee_y - hip[1]) / (ankle[1] - hip[1])
            line_x = hip[0] + (ankle[0] - hip[0]) * frac
            off = (LEFT_OFF if side == 'left' else RIGHT_OFF)(th[side])
            knee = np.array([line_x + sx * off, knee_y])
            toe = ankle + np.array([sx * 4.0, 25.0])
            sh = np.array([CX + sx * 190 + SH_SWAY * np.sin(th_l), 80.0])
            for name, p in (('hip', hip), ('knee', knee), ('ankle', ankle), ('toe', toe), ('heel', ankle + [0, 10]),
                            ('shoulder', sh)):
                if drop_toe and name in ('toe', 'heel'):
                    continue
                q = p + rng.normal(0, noise, 2)
                f[f'{side}_{name}'] = (float(q[0]), float(q[1]), 0.95)
        f['nose'] = (CX, 40.0, 0.9 if camera == 'front' else 0.2)
        if swap_every and i % swap_every == 5:   # the pose model swaps left/right labels now and then
            for j in ('hip', 'knee', 'ankle'):
                f[f'left_{j}'], f[f'right_{j}'] = f[f'right_{j}'], f[f'left_{j}']
        frames.append(f)
    return frames, times


@pytest.mark.parametrize('camera', ['front', 'rear'])
def test_front_metrics_recovered(camera):
    frames, times = synth_front(camera)
    out = frontal.analyze_front(frames, times, rider_height_cm=HEIGHT_CM)
    fr = out['frontal']
    assert out['method'] == 'harmonic'
    assert fr['camera'] == camera
    assert fr['unit'] == 'mm'
    assert abs(fr['scale']['mm_per_px'] - 1.0) < 0.03
    assert abs(fr['phase']['cadence_rpm'] - RPM) < 1.5
    assert abs(fr['phase']['lr_offset_deg'] - 180) < 10
    L, R = fr['legs']['left'], fr['legs']['right']
    assert abs(L['excursion'] - 24.0) < 3.0, L
    assert abs(R['excursion'] - 2 * np.hypot(15, 5)) < 3.0, R
    assert L['excursion_ci'][0] <= L['excursion'] <= L['excursion_ci'][1]
    # reported offsets are + inward (toward the top tube): the negated ground truth
    assert abs(L['at_tdc'] + 7.0) < 3.0 and abs(L['at_bdc'] - 17.0) < 3.0
    assert abs(R['at_tdc'] - 0.0) < 3.0 and abs(R['at_power'] - 10.0) < 3.5
    # power-phase (30-150 deg) peak inward drift: left 5 - 12 cos(150 deg) = 15.4 mm
    assert abs(L['power_medial_max'] - (5 + 12 * np.cos(np.radians(30)))) < 3.0
    assert L['knee_over_foot_90'] is not None
    # left - right at TDC = -7 mm: the right knee sits further in
    assert fr['symmetry']['further_in_tdc'] == 'right'
    assert fr['symmetry']['further_in_bdc'] == 'right'
    assert abs(fr['sway']['ankle_spacing'] - 2 * (HALF_HIP + 10)) < 3.0
    pel = fr['pelvis']
    exp_mean = np.mean(np.degrees(np.arctan2(TILT_MEAN_MM + TILT_AMP_MM * np.sin(np.linspace(0, 2 * np.pi, 360)),
                                             2 * HALF_HIP)))
    assert abs(pel['tilt_deg'] - exp_mean) < 0.5, pel
    assert abs(pel['height_diff'] - TILT_MEAN_MM) < 1.0
    assert abs(pel['rock_deg'] - 2 * np.degrees(np.arctan(TILT_AMP_MM / (2 * HALF_HIP)))) < 0.8
    assert pel['low_side'] == 'left'
    assert abs(fr['sway']['hip'] - 2 * HIP_SWAY) < 2.0
    assert abs(fr['sway']['shoulder'] - 2 * SH_SWAY) < 2.5
    assert L['ankle_travel'] < 4.0
    # knee trace: left loop to the right of the centre line when seen from the front
    tr = fr['trace']
    assert np.mean(tr['left']['x']) > 0 > np.mean(tr['right']['x'])
    # TDC (first grid point) is the knee's highest point
    assert tr['left']['y'][0] == max(tr['left']['y'])


def test_front_scale_falls_back_to_hip_width_percent():
    frames, times = synth_front(drop_toe=True)
    fr = frontal.analyze_front(frames, times)['frontal']
    assert fr['unit'] == '%' and fr['unit_label'] == '% of hip width'
    assert abs(fr['legs']['left']['excursion'] - 100 * 24.0 / (2 * HALF_HIP)) < 1.5
    assert fr['legs']['left']['toe_travel'] is None


def test_front_findings_and_grading():
    frames, times = synth_front()
    fr = frontal.analyze_front(frames, times, rider_height_cm=HEIGHT_CM)['frontal']
    finds = frontal.findings(fr)
    keys = {f['key'] for f in finds}
    # 7 mm L/R difference at TDC is below the 10 mm note; BDC differs by 13 mm -> reported first
    assert finds[0]['key'] == 'symmetry_bdc' and 'Right knee tracks 13 mm further in' in finds[0]['title']
    assert 'pelvic_tilt' in keys and 'medial_left' in keys
    assert not any(f['severity'] == 'watch' for f in finds)   # ~4 deg rock is typical
    # absolute knee travel is never graded (2-8 cm is natural variation, not a threshold)
    assert fr['legs']['left']['status'] == 'info'
    big = json.loads(json.dumps(fr))
    big['legs']['left']['excursion'] = 120.0
    big['pelvis']['status'] = 'watch'
    big['pelvis']['rock_deg'] = 8.0
    finds = frontal.findings(big, pains=('knee_front',))
    assert {f['key'] for f in finds if f['severity'] == 'watch'} == {'pelvic_rock'}
    assert "front-of-knee pain" in next(f['detail'] for f in finds if f['key'] == 'medial_left')
    recs = frontal.recommendations_from(finds)
    assert recs and all({'priority', 'title', 'detail'} <= set(r) for r in recs)
    assert frontal.checks(fr)


def test_front_unusable_capture_is_not_graded():
    """A side-on clip (or no modelled stroke) must not produce grades or directional advice."""
    frames, times = synth_front()
    out = frontal.analyze_front(frames, times, rider_height_cm=HEIGHT_CM)
    fr = json.loads(json.dumps(out['frontal']))
    fr['pelvis']['status'] = 'watch'
    fr['pelvis']['rock_deg'] = 40.0
    for quality, method in (({'frontal_ratio': 0.2}, 'harmonic'), ({'frontal_ratio': 0.9}, 'percentile')):
        res = {'mode': 'front', 'frontal': fr, 'method': method, 'quality': quality, 'rider': {}}
        frontal.score_front(res, 'road_endurance')
        assert [f['key'] for f in res['findings']] == ['refilm']
        assert not any(c['status'] == 'watch' for c in res['checks'])
        assert 'Start on the' not in res['findings'][0]['detail']
        assert 'Re-film' in frontal.coach_notes(res)
    # a good capture keeps the grade
    res = {'mode': 'front', 'frontal': fr, 'method': 'harmonic', 'quality': {'frontal_ratio': 0.9}, 'rider': {}}
    frontal.score_front(res, 'road_endurance')
    assert any(f['key'] == 'pelvic_rock' and f['severity'] == 'watch' for f in res['findings'])
    notes = frontal.coach_notes(res)
    assert 'Front-view summary' in notes and 'angles' not in notes


def test_front_result_is_strict_json_and_pdf(tmp_path):
    frames, times = synth_front()
    # gaps: a few frames with no detection at all
    for i in range(100, 104):
        frames[i] = {}
    out = frontal.analyze_front(frames, times, rider_height_cm=HEIGHT_CM)
    res = {'mode': 'front', 'frontal': out['frontal'], 'warnings': [], 'quality': {'grade': 'good'},
           'biomech': {'cadence_rpm': out['frontal']['phase']['cadence_rpm']}, 'rider': {}}
    frontal.score_front(res, 'road_endurance')
    json.dumps(res, allow_nan=False)
    panel = frontal.render_trace_panel(out['frontal'])
    assert panel.shape[0] > 100 and panel.std() > 1
    import cv2
    p = str(tmp_path / 'snap_kneetrace.jpg')
    cv2.imwrite(p, panel)
    pdf = report.generate_front_report(res, {'kneetrace': p}, coach_text='Notes', rider_name='Zoë')
    assert pdf[:4] == b'%PDF' and len(pdf) > 2000


def test_front_video_pipeline_end_to_end(tmp_path, monkeypatch):
    """Full video entry point with a fake pose backend: snapshots, overlay track, strict JSON."""
    import cv2
    from src import pose_backends as pb
    frames, times = synth_front()
    k = 0.25   # the synthetic scene is ~1300 px tall; draw it into a 320 x 320 clip

    class Det:
        last_mask, closed = None, False

        def process(self, frame, ts_ms=0):
            i = min(int(round(ts_ms / 1000.0 * FPS)), len(frames) - 1)
            return {n: (v[0] * k, v[1] * k, v[2]) for n, v in frames[i].items()}

        def close(self):
            self.closed = True
    det = Det()
    monkeypatch.setattr(pb, 'make_backend', lambda name, mode='video': det)
    p = str(tmp_path / 'front.avi')
    vw = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*'MJPG'), FPS, (320, 320))
    for _ in range(int(12 * FPS)):
        vw.write(np.full((320, 320, 3), 90, np.uint8))
    vw.release()
    res = frontal.analyze_front_video(p, backend='mediapipe', rider_height_cm=HEIGHT_CM)
    assert det.closed and res['mode'] == 'front' and res['method'] == 'harmonic'
    assert {'ltdc', 'lbdc', 'rtdc', 'rbdc', 'kneetrace'} <= set(res['snapshots'])
    assert res['track']['paths']['left'] and len(res['track']['t']) == len(res['track']['theta'])
    assert abs(res['frontal']['legs']['left']['excursion'] - 24.0) < 4.0
    assert res['quality']['grade'] in ('good', 'fair')
    res['snapshots'] = {key: {'title': s['title']} for key, s in res['snapshots'].items()}
    json.dumps(res, allow_nan=False)


def test_front_trace_panel_handles_any_span():
    # % units from a tiny hip width can give spans of thousands; the axis must still render
    frames, times = synth_front()
    fr = frontal.analyze_front(frames, times, rider_height_cm=HEIGHT_CM)['frontal']
    for k in (0.001, 1.0, 400.0):
        big = json.loads(json.dumps(fr))
        for s in ('left', 'right'):
            t = big['trace'][s]
            for key in ('x', 'y'):
                t[key] = [v * k for v in t[key]]
                t['samples'][key] = [v * k for v in t['samples'][key]]
        assert frontal.render_trace_panel(big).std() > 1
    assert frontal._nice_step(12000, 5) == 5000 and frontal._nice_step(9, 5) == 2


def test_front_degenerate_input_does_not_crash():
    frames = [{} for _ in range(50)]
    out = frontal.analyze_front(frames, np.arange(50) / 30.0)
    assert out['method'] == 'percentile'
    assert out['frontal']['legs'] == {}
    assert frontal.findings(out['frontal']) == []


# --------------------------------------------------------------------------- #
# Web: `view` field validation and front-only endpoints
# --------------------------------------------------------------------------- #
def _client(monkeypatch):
    pytest.importorskip('httpx')
    from fastapi.testclient import TestClient
    from src.web import app as web
    monkeypatch.setattr(web, 'ALLOWED_HOSTS', ['*'])
    monkeypatch.setattr(web, 'ACCESS_TOKEN', None)
    return web, TestClient(web.app, base_url='http://localhost:8501')


def test_web_view_validation(monkeypatch):
    web, c = _client(monkeypatch)
    r = c.post('/api/jobs', data={'sample_id': 'videos/testvideo1.mp4', 'view': 'top'})
    assert r.status_code == 400 and 'view' in r.json()['detail'].lower()
    r = c.post('/api/jobs', data={'sample_id': 'images/1.jpg', 'view': 'front'})
    assert r.status_code == 400 and 'video' in r.json()['detail'].lower()
    r = c.post('/api/analyze', data={'sample_id': 'videos/testvideo1.mp4', 'view': 'sideways'})
    assert r.status_code == 400


def test_web_front_session_endpoints(monkeypatch, tmp_path):
    web, c = _client(monkeypatch)
    monkeypatch.setattr(web, 'SESSIONS_DIR', str(tmp_path))
    frames, times = synth_front()
    out = frontal.analyze_front(frames, times, rider_height_cm=HEIGHT_CM)
    sid = 'front-test'
    os.makedirs(tmp_path / sid)
    res = {'mode': 'front', 'view': 'front', 'frontal': out['frontal'], 'warnings': [], 'snapshots': {},
           'quality': {'grade': 'good'}, 'biomech': {}, 'rider': {}, 'backend': 'mediapipe',
           'backend_name': 'MediaPipe', 'source': {'sample': 'videos/testvideo1.mp4', 'type': 'video'}}
    frontal.score_front(res, 'road_endurance')
    res['frontal']['legs']['left']['excursion'] = float('nan')   # must still be saved as strict JSON
    res.update({'id': sid, 'created': '2026-01-01T00:00:00+00:00', 'title': 't'})
    web._save(sid, res)
    assert c.get(f'/api/sessions/{sid}/analysis.mp4').status_code == 400
    assert c.get(f'/api/sessions/{sid}/report.pdf').status_code == 200
    r = c.post(f'/api/sessions/{sid}/rescore', json={'profile': 'road_race', 'pains': ['knee_front']})
    assert r.status_code == 200 and r.json()['mode'] == 'front' and r.json()['profile'] == 'road_race'
    lst = c.get('/api/sessions').json()['sessions']
    assert any(s['id'] == sid and s['mode'] == 'front' for s in lst)
