"""Measured flexibility tests (src/flexibility.py): keypoint geometry, categories, precedence, web endpoints."""
import json
import math
import os
import sys

import cv2
import numpy as np
import pytest

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src import engine, report  # noqa: E402
from src import flexibility as fx  # noqa: E402

DEMO_JSON = os.path.join(os.path.dirname(__file__), '..', 'assets', 'demo', 'result.json')
SIZE = (1200, 800)


def _rot(v, deg):
    """Rotate a 2D image-space vector by deg (positive = clockwise on screen, since y points down)."""
    a = math.radians(deg)
    return np.array([v[0] * math.cos(a) - v[1] * math.sin(a), v[0] * math.sin(a) + v[1] * math.cos(a)])


def _kp(points, conf=0.95):
    return {k: (float(v[0]), float(v[1]), conf) for k, v in points.items()}


def supine(deficit=30.0, hip_flex=90.0, head='left', raised='right', other_flat=True):
    """Lying on the back, side-on: one thigh raised to hip_flex, knee short of straight by deficit."""
    hd = -1 if head == 'left' else 1           # +x toward the head
    hip = np.array([600.0, 560.0])
    shoulder = hip + np.array([hd * 300.0, 0.0])
    feet_dir = np.array([-hd, 0.0])             # along the floor, toward the feet
    # Thigh: from pointing at the feet (0 deg flexion) up toward vertical (90) and past it toward the head
    up = np.array([0.0, -1.0])
    ang = math.radians(hip_flex)
    thigh_dir = feet_dir * math.cos(ang) + up * math.sin(ang)
    knee = hip + thigh_dir * 220
    # Full extension continues the thigh; the deficit folds the shank back toward the feet
    straight = thigh_dir
    sign = 1 if hd < 0 else -1                   # rotate toward the feet side
    shank_dir = _rot(straight, sign * deficit)
    if np.dot(shank_dir, feet_dir) < np.dot(straight, feet_dir) - 1e-9:
        shank_dir = _rot(straight, -sign * deficit)
    ankle = knee + shank_dir * 210
    other = 'left' if raised == 'right' else 'right'
    flat_knee = hip + feet_dir * 220 if other_flat else hip + (feet_dir + up) / math.sqrt(2) * 220
    flat_ankle = flat_knee + feet_dir * 210
    pts = {'left_shoulder': shoulder + [0, 3], 'right_shoulder': shoulder - [0, 3],
           f'{raised}_hip': hip, f'{raised}_knee': knee, f'{raised}_ankle': ankle,
           f'{other}_hip': hip + [2, 2], f'{other}_knee': flat_knee, f'{other}_ankle': flat_ankle,
           'nose': shoulder + [hd * 60, -10]}
    return _kp(pts)


def toe_touch(ftf_cm=8.0, hip_flex=100.0, knee_bend=0.0, facing='right', height=175.0, px_per_cm=2.5,
              feet=True):
    """Standing forward bend, side-on. Fingertips ftf_cm above (+) or past (-) the floor."""
    f = 1 if facing == 'right' else -1
    floor_y = 760.0
    ankle = np.array([600.0, floor_y - fx.ANKLE_PER_HEIGHT * height * px_per_cm])
    shank = fx.SHANK_PER_HEIGHT * height * px_per_cm
    thigh = 0.245 * height * px_per_cm
    knee = ankle + _rot(np.array([0.0, -shank]), f * knee_bend)
    hip = knee + np.array([0.0, -thigh])
    trunk = 0.30 * height * px_per_cm
    # Trunk folds forward from vertical-up by hip_flex (toward the facing direction)
    shoulder = hip + _rot(np.array([0.0, -trunk]), f * hip_flex)
    wrist_y = floor_y - (ftf_cm + fx.HAND_PER_HEIGHT * height) * px_per_cm
    wrist = np.array([ankle[0] + f * 40, wrist_y])
    pts = {'left_shoulder': shoulder, 'right_shoulder': shoulder + [3, 2],
           'left_hip': hip, 'right_hip': hip + [2, 1], 'left_knee': knee, 'right_knee': knee + [2, 0],
           'left_ankle': ankle, 'right_ankle': ankle + [2, 0],
           'left_wrist': wrist + [0, -6], 'right_wrist': wrist}
    if feet:
        pts.update({'left_heel': [ankle[0] - f * 20, floor_y - 2], 'right_heel': [ankle[0] - f * 20, floor_y - 1],
                    'left_toe': [ankle[0] + f * 50, floor_y], 'right_toe': [ankle[0] + f * 50, floor_y - 1]})
    return _kp(pts)


# --------------------------------------------------------------------------- #
# Knee extension test geometry
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize('head', ['left', 'right'])
@pytest.mark.parametrize('raised', ['left', 'right'])
def test_kea_angles_both_orientations(head, raised):
    m = fx.measure(supine(32, 90, head, raised), SIZE, 'kea')
    assert m['side'] == raised
    assert m['deficit_deg'] == pytest.approx(32, abs=0.5)
    assert m['hip_flexion_deg'] == pytest.approx(90, abs=1)
    assert m['valid'] and m['category'] == 'limited'
    assert not any('side-on' in w for w in m['warnings'])


@pytest.mark.parametrize('deficit,cat', [(5, 'flexible'), (10, 'flexible'), (15, 'average'), (20, 'average'),
                                         (21, 'limited'), (45, 'limited')])
def test_kea_categories(deficit, cat):
    m = fx.measure(supine(deficit), SIZE, 'kea')
    assert m['deficit_deg'] == pytest.approx(deficit, abs=0.5) and m['category'] == cat


@pytest.mark.parametrize('hip', [65, 115])
def test_kea_hip_gate(hip):
    m = fx.measure(supine(15, hip), SIZE, 'kea')
    assert m['hip_flexion_deg'] == pytest.approx(hip, abs=1)
    assert not m['valid'] and m['category'] is None and m['quality'] == 'poor'
    assert any('instead of 90°' in w for w in m['warnings'])
    # Within tolerance still counts
    assert fx.measure(supine(15, 100), SIZE, 'kea')['valid']


def test_kea_other_leg_lifted_or_not_lying_is_not_graded():
    m = fx.measure(supine(15, other_flat=False), SIZE, 'kea')
    assert any('other leg flat' in w for w in m['warnings']) and not m['valid'] and m['category'] is None
    # Sitting up (e.g. a cycling photo): trunk far from horizontal
    kp = supine(15)
    for k in ('left_shoulder', 'right_shoulder'):
        kp[k] = (kp[k][0] + 200, kp[k][1] - 260, 0.95)
    m = fx.measure(kp, SIZE, 'kea')
    assert m['trunk_deg'] > 30 and not m['valid'] and any('lying on your back' in w for w in m['warnings'])
    # The server re-checks the stored angles too
    assert not fx.kea_valid({'deficit_deg': 15, 'hip_flexion_deg': 90, 'trunk_deg': 50})
    assert fx.kea_valid({'deficit_deg': 15, 'hip_flexion_deg': 90, 'trunk_deg': 5, 'other_thigh_deg': 3})


def test_kea_missing_leg_is_analysis_error():
    kp = supine()
    for k in list(kp):
        if k.endswith('_ankle'):
            kp[k] = (kp[k][0], kp[k][1], 0.1)
    with pytest.raises(engine.AnalysisError):
        fx.measure(kp, SIZE, 'kea')
    # Out of frame counts as not seen
    kp = supine()
    for k in list(kp):
        if k.endswith('_knee'):
            kp[k] = (kp[k][0], -40.0, 0.9)
    with pytest.raises(engine.AnalysisError):
        fx.measure(kp, SIZE, 'kea')


def test_not_side_on_warns():
    kp = supine(15)
    kp['left_shoulder'] = (kp['left_shoulder'][0], kp['left_shoulder'][1] - 200, 0.95)  # far shoulder
    m = fx.measure(kp, SIZE, 'kea')
    assert any('side-on' in w for w in m['warnings']) and m['quality'] == 'fair'


# --------------------------------------------------------------------------- #
# Toe touch geometry
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize('facing', ['left', 'right'])
@pytest.mark.parametrize('ftf,cat', [(15, 'limited'), (6, 'limited'), (2, 'average'), (-5, 'average'),
                                     (-10, 'flexible'), (-16, 'flexible')])
def test_toe_touch_distance_sign_and_category(facing, ftf, cat):
    m = fx.measure(toe_touch(ftf, facing=facing), SIZE, 'toe_touch', height_cm=175)
    assert m['ftf_cm'] == pytest.approx(ftf, abs=0.6)   # + = fingertips above the floor
    assert m['category'] == cat and m['valid']
    assert m['hip_flexion_deg'] == pytest.approx(100, abs=1)
    assert m['knee_angle_deg'] == pytest.approx(180, abs=1)
    assert not m['height_assumed']


def test_toe_touch_scale_from_height():
    # A taller rider photographed at the same pixel size: cm scale follows the given height
    m = fx.measure(toe_touch(10, height=190), SIZE, 'toe_touch', height_cm=190)
    assert m['ftf_cm'] == pytest.approx(10, abs=0.6)
    unknown = fx.measure(toe_touch(10), SIZE, 'toe_touch')
    assert unknown['height_assumed'] and any('No height' in w for w in unknown['warnings'])
    assert unknown['ftf_cm'] == pytest.approx(10, abs=0.6)  # default 175 cm matches the fixture


def test_toe_touch_gates():
    bent = fx.measure(toe_touch(-12, knee_bend=25), SIZE, 'toe_touch', height_cm=175)
    assert not bent['valid'] and bent['category'] is None and any('knees are bent' in w for w in bent['warnings'])
    upright = fx.measure(toe_touch(40, hip_flex=20), SIZE, 'toe_touch', height_cm=175)
    assert not upright['valid'] and any('forward bend' in w for w in upright['warnings'])


def test_toe_touch_floor_from_ankle_without_feet():
    m = fx.measure(toe_touch(4, feet=False), SIZE, 'toe_touch', height_cm=175)
    assert m['ftf_cm'] == pytest.approx(4, abs=1.0)
    assert any('floor is estimated' in w for w in m['warnings'])


def test_toe_touch_needs_hands():
    kp = toe_touch()
    del kp['left_wrist'], kp['right_wrist']
    with pytest.raises(engine.AnalysisError):
        fx.measure(kp, SIZE, 'toe_touch')


# --------------------------------------------------------------------------- #
# Precedence and validation
# --------------------------------------------------------------------------- #
def _kea(d, hip=90):
    return {'deficit_deg': d, 'hip_flexion_deg': hip, 'knee_angle_deg': 180 - d}


def _toe(c, knee=178, hip=100):
    return {'ftf_cm': c, 'knee_angle_deg': knee, 'hip_flexion_deg': hip}


def test_resolve_precedence():
    assert fx.resolve('flexible') == ('flexible', None)
    cat, rec = fx.resolve('flexible', {'kea': _kea(32)})
    assert cat == 'limited' and rec['source'] == 'measured' and rec['basis'] == 'kea'
    assert rec['self_report'] == 'flexible' and rec['summary'] == 'knee extension deficit 32°'
    # Knee extension beats the toe touch
    cat, rec = fx.resolve('average', {'kea': _kea(8), 'toe_touch': _toe(12)})
    assert cat == 'flexible' and rec['basis'] == 'kea'
    assert rec['tests']['toe_touch']['category'] == 'limited'
    # An invalid knee test falls through to the toe touch, then to the self-report
    cat, rec = fx.resolve('average', {'kea': _kea(8, hip=60), 'toe_touch': _toe(-12)})
    assert cat == 'flexible' and rec['basis'] == 'toe_touch' and rec['tests']['kea']['category'] is None
    cat, rec = fx.resolve('limited', {'kea': _kea(8, hip=60)})
    assert cat == 'limited' and rec['source'] == 'self' and rec['basis'] is None


def test_resolve_schober_is_one_sided():
    cat, rec = fx.resolve('average', {'kea': _kea(5), 'schober_cm': 3.5})
    assert cat == 'average' and rec['schober_adjusted']           # flexible -> average
    cat, rec = fx.resolve('average', {'kea': _kea(15), 'schober_cm': 4.0})
    assert cat == 'limited'                                       # average -> limited
    cat, rec = fx.resolve('average', {'kea': _kea(15), 'schober_cm': 8.0})
    assert cat == 'average' and not rec['schober_adjusted']       # never pushes toward flexible
    cat, rec = fx.resolve('average', {'schober_cm': 3.0})         # Schober alone adjusts the self-report
    assert cat == 'limited' and rec['source'] == 'measured'
    cat, rec = fx.resolve('flexible', {'schober_cm': 7.0})
    assert cat == 'flexible' and rec['source'] == 'self'


def test_validate_rejects_bad_payloads():
    with pytest.raises(ValueError):
        fx.validate('nope')
    with pytest.raises(ValueError):
        fx.validate({'tests': {'kea': {'deficit_deg': 'x'}}})
    with pytest.raises(ValueError):
        fx.validate({'tests': {'kea': {'deficit_deg': float('nan')}}})
    with pytest.raises(ValueError, match='minus 15'):
        fx.validate({'tests': {'schober_cm': 21.5}})       # the total distance, not the increase
    sr, tests = fx.validate({'self_report': 'limited', 'tests': {
        'kea': dict(_kea(30), category='flexible', valid=True, extra='ignored'), 'schober_cm': 6}})
    assert sr == 'limited' and set(tests['kea']) == {'deficit_deg', 'hip_flexion_deg', 'knee_angle_deg'}
    assert fx.resolve(sr, tests)[0] == 'limited'            # client category ignored


def test_describe():
    assert fx.describe({'flexibility': 'average'}) == 'Average (self-reported)'
    _, rec = fx.resolve('average', {'kea': _kea(32)})
    assert fx.describe({'flexibility': 'limited', 'flexibility_test': rec}) == \
        'Limited (measured: knee extension deficit 32°)'


def test_annotate_draws_both_tests():
    img = np.full((800, 1200, 3), 90, np.uint8)
    for test, kp in (('kea', supine(25)), ('toe_touch', toe_touch(-4))):
        m = fx.measure(kp, SIZE, test, height_cm=175)
        out = fx.annotate(img, m)
        assert out.shape == img.shape and (out != img).any()


# --------------------------------------------------------------------------- #
# Web: /api/flexibility, create_job field, rescore
# --------------------------------------------------------------------------- #
def _client(monkeypatch, tmp_path=None):
    pytest.importorskip('httpx')
    from fastapi.testclient import TestClient
    from src.web import app as web
    monkeypatch.setattr(web, 'ACCESS_TOKEN', None)
    monkeypatch.setattr(web, 'ALLOWED_HOSTS', ['localhost', '127.0.0.1', '::1'])
    if tmp_path is not None:
        monkeypatch.setattr(web, 'SESSIONS_DIR', str(tmp_path))
    return TestClient(web.app, base_url='http://localhost:8501')


class _FakeDetector:
    def __init__(self, kp):
        self.kp = kp

    def process(self, frame, ts_ms=0):
        return self.kp

    def close(self):
        pass


def _png():
    ok, buf = cv2.imencode('.png', np.full((SIZE[1], SIZE[0], 3), 120, np.uint8))
    return buf.tobytes()


def _mock_pose(monkeypatch, kp):
    from src import pose_backends as pb
    monkeypatch.setattr(pb, 'make_backend', lambda name='mediapipe', mode='video': _FakeDetector(kp))
    monkeypatch.setattr(engine, 'resolve_backend', lambda b: 'mediapipe')


def test_web_flexibility_endpoint(monkeypatch):
    c = _client(monkeypatch)
    _mock_pose(monkeypatch, supine(28))
    r = c.post('/api/flexibility', data={'test': 'kea'}, files={'file': ('kea.png', _png(), 'image/png')})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d['test'] == 'kea' and d['category'] == 'limited' and d['deficit_deg'] == pytest.approx(28, abs=0.5)
    assert d['image'].startswith('data:image/jpeg;base64,') and 'points' not in d
    _mock_pose(monkeypatch, toe_touch(-12))
    r = c.post('/api/flexibility', data={'test': 'toe_touch', 'height_cm': '175'},
               files={'file': ('toe.jpg', _png(), 'image/jpeg')})
    assert r.status_code == 200 and r.json()['category'] == 'flexible'
    cfg = c.get('/api/config').json()
    assert cfg['flex_tests']['kea']['limited_above_deg'] == 20


def test_web_flexibility_endpoint_errors(monkeypatch):
    c = _client(monkeypatch)
    _mock_pose(monkeypatch, supine())
    png = _png()
    assert c.post('/api/flexibility', data={'test': 'kea'}).status_code == 400            # no file
    r = c.post('/api/flexibility', data={'test': 'kea'}, files={'file': ('clip.mp4', b'xx', 'video/mp4')})
    assert r.status_code == 400 and 'photo' in r.json()['detail'].lower()
    r = c.post('/api/flexibility', data={'test': 'splits'}, files={'file': ('a.png', png, 'image/png')})
    assert r.status_code == 400
    r = c.post('/api/flexibility', data={'test': 'toe_touch', 'height_cm': '20'},
               files={'file': ('a.png', png, 'image/png')})
    assert r.status_code == 400
    r = c.post('/api/flexibility', data={'test': 'kea'}, files={'file': ('a.png', b'not an image', 'image/png')})
    assert r.status_code == 422 and "couldn't read" in r.json()['detail'].lower()
    _mock_pose(monkeypatch, {})
    r = c.post('/api/flexibility', data={'test': 'kea'}, files={'file': ('a.png', png, 'image/png')})
    assert r.status_code == 422 and 'nobody found' in r.json()['detail'].lower()
    kp = supine()
    for k in [k for k in kp if k.endswith('_knee')]:
        kp[k] = (kp[k][0], kp[k][1], 0.05)
    _mock_pose(monkeypatch, kp)
    r = c.post('/api/flexibility', data={'test': 'kea'}, files={'file': ('a.png', png, 'image/png')})
    assert r.status_code == 422 and 'raised leg' in r.json()['detail']
    # Cross-origin POSTs are blocked like every other write
    r = c.post('/api/flexibility', data={'test': 'kea'}, files={'file': ('a.png', png, 'image/png')},
               headers={'Origin': 'https://evil.example'})
    assert r.status_code == 403


def _write(tmp_path, sid, data):
    data = dict(data, id=sid)
    os.makedirs(tmp_path / sid, exist_ok=True)
    with open(tmp_path / sid / 'result.json', 'w', encoding='utf-8') as f:
        json.dump(data, f)


def _demo():
    with open(DEMO_JSON, encoding='utf-8') as f:
        return json.load(f)


def test_web_rescore_with_measured_flexibility(monkeypatch, tmp_path):
    c = _client(monkeypatch, tmp_path)
    d = _demo()
    d['rider'] = dict(d.get('rider') or {}, flexibility='flexible')
    d['rider'].pop('flexibility_test', None)
    _write(tmp_path, 'fit-1', d)
    base = c.post('/api/sessions/fit-1/rescore', json={'profile': 'road_endurance', 'flexibility': 'flexible'}).json()
    assert base['ranges']['hip_closed'] == [47, 62] and 'flexibility_test' not in base['rider']
    payload = {'self_report': 'flexible', 'tests': {'kea': _kea(32)}}
    r = c.post('/api/sessions/fit-1/rescore', json={'profile': 'road_endurance', 'flexibility': 'flexible',
                                                    'flexibility_test': payload})
    assert r.status_code == 200, r.text
    m = r.json()
    assert m['rider']['flexibility'] == 'limited' and m['ranges']['hip_closed'] == [55, 70]
    ft = m['rider']['flexibility_test']
    assert ft['source'] == 'measured' and ft['self_report'] == 'flexible' and 'image' not in json.dumps(ft)
    # Omitted keeps the measurement even though the page echoes a (conflicting) flexibility
    kept = c.post('/api/sessions/fit-1/rescore', json={'profile': 'road_race', 'flexibility': 'flexible'}).json()
    assert kept['rider']['flexibility'] == 'limited' and kept['rider']['flexibility_test']['self_report'] == 'flexible'
    # The PDF shows it
    pdf = c.get('/api/sessions/fit-1/report.pdf')
    assert pdf.status_code == 200
    assert report._latin(f"Flexibility: {fx.describe(kept['rider'])}") == \
        'Flexibility: Limited (measured: knee extension deficit 32 deg)'
    # Bad payloads are 400 and change nothing
    bad = c.post('/api/sessions/fit-1/rescore', json={'profile': 'road_race',
                                                      'flexibility_test': {'tests': {'schober_cm': 22}}})
    assert bad.status_code == 400 and 'minus 15' in bad.json()['detail']
    # null clears it: back to the stored self-report
    cleared = c.post('/api/sessions/fit-1/rescore', json={'profile': 'road_endurance', 'flexibility': 'limited',
                                                          'flexibility_test': None}).json()
    assert cleared['rider']['flexibility'] == 'flexible' and 'flexibility_test' not in cleared['rider']


def test_pdf_contains_flexibility_line(monkeypatch):
    class Plain(report.BikeFitPDF):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.set_compression(False)
    monkeypatch.setattr(report, 'BikeFitPDF', Plain)
    d = _demo()
    _, rec = fx.resolve('average', {'kea': _kea(32), 'toe_touch': _toe(6), 'schober_cm': 6.5})
    d['rider'] = dict(d.get('rider') or {}, flexibility='limited', flexibility_test=rec)
    pdf = report.generate_fit_report(d, {}, rider_name='T')
    assert rb'Flexibility: Limited \(measured: knee extension deficit 32 deg' in pdf  # fpdf escapes parentheses
    assert b'Flexibility tests' in pdf and b'Modified Schober: +6.5 cm' in pdf
    d['rider'] = {'flexibility': 'average'}
    assert rb'Flexibility: Average \(self-reported\)' in report.generate_fit_report(d, {})


def test_web_job_validates_flexibility_test(monkeypatch, tmp_path):
    c = _client(monkeypatch, tmp_path)
    for bad in ('{not json', '[1,2]', json.dumps({'tests': {'kea': {'deficit_deg': -5}}})):
        r = c.post('/api/jobs', data={'sample_id': 'videos/testvideo1.mp4', 'flexibility_test': bad})
        assert r.status_code == 400
    assert not os.listdir(tmp_path)  # rejected before a session folder exists


def test_toe_touch_height_proportion_and_summary_rounding():
    m = fx.measure(toe_touch(8.75), SIZE, 'toe_touch', height_cm=175)
    assert m['ftf_pct_height'] == pytest.approx(5.0, abs=0.3)   # 8.75 cm of 175 cm
    _, tests = fx.validate({'tests': {'toe_touch': {k: m[k] for k in ('ftf_cm', 'ftf_pct_height', 'knee_angle_deg',
                                                                      'hip_flexion_deg')}}})
    assert 'ftf_pct_height' in tests['toe_touch']
    # Half-up like the browser's Math.round (Python's round() would give 30)
    assert fx.resolve('average', {'kea': _kea(30.5)})[1]['summary'] == 'knee extension deficit 31°'
