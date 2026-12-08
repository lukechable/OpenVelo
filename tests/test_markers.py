"""
Sticker calibration mode (src/markers.py).

Clips are rendered on the fly (tests/marker_synth.py) into pytest's tmp dirs: a side-view rider with
fluorescent dots at known offsets from the joints, and a fake pose model with a deliberate markerless
bias. Nothing generated is written to the repo.
"""
import json
import math
import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.dirname(__file__))

import marker_synth as ms  # noqa: E402
from src import engine, markers as mk, pose_backends as pb, report  # noqa: E402

DISTRACTOR = (362.0, 160.0)   # same-colour dot the knee sticker passes within one dot diameter of


def _run(path, markers, monkeypatch=None):
    det = ms.FakeDetector()
    mp = monkeypatch or pytest.MonkeyPatch()
    mp.setattr(pb, 'make_backend', lambda name, mode='video': det)
    try:
        return engine.analyze_video(path, backend='mediapipe', markers=markers)
    finally:
        if monkeypatch is None:
            mp.undo()


def _px(track, lm):
    fw, fh = track['size']
    return np.array([[np.nan, np.nan] if v is None else [v[0] * fw, v[1] * fh] for v in track['markers'][lm]])


def _strip(res):
    out = dict(res)
    out['snapshots'] = {k: {kk: vv for kk, vv in v.items() if kk != 'jpg'} for k, v in res['snapshots'].items()}
    return out


@pytest.fixture(scope='module')
def clean_run(tmp_path_factory):
    d = tmp_path_factory.mktemp('markers')
    path = str(d / 'green.avi')
    gt = ms.synth_clip(path, colour='green')
    res = _run(path, 'green')
    off = _run(path, 'off')
    return gt, res, off, d


def test_check_mode():
    assert mk.check_mode(None) == 'off' and mk.check_mode('') == 'off'
    assert mk.check_mode(' Green ') == 'green' and mk.check_mode('auto') == 'auto'
    assert mk.check_mode('purple') is None and mk.check_mode(3) is None
    assert mk.make_detector('off') is None and mk.make_detector('pink').colours == ['pink']
    assert mk.make_detector('auto').colours == list(mk.COLOURS)


def test_detect_blobs_subpixel_centroids_and_shape_filter():
    img = np.full((240, 320, 3), 110, np.uint8)
    true = [(80.3, 60.7), (200.55, 150.25)]
    for p in true:
        ms._dot(img, p, ms.DOT_BGR['green'], r=5.0)
    cv2.line(img, (20, 200), (140, 205), ms.DOT_BGR['green'], 4)    # a stripe, not a dot
    img[20, 300] = ms.DOT_BGR['green']                               # a single-pixel speck
    blobs = mk.detect_blobs(cv2.cvtColor(img, cv2.COLOR_BGR2HSV), mk.COLOURS['green']['ranges'])
    assert len(blobs) == 2
    for p in true:
        d = np.min(np.hypot(blobs[:, 0] - p[0], blobs[:, 1] - p[1]))
        assert d < 0.15, d
    assert np.all(np.abs(blobs[:, 5] - 57) < 4)      # mean hue of the painted green (OpenCV units)
    assert not len(mk.detect_blobs(cv2.cvtColor(img, cv2.COLOR_BGR2HSV), mk.COLOURS['pink']['ranges']))


def test_markers_become_primary_and_match_painted_geometry(clean_run):
    gt, res, off, _ = clean_run
    m = res['markers']
    assert m['used_as_primary'] and m['reason'] is None and m['colour'] == 'green'
    assert m['found'] == ['hip', 'knee', 'ankle']
    assert all(m['coverage'][lm] >= 0.95 for lm in ('hip', 'knee', 'ankle'))
    # Positions: sub-pixel against the painted centres
    for lm in ('hip', 'knee', 'ankle'):
        err = np.linalg.norm(_px(res['track'], lm) - gt['markers'][lm], axis=1)
        assert np.nanmedian(err) < 0.6 and np.nanmax(err) < 1.5, (lm, np.nanmedian(err), np.nanmax(err))
    # Per-frame marker knee angle vs the painted geometry
    ka = np.array([np.nan if v is None else v for v in res['track']['angles']['knee']])
    e = np.abs(ka - gt['knee_angle'])
    assert np.nanmedian(e) < 0.5 and np.nanpercentile(e, 95) < 1.0
    # Modelled extremes vs the painted geometry's true extremes
    ext, flex = ms.truth_knee_ext()
    assert abs(res['metrics']['knee_ext'] - ext) < 1.0
    assert abs(res['metrics']['knee_flex'] - flex) < 1.0
    assert res['metric_detail']['knee_ext']['source'] == 'markers' and res['metric_detail']['knee_ext']['ci']
    # Calibration offset = markers - markerless, the markerless value being the stickers-off fit's
    r = m['metrics']['knee_ext']
    assert r['markerless'] == pytest.approx(off['metrics']['knee_ext'], abs=0.06)
    assert r['offset'] == pytest.approx(r['marker'] - r['markerless'], abs=0.11)
    assert abs(off['metrics']['knee_ext'] - ext) > 2.0   # the fake pose model's bias is real...
    assert abs(r['offset']) > 2.0                        # ...and the offset reports it
    assert 'markers' not in off and 'markers' not in off['track']
    # Stroke chart, BDC context and snapshots follow the stickers
    assert res['stroke']['source'] == 'markers' and res['stroke']['markerless_curves']['knee']
    assert max(res['stroke']['curves']['knee']) == pytest.approx(res['metrics']['knee_ext'], abs=0.6)
    assert res['biomech']['knee_at_bdc'] != off['biomech']['knee_at_bdc']
    assert res['snapshots']['bdc']['jpg'] and res['track']['marker_colour'] == '#39ff6a'


def test_marker_result_is_strict_json_and_survives_rescore(clean_run):
    _, res, _, _ = clean_run
    from src.web import app as web
    json.dumps(res['markers'], allow_nan=False)
    json.dumps(res['track']['markers'], allow_nan=False)
    data = json.loads(json.dumps(web._json_safe(_strip(res)), allow_nan=False))
    ke = data['metrics']['knee_ext']
    engine.score_result(data, 'road_race', 'flexible', ['knee_front'], 'hard')
    assert data['metrics']['knee_ext'] == ke and data['markers']['used_as_primary']


def test_pdf_marker_section(clean_run, tmp_path):
    _, res, off, d = clean_run
    paths = engine.save_snapshots(res, str(tmp_path / 'snaps'))
    pdf = report.generate_fit_report(res, paths)
    assert pdf[:4] == b'%PDF' and len(pdf) > 10000
    report.generate_fit_report(off, {})          # no markers block: section skipped
    old = dict(off)
    old.pop('markers', None)
    old['markers'] = {'mode': 'green', 'used_as_primary': False, 'reason': 'No stickers.', 'metrics': {}}
    assert report.generate_fit_report(old, {})[:4] == b'%PDF'


def test_distractor_and_missing_dots_do_not_swap_identity(tmp_path, monkeypatch):
    path = str(tmp_path / 'distractor.avi')
    gt = ms.synth_clip(path, colour='green', distractor=DISTRACTOR, far_dots=True, drop_rate=0.08, seed=5)
    res = _run(path, 'green', monkeypatch)
    m = res['markers']
    # used_as_primary isn't asserted: leg coverage here (~0.84) sits close to the 80% gate by design
    knee = _px(res['track'], 'knee')
    truth = gt['markers']['knee']
    full = np.array([ms.marker_points(ms.body(i)[1])['knee'] for i in range(gt['n'])])  # incl. dropped frames
    err = np.linalg.norm(knee - full, axis=1)
    on_distractor = np.linalg.norm(knee - np.array(DISTRACTOR), axis=1) < 2.0
    away = np.linalg.norm(full - np.array(DISTRACTOR), axis=1) > 8.0
    assert not np.any(on_distractor & away)             # never locked onto the distractor
    painted = np.all(np.isfinite(truth), axis=1) & np.isfinite(err)
    assert np.mean(err[painted] < 1.0) > 0.88           # merged-with-distractor frames are the rest
    assert np.max(err[painted]) < 8.0
    assert m['coverage']['knee'] < 0.9 and m['rejected_blobs'] > 0  # the drops and the distractor were seen
    ext, _ = ms.truth_knee_ext()
    assert abs(m['metrics']['knee_ext']['marker'] - ext) < 1.0


def test_no_stickers_falls_back_to_markerless(tmp_path, monkeypatch):
    path = str(tmp_path / 'plain.avi')
    ms.synth_clip(path, colour=None)
    res = _run(path, 'green', monkeypatch)
    off = _run(path, 'off', monkeypatch)
    m = res['markers']
    assert not m['used_as_primary'] and not m['available']
    assert 'No fluorescent green stickers' in m['reason']
    assert res['metrics'] == off['metrics']
    assert any(w.startswith('Sticker mode:') for w in res['warnings'])
    assert 'markers' not in res['track']
    json.dumps(m, allow_nan=False)


def test_low_coverage_falls_back_with_reason(tmp_path, monkeypatch):
    path = str(tmp_path / 'sparse.avi')
    ms.synth_clip(path, colour='green', drop_rate=0.45, seed=9)
    res = _run(path, 'green', monkeypatch)
    m = res['markers']
    assert m['available'] and not m['used_as_primary']
    assert m['leg_coverage'] < mk.MIN_COVERAGE and 'knee sticker' in m['reason']
    assert res['metric_detail']['knee_ext'].get('source') != 'markers'
    assert m['metrics']['knee_ext']['offset'] is not None     # still reported, just not used


def test_sticker_sized_dots_are_tracked(tmp_path, monkeypatch):
    # A 15-25 mm sticker is only a few pixels across: 5 px here (thigh 105 px). Coverage and assignment
    # must hold; the 1-degree bound is for the default dots.
    path = str(tmp_path / 'small.avi')
    ms.synth_clip(path, colour='green', dot_r=2.5)
    m = _run(path, 'green', monkeypatch)['markers']
    assert m['used_as_primary'], m['reason']
    assert m['leg_coverage'] > 0.95 and m['dot_px'] < 7
    ext, _ = ms.truth_knee_ext()
    assert abs(m['metrics']['knee_ext']['marker'] - ext) < 2.0


def test_compare_warns_when_only_one_fit_used_stickers():
    from src import asymmetry
    from test_deeper_fit import _video_res
    a, b = _video_res(side='left', sid='a'), _video_res(side='right', sid='b')
    assert not any('stickers' in w for w in asymmetry.compare(a, b)['warnings'])
    b['markers'] = {'used_as_primary': True}
    assert any('Only the right fit' in w and 'stickers' in w for w in asymmetry.compare(a, b)['warnings'])
    a['markers'] = {'used_as_primary': True}
    assert not any('stickers' in w for w in asymmetry.compare(a, b)['warnings'])


def test_auto_picks_the_sticker_colour(tmp_path, monkeypatch):
    path = str(tmp_path / 'pink.avi')
    ms.synth_clip(path, colour='pink', landmarks=('hip', 'knee', 'ankle', 'foot'))
    res = _run(path, 'auto', monkeypatch)
    m = res['markers']
    assert m['colour'] == 'pink' and m['used_as_primary']
    assert 'foot' in m['found'] and 'ankle_range' in m['metrics']
    assert m['metrics']['ankle_range']['comparable'] is False


def test_web_validates_marker_mode(monkeypatch):
    pytest.importorskip('httpx')
    from fastapi.testclient import TestClient
    from src.web import app as web
    monkeypatch.setattr(web, 'ACCESS_TOKEN', None)
    monkeypatch.setattr(web, 'ALLOWED_HOSTS', ['localhost', '127.0.0.1'])
    assert web._check_markers(None) == 'off' and web._check_markers('PINK') == 'pink'
    with TestClient(web.app, base_url='http://localhost:8501') as c:
        r = c.post('/api/jobs', data={'sample_id': 'videos/testvideo1.mp4', 'markers': 'purple'})
        assert r.status_code == 400 and 'sticker colour' in r.json()['detail']
        cfg = c.get('/api/config').json()
        assert set(cfg['marker_colours']) == {'green', 'orange', 'pink'}


@pytest.mark.skipif(not os.environ.get('OPENVELO_SLOW_TESTS'), reason='real-clip MediaPipe run (set OPENVELO_SLOW_TESTS=1)')
def test_real_clip_painted_end_to_end(tmp_path):
    src = os.path.join(os.path.dirname(__file__), '..', 'assets', 'examples', 'videos', 'testvideo1.mp4')
    base = engine.analyze_video(src, backend='mediapipe', max_seconds=6)
    assert 'markers' not in base
    out = str(tmp_path / 'painted.mp4')
    painted = ms.paint_clip(src, out, base['track'], colour='green', radius=3.0, max_seconds=6)  # ~6 px: sticker-sized
    res = engine.analyze_video(out, backend='mediapipe', markers='green', max_seconds=6)
    m = res['markers']
    assert m['used_as_primary'], m['reason']
    from src import kinematics as kin
    theta = np.array([np.nan if v is None else v for v in res['track']['theta']])
    n = len(theta)
    pk = kin.angle3(painted['hip'][:n], painted['knee'][:n], painted['ankle'][:n])
    f = kin.harmonic_fit(theta, pk)
    assert abs(kin.curve_stats(f['coef'])['max'] - res['metrics']['knee_ext']) < 1.0
    assert not math.isnan(m['metrics']['knee_ext']['offset'])
