"""Effort-aware knee targets, precision vs accuracy, KOPS as reference only, and left/right comparison."""
import copy
import json
import os
import sys

import pytest

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src import asymmetry, coach, engine, report  # noqa: E402
from src import fit_profiles as fp  # noqa: E402

DEMO_JSON = os.path.join(os.path.dirname(__file__), '..', 'assets', 'demo', 'result.json')


def _demo():
    with open(DEMO_JSON, encoding='utf-8') as f:
        return json.load(f)


def _video_res(knee_ext=152.0, side='left', sid='fit-a', ci=0.5, **bio):
    m = {'knee_ext': knee_ext, 'knee_flex': 70.0, 'hip_closed': 48.0, 'torso': 30.0, 'shoulder': 88.0, 'elbow': 100.0}
    return {
        'id': sid, 'mode': 'video', 'backend': 'mediapipe', 'backend_name': 'MediaPipe', 'metrics': m,
        'metric_detail': {k: {'value': v, 'ci': [v - ci, v + ci]} for k, v in m.items()},
        'biomech': dict({'ankle_range': 25.0, 'knee_at_bdc': knee_ext - 3, 'kops_mm': 10.0}, **bio),
        'extra': {'side': side}, 'rider': {'crank_mm': 172.5},
    }


# --------------------------------------------------------------------------- #
# 1. Effort-aware knee targets
# --------------------------------------------------------------------------- #
def test_effort_ranges():
    base, _ = fp.personalize('road_endurance')
    for eff in ('easy', 'steady'):
        r, notes = fp.personalize('road_endurance', effort=eff)
        assert r == base and r['knee_ext'] == (140, 150) and not notes
    hard, notes = fp.personalize('road_endurance', effort='hard')
    assert hard['knee_ext'] == (143, 153)
    assert {k: v for k, v in hard.items() if k != 'knee_ext'} == {k: v for k, v in base.items() if k != 'knee_ext'}
    assert any('Derived' in n and 'Swart & Holliday' in n and 'Millour' in n for n in notes)
    # Composes with the discipline and pain shifts
    assert fp.personalize('mtb_gravel', effort='hard')[0]['knee_ext'] == (141, 151)
    assert fp.personalize('road_endurance', pains=['knee_back'], effort='hard')[0]['knee_ext'] == (143, 150)
    # Knee-at-BDC context bands (Swart & Holliday 2019), never graded
    assert fp.effort_targets('steady')['knee_bdc'] == [137, 147]
    assert fp.effort_targets('easy')['knee_bdc'] == [137, 147]
    assert fp.effort_targets('hard')['knee_bdc'] == [140, 150] and fp.effort_targets('hard')['derived']
    assert fp.check_effort(None) == fp.check_effort('') == 'steady' and fp.check_effort(' Hard ') == 'hard'
    assert fp.check_effort('banana') is None


def test_score_result_follows_effort():
    res = _video_res(knee_ext=152.0)
    engine.score_result(res, 'road_endurance')
    assert res['rider']['effort'] == 'steady' and res['statuses']['knee_ext'] == 'watch'
    assert any(r['title'].startswith('Lower your saddle') for r in res['recommendations'])
    steady_score = res['score']
    engine.score_result(res, 'road_endurance', effort='hard')
    assert res['rider']['effort'] == 'hard' and res['ranges']['knee_ext'] == [143, 153]
    assert res['statuses']['knee_ext'] == 'ok' and res['score'] > steady_score
    assert not any(r['metric'] == 'knee_ext' for r in res['recommendations'])
    assert res['effort_targets']['knee_bdc'] == [140, 150]
    # effort=None keeps the stored value (e.g. changing the riding style)
    engine.score_result(res, 'road_race')
    assert res['rider']['effort'] == 'hard' and res['ranges']['knee_ext'] == [143, 153]
    # Saddle advice follows the shifted target: 141 deg is fine at steady but low for a hard effort
    low = _video_res(knee_ext=141.0)
    engine.score_result(low, 'road_endurance', effort='steady')
    assert not any(r['metric'] == 'knee_ext' for r in low['recommendations'])
    engine.score_result(low, 'road_endurance', effort='hard')
    assert low['recommendations'][0]['title'].startswith('Raise your saddle')


def test_old_result_without_effort_scores_as_steady():
    d = _demo()
    d['rider'].pop('effort', None)
    engine.score_result(d, d['profile'], 'average', [])
    assert d['rider']['effort'] == 'steady'


# --------------------------------------------------------------------------- #
# 2. Precision vs accuracy
# --------------------------------------------------------------------------- #
def test_accuracy_note_does_not_change_statuses():
    res = _video_res(knee_ext=151.0)
    engine.score_result(res, 'road_endurance')
    assert res['accuracy_deg'] == list(fp.ACCURACY_DEG) == [3, 5]
    # 151 is 1 deg outside 140-150: borderline, never "ok" because of the ±3-5 deg accuracy note
    assert res['statuses']['knee_ext'] == 'watch'
    assert '±3–5°' in fp.accuracy_note() and 'Fonda 2014' in fp.accuracy_note()
    pdf = report.generate_fit_report(res | {'profile': 'road_endurance'}, {}, coach_text='x')
    assert pdf[:4] == b'%PDF'


# --------------------------------------------------------------------------- #
# 3. KOPS is reference only
# --------------------------------------------------------------------------- #
def test_kops_is_never_graded():
    outs = []
    for kops in (-120.0, 0.0, 150.0, None):
        res = _video_res(knee_ext=147.0, kops_mm=kops)
        engine.score_result(res, 'road_endurance')
        outs.append((res['statuses'], res['score'], res['recommendations'], res['posture_check'],
                     coach.coach_notes(res['recommendations'], res['profile_name'])))
    assert all(o == outs[0] for o in outs)
    assert 'kops' not in fp.METRICS and 'kops' not in json.dumps(outs[0]).lower()


# --------------------------------------------------------------------------- #
# 4. Left / right
# --------------------------------------------------------------------------- #
def test_asymmetry_flagging():
    left = _video_res(knee_ext=150.0, side='left', sid='l')
    right = _video_res(knee_ext=145.0, side='right', sid='r')
    out = asymmetry.compare(right, left)  # order doesn't matter: left is always the left leg
    assert out['applicable'] and out['left_id'] == 'l' and out['right_id'] == 'r'
    rows = {r['key']: r for r in out['rows']}
    assert rows['knee_ext']['delta'] == 5.0 and rows['knee_ext']['different']
    assert rows['knee_ext']['threshold'] == 3.0           # CIs ±0.5 each: the 3 deg floor wins
    assert not rows['knee_flex']['different']             # identical
    assert rows['knee_at_bdc']['different'] and 'ankle_range' in rows
    assert any('Bini & Hume 2015' in n for n in out['notes'])
    assert any('fitter' in n and 'half' in n for n in out['notes'])
    # Wide CIs raise the threshold: ±3 deg each -> 6 deg, so a 5 deg difference is not flagged
    wl = _video_res(knee_ext=150.0, side='left', sid='l', ci=3.0)
    wr = _video_res(knee_ext=145.0, side='right', sid='r', ci=3.0)
    rows = {r['key']: r for r in asymmetry.compare(wl, wr)['rows']}
    assert rows['knee_ext']['threshold'] == 6.0 and not rows['knee_ext']['different']
    # Exactly at the threshold is not "different"
    assert asymmetry.flag(148.0, 145.0) == (3.0, 3.0, False)


def test_asymmetry_not_applicable_and_tolerant():
    a = _video_res(side='left', sid='a')
    assert not asymmetry.compare(a, _video_res(side='left', sid='b'))['applicable']
    front = {'id': 'f', 'mode': 'front', 'extra': {'side': 'right'}}
    assert not asymmetry.compare(a, front)['applicable']
    photo = _video_res(side='right', sid='p')
    photo['mode'] = 'image'
    assert not asymmetry.compare(a, photo)['applicable']
    demo = _video_res(side='right', sid='demo')
    assert not asymmetry.compare(a, demo)['applicable']
    # Old fits: no extended block, no metric_detail, a missing biomech value -> rows skipped, no CI
    old = _video_res(side='right', sid='old')
    old.pop('metric_detail')
    old['biomech'].pop('knee_at_bdc')
    a['extended'] = {'ankle': {'ankle_bdc': {'value': 100.0, 'ci': [99.0, 101.0]}}}
    out = asymmetry.compare(a, old)
    keys = [r['key'] for r in out['rows']]
    assert out['applicable'] and 'knee_at_bdc' not in keys and 'ankle_bdc' not in keys
    assert all(r['right_ci'] is None for r in out['rows'])
    json.dumps(out, allow_nan=False)


# --------------------------------------------------------------------------- #
# Web: effort validation, rescore, /api/compare, old-session backfill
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


def _write(tmp_path, sid, data):
    data = dict(data, id=sid)
    os.makedirs(tmp_path / sid, exist_ok=True)
    with open(tmp_path / sid / 'result.json', 'w', encoding='utf-8') as f:
        json.dump(data, f)


def test_web_job_validates_effort(monkeypatch):
    c = _client(monkeypatch)
    for bad in ('banana', 'very hard'):
        r = c.post('/api/jobs', data={'sample_id': 'videos/testvideo1.mp4', 'effort': bad})
        assert r.status_code == 400 and 'effort' in r.json()['detail'].lower()
        assert c.post('/api/analyze', data={'sample_id': 'images/1.jpg', 'effort': bad}).status_code == 400
    cfg = c.get('/api/config').json()
    assert set(cfg['efforts']) == {'easy', 'steady', 'hard'} and cfg['default_effort'] == 'steady'
    assert cfg['accuracy_deg'] == [3, 5]


def test_web_rescore_effort_and_old_session(monkeypatch, tmp_path):
    c = _client(monkeypatch, tmp_path)
    d = _demo()
    for k in ('accuracy_deg', 'effort_targets'):
        d.pop(k, None)
    d['rider'].pop('effort', None)
    _write(tmp_path, 'old-fit', d)
    old = c.get('/api/sessions/old-fit').json()
    assert old['accuracy_deg'] == [3, 5] and old['effort_targets']['effort'] == 'steady'
    r = c.post('/api/sessions/old-fit/rescore', json={'profile': 'tri_tt', 'effort': 'hard'})
    assert r.status_code == 200
    data = r.json()
    assert data['rider']['effort'] == 'hard' and data['ranges']['knee_ext'] == [143, 153]
    # Leaving effort out keeps it (riding-style dropdown, bike measurements)
    kept = c.post('/api/sessions/old-fit/rescore', json={'profile': 'road_race', 'inseam_cm': 84}).json()
    assert kept['rider']['effort'] == 'hard' and kept['ranges']['knee_ext'] == [143, 153]
    assert c.post('/api/sessions/old-fit/rescore', json={'profile': 'tri_tt', 'effort': 'nope'}).status_code == 400
    back = c.post('/api/sessions/old-fit/rescore', json={'profile': 'tri_tt', 'effort': 'steady'}).json()
    assert back['ranges']['knee_ext'] == [140, 150]
    assert c.get('/api/sessions/old-fit/report.pdf').status_code == 200


def test_web_compare_left_right(monkeypatch, tmp_path):
    c = _client(monkeypatch, tmp_path)
    left = _demo()
    right = copy.deepcopy(left)
    right['extra']['side'] = 'right'
    right['metrics']['knee_ext'] -= 6
    _write(tmp_path, 'fit-left', left)
    _write(tmp_path, 'fit-right', right)
    out = c.get('/api/compare', params={'a': 'fit-right', 'b': 'fit-left'}).json()
    assert out['applicable'] and out['left_id'] == 'fit-left'
    ke = next(r for r in out['rows'] if r['key'] == 'knee_ext')
    assert ke['delta'] == pytest.approx(6.0, abs=0.11) and ke['different']
    assert not c.get('/api/compare', params={'a': 'fit-left', 'b': 'demo'}).json()['applicable']
    assert c.get('/api/compare', params={'a': 'fit-left', 'b': 'missing'}).status_code == 404
