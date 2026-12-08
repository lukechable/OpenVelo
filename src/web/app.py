"""
OpenVelo Studio: web application backend (FastAPI).

Analysis runs as a background job so the UI can show real progress. Every
finished analysis is saved as a *session* under output/sessions/<id>/ so riders
can reopen past fits and compare them.
"""
import hmac
import json
import math
import os
import shutil
import sys
import tempfile
import threading
import time
import uuid
from datetime import datetime, timezone
from typing import List, Optional
from urllib.parse import urlsplit

import cv2
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from src import asymmetry, bike_fit, coach, engine, fit_profiles as fp, frontal, pose_backends as pb, report  # noqa: E402
from src import markers as mk  # noqa: E402
from src import video_export  # noqa: E402
from src import flexibility as flextest  # noqa: E402

VERSION = "3.0.0"
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
STATIC_DIR = os.path.join(os.path.dirname(__file__), 'static')
SAMPLES_DIR = os.path.join(ROOT, 'assets', 'examples')
DEMO_DIR = os.path.join(ROOT, 'assets', 'demo')
SESSIONS_DIR = os.path.join(ROOT, 'output', 'sessions')
DEMO_ID = 'demo'

VIDEO_EXT = ('.mp4', '.mov', '.m4v', '.webm', '.avi', '.mkv')
IMAGE_EXT = ('.jpg', '.jpeg', '.png', '.webp')
MEDIA_TYPES = {'.mp4': 'video/mp4', '.m4v': 'video/mp4', '.mov': 'video/quicktime', '.webm': 'video/webm',
               '.avi': 'video/x-msvideo', '.mkv': 'video/x-matroska', '.jpg': 'image/jpeg',
               '.jpeg': 'image/jpeg', '.png': 'image/png', '.webp': 'image/webp'}

# Uploads larger than this are rejected (override with OPENVELO_MAX_UPLOAD_MB).
MAX_UPLOAD_BYTES = int(float(os.environ.get('OPENVELO_MAX_UPLOAD_MB', '2048')) * 1024 * 1024)
JOB_TTL_S = 3600  # finished jobs are forgotten after an hour


def _csv_env(name, default=''):
    return [v.strip().lower() for v in os.environ.get(name, default).split(',') if v.strip()]


# Access control (see README "Running on a network"):
# - OPENVELO_ALLOWED_HOSTS: Host names the studio answers to. Defaults to loopback only, which
#   blocks DNS-rebinding attacks; '*' disables the check (app.py does this when it generates a token).
# - OPENVELO_TOKEN: when set, every API request needs it (cookie set by opening /?token=..., or an
#   'Authorization: Bearer ...' header). app.py generates one when binding to a non-loopback host.
# - OPENVELO_ALLOWED_ORIGINS: extra browser origins allowed to POST/DELETE (e.g. behind a reverse proxy).
ALLOWED_HOSTS = _csv_env('OPENVELO_ALLOWED_HOSTS', 'localhost,127.0.0.1,::1')
ACCESS_TOKEN = os.environ.get('OPENVELO_TOKEN') or None
ALLOWED_ORIGINS = [o.rstrip('/') for o in _csv_env('OPENVELO_ALLOWED_ORIGINS')]
TOKEN_COOKIE = 'openvelo_token'

app = FastAPI(title="OpenVelo Studio", version=VERSION)
os.makedirs(SESSIONS_DIR, exist_ok=True)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def _hostname(host):
    host = (host or '').strip().lower()
    if host.startswith('['):  # [::1]:8501
        return host[1:host.find(']')] if ']' in host else host
    return host.rsplit(':', 1)[0] if host.count(':') == 1 else host


def _token_ok(given):
    return bool(given) and hmac.compare_digest(given.encode(), ACCESS_TOKEN.encode())


def _has_token(request):
    if ACCESS_TOKEN is None:
        return True
    auth = request.headers.get('authorization', '')
    given = auth[7:] if auth.lower().startswith('bearer ') else request.cookies.get(TOKEN_COOKIE, '')
    return _token_ok(given)


_LOCKED_PAGE = ("<!doctype html><meta charset=utf-8><title>OpenVelo</title><body style='font:16px system-ui;"
                "margin:3rem auto;max-width:34rem;padding:0 1rem'><h1>OpenVelo is locked</h1><p>This studio "
                "needs an access link. Open the link printed in the terminal where OpenVelo is running "
                "(it ends in <code>?token=…</code>).</p>")


# Starlette runs the last-registered middleware first: check_host -> cross-origin/size -> access_control.
@app.middleware("http")
async def access_control(request: Request, call_next):
    """Optional access token for network use."""
    if ACCESS_TOKEN is not None:
        given = request.query_params.get('token')
        if given is not None and request.method == 'GET':
            if not _token_ok(given):
                return HTMLResponse(_LOCKED_PAGE, status_code=401)
            resp = RedirectResponse('/' + request.url.path.lstrip('/'), status_code=303)
            resp.set_cookie(TOKEN_COOKIE, ACCESS_TOKEN, httponly=True, samesite='strict',
                            secure=request.url.scheme == 'https', max_age=30 * 24 * 3600)
            return resp
        if not request.url.path.startswith('/static/') and not _has_token(request):
            if request.url.path.startswith(('/api/', '/models/')):
                return JSONResponse({'detail': 'Access token required.'}, status_code=401)
            return HTMLResponse(_LOCKED_PAGE, status_code=401)
    return await call_next(request)


@app.middleware("http")
async def reject_cross_origin_writes(request: Request, call_next):
    """Block other websites from driving the local studio (CSRF).

    Multipart form POSTs need no CORS preflight, so without this any page the
    rider visits could start jobs or rescore fits on 127.0.0.1. Browsers always
    send Origin on cross-origin POST/DELETE; scripts and curl usually don't.
    """
    if request.method not in ('GET', 'HEAD', 'OPTIONS'):
        try:
            too_big = int(request.headers.get('content-length') or 0) > MAX_UPLOAD_BYTES + 1024 * 1024
        except ValueError:
            too_big = False
        if too_big:  # reject before Starlette spools the body to disk
            return JSONResponse({'detail': f"File too large (limit {MAX_UPLOAD_BYTES // (1024 * 1024)} MB)."},
                                status_code=413)
        origin = request.headers.get('origin')
        # Browsers can't add X-Forwarded-Host to a cross-site form post, so accepting it here is safe
        same = {request.headers.get('host', '').lower(), request.headers.get('x-forwarded-host', '').lower()} - {''}
        if (origin is not None and urlsplit(origin).netloc.lower() not in same
                and origin.rstrip('/').lower() not in ALLOWED_ORIGINS):
            return JSONResponse({'detail': 'Cross-origin request blocked.'}, status_code=403)
    return await call_next(request)


@app.middleware("http")
async def check_host(request: Request, call_next):
    """Answer only to allowed Host names: stops DNS-rebinding pages from reading local fits."""
    if '*' not in ALLOWED_HOSTS and _hostname(request.headers.get('host')) not in ALLOWED_HOSTS:
        return JSONResponse({'detail': 'Host not allowed. Set OPENVELO_ALLOWED_HOSTS to serve this name.'},
                            status_code=400)
    return await call_next(request)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def _session_dir(sid):
    if sid == DEMO_ID:
        return DEMO_DIR
    if not sid or not all(c.isalnum() or c in '-_' for c in sid):
        raise HTTPException(404, "Fit not found")
    return os.path.join(SESSIONS_DIR, sid)


def _load(sid):
    path = os.path.join(_session_dir(sid), 'result.json')
    if not os.path.exists(path):
        raise HTTPException(404, "Fit not found")
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    if isinstance(data, dict) and 'bike_fit' not in data and data.get('metrics') and data.get('ranges'):
        # Fits saved before rider/bike measurements existed: add the (input-free) check on the fly
        try:
            bike_fit.assess(data)
        except Exception:  # pragma: no cover - an old fit should still open
            pass
    if isinstance(data, dict) and data.get('mode') in ('video', 'image') and data.get('metrics'):
        # Fits saved before effort targets and the accuracy note: steady effort, same constants
        data.setdefault('accuracy_deg', list(fp.ACCURACY_DEG))
        if 'effort_targets' not in data:
            data['effort_targets'] = fp.effort_targets((data.get('rider') or {}).get('effort'))
    return data


def _json_safe(obj):
    """Replace NaN/inf with None (and numpy scalars with Python ones) so the result is strict JSON."""
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if hasattr(obj, 'item') and not isinstance(obj, (str, bytes)):  # numpy scalar
        try:
            obj = obj.item()
        except (TypeError, ValueError):
            return obj
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def _save(sid, data):
    if sid == DEMO_ID:
        return
    path = os.path.join(_session_dir(sid), 'result.json')
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(_json_safe(data), f, separators=(',', ':'), allow_nan=False)
    os.replace(tmp, path)


def _media_path(sid, data):
    src = data.get('source') or {}
    if src.get('sample'):
        return os.path.join(SAMPLES_DIR, src['sample'])
    if src.get('file'):
        return os.path.join(_session_dir(sid), src['file'])
    return None


def _summary(data):
    if not isinstance(data, dict) or 'id' not in data:
        raise ValueError("not a session")
    return {
        'id': data['id'], 'created': data.get('created'), 'title': data.get('title'),
        'mode': data.get('mode'), 'profile': data.get('profile'), 'profile_name': data.get('profile_name'),
        'score': data.get('score'), 'rider_name': (data.get('rider') or {}).get('name'),
        'quality': (data.get('quality') or {}).get('grade'),
        'thumb': f"/api/sessions/{data['id']}/snapshots/{next(iter(data.get('snapshots') or {}), 'none')}.jpg",
    }


def _save_upload(upload, dest):
    """Stream an upload to disk, enforcing MAX_UPLOAD_BYTES."""
    written = 0
    with open(dest, 'wb') as out:
        while True:
            chunk = upload.file.read(1024 * 1024)
            if not chunk:
                break
            written += len(chunk)
            if written > MAX_UPLOAD_BYTES:
                raise HTTPException(413, f"File too large (limit {MAX_UPLOAD_BYTES // (1024 * 1024)} MB).")
            out.write(chunk)


VIEWS = ('side', 'front')


def _check_view(view, media_type=None):
    """Camera view for a fit: 'side' (default) or 'front' (front/rear, see src/frontal.py)."""
    view = (view or 'side').strip().lower()
    if view not in VIEWS:
        raise HTTPException(400, f"Unknown camera view '{view[:20]}'. Choose 'side' or 'front'.")
    if view == 'front' and media_type == 'image':
        raise HTTPException(400, "Front-view analysis needs a video of you pedalling, not a photo.")
    return view


def _check_inputs(profile, backend, crank_mm, rider_height):
    if profile not in fp.PROFILES:
        raise HTTPException(400, f"Unknown riding style '{profile}'")
    if backend != 'auto' and backend not in pb.BACKENDS:
        raise HTTPException(400, f"Unknown pose engine '{backend}'")
    if rider_height is not None and not (100 <= rider_height <= 230):
        raise HTTPException(400, "Enter a height between 100 and 230 cm.")
    if not (150 <= crank_mm <= 185):
        raise HTTPException(400, "Enter a crank length between 150 and 185 mm.")


def _check_effort(effort):
    """Effort while filming ('easy' | 'steady' | 'hard'); empty means steady, anything else is a 400."""
    key = fp.check_effort(effort)
    if key is None:
        raise HTTPException(400, f"Unknown effort '{str(effort)[:20]}'. Choose easy, steady or hard.")
    return key


def _check_markers(markers):
    """Sticker calibration mode ('off' | 'green' | 'orange' | 'pink' | 'auto'); empty means off, else a 400."""
    key = mk.check_mode(markers)
    if key is None:
        raise HTTPException(400, f"Unknown sticker colour '{str(markers)[:20]}'. Choose off, green, orange, pink "
                                 "or auto.")
    return key


def _check_measurements(**vals):
    """Validate optional rider/bike measurements (inseam, saddle height, ...); 400 on a bad value."""
    err = bike_fit.validate(**vals)
    if err:
        raise HTTPException(400, err)


def _check_flex_test(payload):
    """Validate a measured-flexibility payload (dict, or a JSON string from a form). 400 on a bad value."""
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except ValueError:
            raise HTTPException(400, "Flexibility test isn't valid JSON.")
    try:
        return flextest.validate(payload)
    except ValueError as e:
        raise HTTPException(400, str(e))


def _sample_path(sample_id):
    path = os.path.realpath(os.path.join(SAMPLES_DIR, sample_id))
    if (not path.startswith(os.path.realpath(SAMPLES_DIR) + os.sep) or not os.path.isfile(path)
            or not path.lower().endswith(VIDEO_EXT + IMAGE_EXT)):
        raise HTTPException(404, "Sample not found")
    return path


def _finalize(sid, res, source, title, rider):
    """Write snapshots to disk and turn the engine result into the stored session JSON."""
    sdir = _session_dir(sid)
    os.makedirs(os.path.join(sdir, 'snapshots'), exist_ok=True)
    snaps = {}
    for k, s in (res.get('snapshots') or {}).items():
        if s.get('jpg'):
            with open(os.path.join(sdir, 'snapshots', f'{k}.jpg'), 'wb') as f:
                f.write(s['jpg'])
            snaps[k] = {'title': s['title'], 'url': f'/api/sessions/{sid}/snapshots/{k}.jpg'}
    res['snapshots'] = snaps
    res['rider'] = dict(res.get('rider') or {}, **rider)
    res.update({'id': sid, 'created': _now(), 'title': title, 'source': source, 'version': VERSION,
                'media_url': f'/api/sessions/{sid}/media'})
    res['coach'] = {'text': frontal.coach_notes(res) if res.get('mode') == 'front'
                    else coach.coach_notes(res['recommendations'], res['profile_name'])}
    return res


# --------------------------------------------------------------------------- #
# Background jobs
# --------------------------------------------------------------------------- #
JOBS = {}
JOBS_LOCK = threading.Lock()
WORKER = threading.Semaphore(1)  # one analysis at a time keeps the machine responsive


def _set_job(jid, **kw):
    with JOBS_LOCK:
        JOBS[jid].update(kw, updated=time.time())


def _prune_jobs():
    """Drop finished jobs nobody has polled for a while (call with JOBS_LOCK held)."""
    cutoff = time.time() - JOB_TTL_S
    for jid in [j for j, job in JOBS.items()
                if job['status'] in ('done', 'error') and job.get('updated', job['created']) < cutoff]:
        del JOBS[jid]


def _run_job(jid, sid, media_path, media_type, params, source, title, rider):
    with WORKER:
        _set_job(jid, status='running', stage='detect', progress=0.02, message='Starting')
        try:
            def cb(frac, msg, stage='track'):
                frac = float(frac)
                frac = min(1.0, max(0.0, frac)) if math.isfinite(frac) else 0.0
                _set_job(jid, progress=round(frac, 3), message=msg, stage=stage)

            if media_type == 'video' and params.pop('view', 'side') == 'front':
                # Bike measurements, effort and stickers only feed the side-view knee/saddle/crank checks
                params = {k: v for k, v in params.items() if k not in ('inseam_cm', 'bike', 'effort', 'markers')}
                res = frontal.analyze_front_video(media_path, progress_cb=cb, **params)
            elif media_type == 'video':
                res = engine.analyze_video(media_path, progress_cb=cb, **params)
            else:
                params = {k: v for k, v in params.items()
                          if k in ('profile_key', 'backend', 'flexibility', 'pains', 'inseam_cm', 'bike', 'crank_mm',
                                   'effort')}
                res = engine.analyze_image(media_path, **params)
            res = _finalize(sid, res, source, title, rider)
            _save(sid, res)
            _set_job(jid, status='done', progress=1.0, stage='done', message='Done', session_id=sid)
        except engine.AnalysisError as e:
            _set_job(jid, status='error', error=str(e))
            shutil.rmtree(_session_dir(sid), ignore_errors=True)
        except Exception as e:  # pragma: no cover - surfaced to the UI
            import traceback
            traceback.print_exc()
            _set_job(jid, status='error', error=f"Analysis stopped unexpectedly ({e}). Try another clip, "
                                                 "or export it as MP4 (H.264).")
            shutil.rmtree(_session_dir(sid), ignore_errors=True)


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #
@app.get("/", response_class=HTMLResponse)
async def serve_index():
    with open(os.path.join(STATIC_DIR, "index.html"), "r", encoding="utf-8") as f:
        return HTMLResponse(f.read(), headers={'Cache-Control': 'no-cache'})


@app.get("/api/config")
def get_config():
    samples = []
    for folder, kind, exts in (('videos', 'video', VIDEO_EXT), ('images', 'image', IMAGE_EXT)):
        d = os.path.join(SAMPLES_DIR, folder)
        if os.path.isdir(d):
            for fname in sorted(os.listdir(d)):
                if fname.lower().endswith(exts):
                    samples.append({'id': f'{folder}/{fname}', 'type': kind, 'name': fname,
                                    'url': f'/api/samples/{folder}/{fname}'})
    return {
        'version': VERSION,
        'profiles': fp.PROFILES,
        'default_profile': fp.DEFAULT_PROFILE,
        'metrics': fp.METRICS,
        'flexibility': fp.FLEXIBILITY,
        'pains': fp.PAINS,
        'efforts': fp.EFFORTS,
        'default_effort': fp.DEFAULT_EFFORT,
        'accuracy_deg': list(fp.ACCURACY_DEG),
        'flex_tests': flextest.config(),
        'marker_colours': {k: {'label': c['label'], 'hex': c['hex']} for k, c in mk.COLOURS.items()},
        'backends': pb.BACKENDS,
        'available_backends': pb.available(),
        'samples': samples,
        'demo_available': os.path.exists(os.path.join(DEMO_DIR, 'result.json')),
    }


@app.get("/api/samples/{folder}/{filename}")
def get_sample_media(folder: str, filename: str):
    path = _sample_path(os.path.join(folder, filename))
    ext = os.path.splitext(filename)[1].lower()
    return FileResponse(path, media_type=MEDIA_TYPES.get(ext, 'application/octet-stream'))


@app.get("/models/pose_landmarker.task")
def get_pose_model():
    """Bundled MediaPipe model, reused by the in-browser live camera check."""
    if not os.path.exists(pb.MP_MODEL):
        raise HTTPException(404, "Model not bundled")
    return FileResponse(pb.MP_MODEL, media_type='application/octet-stream',
                        headers={'Cache-Control': 'public, max-age=604800'})


@app.post("/api/jobs")
def create_job(
    file: Optional[UploadFile] = File(None),
    sample_id: Optional[str] = Form(None),
    profile: str = Form(fp.DEFAULT_PROFILE),
    backend: str = Form("auto"),
    crank_mm: float = Form(172.5),
    rider_height: Optional[float] = Form(None),
    rider_name: Optional[str] = Form(""),
    flexibility: str = Form("average"),
    pains: Optional[str] = Form(""),
    view: Optional[str] = Form("side"),
    inseam: Optional[float] = Form(None),
    saddle_height_mm: Optional[float] = Form(None),
    saddle_setback_mm: Optional[float] = Form(None),
    bar_drop_mm: Optional[float] = Form(None),
    stem_mm: Optional[float] = Form(None),
    reach_mm: Optional[float] = Form(None),
    effort: Optional[str] = Form(fp.DEFAULT_EFFORT),
    flexibility_test: Optional[str] = Form(None),
    markers: Optional[str] = Form(mk.DEFAULT_MODE),
):
    _check_inputs(profile, backend, crank_mm, rider_height)
    view = _check_view(view)
    effort = _check_effort(effort)
    markers = _check_markers(markers)
    bike = dict(saddle_height_mm=saddle_height_mm, saddle_setback_mm=saddle_setback_mm, bar_drop_mm=bar_drop_mm,
                stem_mm=stem_mm, reach_mm=reach_mm)
    _check_measurements(inseam_cm=inseam, **bike)
    if flexibility not in fp.FLEXIBILITY:
        flexibility = 'average'
    # Measured flexibility tests (src/flexibility.py) take precedence over the self-report
    flex_record = None
    if flexibility_test:
        self_report, tests = _check_flex_test(flexibility_test)
        flexibility, flex_record = flextest.resolve(self_report or flexibility, tests)
    pain_list = [p for p in (pains or '').split(',') if p in fp.PAINS]

    if view == 'front':
        # Reject a front-view photo before anything is written to disk
        name = (file.filename if file and file.filename else sample_id) or ''
        if name.lower().endswith(IMAGE_EXT):
            _check_view(view, 'image')

    sid = datetime.now().strftime('%Y%m%d-%H%M%S-') + uuid.uuid4().hex[:6]
    sdir = _session_dir(sid)
    os.makedirs(sdir, exist_ok=True)

    if file and file.filename:
        ext = os.path.splitext(file.filename)[1].lower() or '.mp4'
        if ext not in VIDEO_EXT + IMAGE_EXT:
            shutil.rmtree(sdir, ignore_errors=True)
            raise HTTPException(400, "Upload a video (MP4, MOV, WebM) or a photo (JPG, PNG, WebP).")
        media_type = 'image' if ext in IMAGE_EXT else 'video'
        fname = f'source{ext}'
        try:
            _save_upload(file, os.path.join(sdir, fname))
        except BaseException:
            shutil.rmtree(sdir, ignore_errors=True)
            raise
        source = {'file': fname, 'name': file.filename, 'type': media_type}
        media_path = os.path.join(sdir, fname)
        title = os.path.splitext(file.filename)[0][:60]
    elif sample_id:
        try:
            path = _sample_path(sample_id)
        except HTTPException:
            shutil.rmtree(sdir, ignore_errors=True)
            raise
        media_type = 'image' if path.lower().endswith(IMAGE_EXT) else 'video'
        source = {'sample': sample_id, 'name': os.path.basename(path), 'type': media_type}
        media_path = path
        title = f"Sample · {os.path.basename(path)}"
    else:
        shutil.rmtree(sdir, ignore_errors=True)
        raise HTTPException(400, "Choose a video or photo to analyse.")

    params = dict(profile_key=profile, backend=backend, crank_mm=crank_mm, rider_height_cm=rider_height,
                  flexibility=flexibility, pains=pain_list, view=view, inseam_cm=inseam,
                  bike=bike_fit.bike_dict(**bike), effort=effort, markers=markers)
    rider = {'name': (rider_name or '').strip()[:60], 'height_cm': rider_height, 'crank_mm': crank_mm,
             'inseam_cm': inseam}
    if flex_record:
        rider['flexibility_test'] = flex_record
    if view == 'side':
        rider['effort'] = effort  # front-view fits ignore effort
    jid = uuid.uuid4().hex
    with JOBS_LOCK:
        _prune_jobs()
        JOBS[jid] = {'id': jid, 'status': 'queued', 'progress': 0.0, 'stage': 'upload',
                     'message': 'Queued', 'session_id': None, 'error': None, 'created': time.time()}
    threading.Thread(target=_run_job, args=(jid, sid, media_path, media_type, params, source, title, rider),
                     daemon=True).start()
    return {'job_id': jid}


@app.post("/api/flexibility")
def measure_flexibility(
    file: Optional[UploadFile] = File(None),
    test: str = Form(...),
    height_cm: Optional[float] = Form(None),
    backend: str = Form("auto"),
):
    """
    Measure a flexibility test from one side-on photo (src/flexibility.py): 'kea' (active knee
    extension) or 'toe_touch'. Nothing is stored: the browser attaches the values to a fit via
    create_job's flexibility_test field or rescore.
    """
    if test not in flextest.TESTS:
        raise HTTPException(400, f"Unknown flexibility test '{str(test)[:20]}'. Choose 'kea' or 'toe_touch'.")
    if backend != 'auto' and backend not in pb.BACKENDS:
        raise HTTPException(400, f"Unknown pose engine '{backend}'")
    if height_cm is not None and not (100 <= height_cm <= 230):
        raise HTTPException(400, "Enter a height between 100 and 230 cm.")
    if not file or not file.filename:
        raise HTTPException(400, "Choose a photo of the test.")
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in IMAGE_EXT:
        raise HTTPException(400, "Upload a photo (JPG, PNG or WebP) of the test, not a video.")
    fd, tmp = tempfile.mkstemp(suffix=ext)
    os.close(fd)
    try:
        _save_upload(file, tmp)
        with WORKER:
            res = flextest.analyze_photo(tmp, test, height_cm=height_cm, backend=backend)
        return _json_safe(res)
    except engine.AnalysisError as e:
        raise HTTPException(422, str(e))
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


@app.get("/api/jobs/{jid}")
def get_job(jid: str):
    with JOBS_LOCK:
        job = JOBS.get(jid)
        if not job:
            raise HTTPException(404, "Job not found")
        return dict(job)


@app.get("/api/sessions")
def list_sessions():
    out = []
    for sid in sorted(os.listdir(SESSIONS_DIR), reverse=True):
        p = os.path.join(SESSIONS_DIR, sid, 'result.json')
        if os.path.exists(p):
            try:
                with open(p, 'r', encoding='utf-8') as f:
                    out.append(_summary(json.load(f)))
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                continue
    return {'sessions': out}


@app.get("/api/sessions/{sid}")
def get_session(sid: str):
    return _load(sid)


@app.delete("/api/sessions/{sid}")
def delete_session(sid: str):
    if sid == DEMO_ID:
        raise HTTPException(400, "The sample fit can't be deleted.")
    sdir = _session_dir(sid)
    if not os.path.isdir(sdir):
        raise HTTPException(404, "Fit not found")
    shutil.rmtree(sdir)
    return {'deleted': sid}


@app.get("/api/sessions/{sid}/media")
def get_session_media(sid: str):
    data = _load(sid)
    path = _media_path(sid, data)
    if not path or not os.path.isfile(path):
        raise HTTPException(404, "The original video is no longer available.")
    ext = os.path.splitext(path)[1].lower()
    return FileResponse(path, media_type=MEDIA_TYPES.get(ext, 'application/octet-stream'))


@app.get("/api/sessions/{sid}/frame")
def get_session_frame(sid: str, t: float = 0.0, w: int = 960):
    """Decoded frame at time t, for browsers that can't play the uploaded codec."""
    if not math.isfinite(t):
        raise HTTPException(400, "Invalid time")
    data = _load(sid)
    path = _media_path(sid, data)
    cap = cv2.VideoCapture(path) if path else None
    if cap is None or not cap.isOpened():
        if cap is not None:
            cap.release()
        raise HTTPException(404, "Video unavailable")
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t) * 1000.0)
        ok, img = cap.read()
    finally:
        cap.release()
    if not ok:
        raise HTTPException(404, "Frame unavailable")
    jpg = engine._to_jpeg(img, width=max(320, min(w, 1600)), quality=82)
    return Response(jpg, media_type='image/jpeg', headers={'Cache-Control': 'public, max-age=3600'})


@app.get("/api/sessions/{sid}/snapshots/{name}.jpg")
def get_snapshot(sid: str, name: str):
    if not name.isalnum():
        raise HTTPException(404, "Snapshot not found")
    p = os.path.join(_session_dir(sid), 'snapshots', f'{name}.jpg')
    if not os.path.isfile(p):
        raise HTTPException(404, "Snapshot not found")
    return FileResponse(p, media_type='image/jpeg')


class RescoreRequest(BaseModel):
    profile: str
    flexibility: str = 'average'
    pains: List[str] = []
    # Optional measurements: leave a field out to keep the stored value, send null to clear it.
    inseam_cm: Optional[float] = None
    saddle_height_mm: Optional[float] = None
    saddle_setback_mm: Optional[float] = None
    bar_drop_mm: Optional[float] = None
    stem_mm: Optional[float] = None
    reach_mm: Optional[float] = None
    # Effort while filming (side view only): leave it out to keep the stored value
    effort: Optional[str] = None
    # Measured flexibility tests ({"tests": {...}, "self_report": ...}): leave it out to keep the stored
    # result (then the stored measurement beats `flexibility`), send null to go back to the self-report.
    flexibility_test: Optional[dict] = None


@app.post("/api/sessions/{sid}/rescore")
def rescore(sid: str, req: RescoreRequest):
    if req.profile not in fp.PROFILES:
        raise HTTPException(400, f"Unknown riding style '{req.profile}'")
    effort = _check_effort(req.effort) if req.effort is not None else None
    given = {k: getattr(req, k) for k in ('inseam_cm',) + bike_fit.BIKE_KEYS if k in req.model_fields_set}
    _check_measurements(**given)
    data = _load(sid)
    if 'inseam_cm' in given:
        data['rider'] = dict(data.get('rider') or {}, inseam_cm=given.pop('inseam_cm'))
    if given:
        data['bike'] = dict(bike_fit.bike_dict(**(data.get('bike') or {})), **given)
    flex_in = req.flexibility if req.flexibility in fp.FLEXIBILITY else 'average'
    stored = (data.get('rider') or {}).get('flexibility_test') or None
    if 'flexibility_test' in req.model_fields_set:
        if req.flexibility_test is None:
            # Back to the self-report the rider gave before measuring
            flex, record = (stored or {}).get('self_report') or flex_in, None
        else:
            self_report, tests = _check_flex_test(req.flexibility_test)
            flex, record = flextest.resolve(self_report or (stored or {}).get('self_report') or flex_in, tests)
    elif stored:
        # The page echoes rider.flexibility (the measured category): keep the stored self-report instead
        flex, record = flextest.resolve(stored.get('self_report') or flex_in, stored.get('tests') or {})
    else:
        flex, record = flex_in, None
    rider = dict(data.get('rider') or {})
    rider.pop('flexibility_test', None)
    if record:
        rider['flexibility_test'] = record
    data['rider'] = rider
    pains = [p for p in req.pains if p in fp.PAINS]
    if data.get('mode') == 'front':
        frontal.score_front(data, req.profile, flex, pains)
    else:
        engine.score_result(data, req.profile, flex, pains, effort)
    data['coach'] = {'text': frontal.coach_notes(data) if data.get('mode') == 'front'
                     else coach.coach_notes(data['recommendations'], data['profile_name'])}
    _save(sid, data)
    return data


@app.get("/api/compare")
def compare_sides(a: str, b: str):
    """Left vs right comparison of two side-view video fits (src/asymmetry.py)."""
    return _json_safe(asymmetry.compare(_load(a), _load(b)))


@app.get("/api/sessions/{sid}/report.pdf")
def session_pdf(sid: str):
    data = _load(sid)
    sdir = _session_dir(sid)
    snaps = {k: os.path.join(sdir, 'snapshots', f'{k}.jpg') for k in (data.get('snapshots') or {})}
    snaps = {k: p for k, p in snaps.items() if os.path.isfile(p)}
    make = report.generate_front_report if data.get('mode') == 'front' else report.generate_fit_report
    pdf = make(data, snaps, coach_text=(data.get('coach') or {}).get('text'),
               rider_name=(data.get('rider') or {}).get('name') or '')
    name = f"openvelo-fit-{sid}.pdf"
    return Response(pdf, media_type='application/pdf',
                    headers={'Content-Disposition': f'attachment; filename="{name}"'})


@app.get("/api/sessions/{sid}/analysis.mp4")
def session_video(sid: str):
    """Side-by-side analysis video (ride + live posture panel), rendered once and cached."""
    data = _load(sid)
    if data.get('mode') == 'image' or (data.get('source') or {}).get('type') == 'image':
        raise HTTPException(400, "Analysis videos are only available for video fits.")
    if data.get('mode') == 'front':
        raise HTTPException(400, "Analysis videos are only available for side-view fits. Use the PDF report for "
                                 "a front-view fit.")
    out = os.path.join(_session_dir(sid), 'analysis.mp4')
    if not os.path.isfile(out):
        path = _media_path(sid, data)
        if not path or not os.path.isfile(path):
            raise HTTPException(404, "The original video is no longer available.")
        with WORKER:
            if not os.path.isfile(out):  # another request may have rendered it while we waited
                tmp = out + '.tmp.mp4'
                try:
                    video_export.render_analysis_video(data, path, tmp)
                    os.replace(tmp, out)
                except engine.AnalysisError as e:
                    raise HTTPException(400, str(e))
                finally:
                    if os.path.exists(tmp):
                        os.remove(tmp)
    return FileResponse(out, media_type='video/mp4', filename=f"openvelo-analysis-{sid}.mp4")


# --------------------------------------------------------------------------- #
# Synchronous endpoint kept for scripts and older clients
# --------------------------------------------------------------------------- #
@app.post("/api/analyze")
def analyze_media(
    file: Optional[UploadFile] = File(None),
    sample_id: Optional[str] = Form(None),
    profile: str = Form(fp.DEFAULT_PROFILE),
    backend: str = Form("auto"),
    crank_mm: float = Form(172.5),
    rider_height: Optional[float] = Form(None),
    view: Optional[str] = Form("side"),
    inseam: Optional[float] = Form(None),
    saddle_height_mm: Optional[float] = Form(None),
    saddle_setback_mm: Optional[float] = Form(None),
    bar_drop_mm: Optional[float] = Form(None),
    stem_mm: Optional[float] = Form(None),
    reach_mm: Optional[float] = Form(None),
    effort: Optional[str] = Form(fp.DEFAULT_EFFORT),
    markers: Optional[str] = Form(mk.DEFAULT_MODE),
):
    _check_inputs(profile, backend, crank_mm, rider_height)
    view = _check_view(view)
    effort = _check_effort(effort)
    markers = _check_markers(markers)
    bike = dict(saddle_height_mm=saddle_height_mm, saddle_setback_mm=saddle_setback_mm, bar_drop_mm=bar_drop_mm,
                stem_mm=stem_mm, reach_mm=reach_mm)
    _check_measurements(inseam_cm=inseam, **bike)
    bike = bike_fit.bike_dict(**bike)
    tmp = None
    try:
        if file and file.filename:
            suffix = os.path.splitext(file.filename)[1].lower() or '.mp4'
            if suffix not in VIDEO_EXT + IMAGE_EXT:
                raise HTTPException(400, "Upload a video (MP4, MOV, WebM) or a photo (JPG, PNG, WebP).")
            fd, tmp = tempfile.mkstemp(suffix=suffix)
            os.close(fd)
            _save_upload(file, tmp)
            path = tmp
        elif sample_id:
            path = _sample_path(sample_id)
        else:
            raise HTTPException(400, "Choose a video or photo to analyse.")
        with WORKER:
            if path.lower().endswith(IMAGE_EXT):
                _check_view(view, 'image')
                res = engine.analyze_image(path, profile_key=profile, backend=backend, crank_mm=crank_mm,
                                           inseam_cm=inseam, bike=bike, effort=effort)
            elif view == 'front':
                res = frontal.analyze_front_video(path, profile_key=profile, backend=backend, crank_mm=crank_mm,
                                                  rider_height_cm=rider_height)
            else:
                res = engine.analyze_video(path, profile_key=profile, backend=backend, crank_mm=crank_mm,
                                           rider_height_cm=rider_height, inseam_cm=inseam, bike=bike,
                                           effort=effort, markers=markers)
        res['snapshots'] = {k: {'title': s['title']} for k, s in (res.get('snapshots') or {}).items()}
        return _json_safe(res)
    except engine.AnalysisError as e:
        raise HTTPException(422, str(e))
    finally:
        if tmp and os.path.exists(tmp):
            os.remove(tmp)
