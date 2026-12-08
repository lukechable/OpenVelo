"""
Test assets for sticker calibration mode (src/markers.py), generated on the fly.

synth_clip() renders a small side-view rider pedalling on a trainer, with fluorescent dots painted
at known offsets from the joints, and returns the ground truth. FakeDetector returns the matching
pose for each frame (indexed by call count, so painted frame and pose can't drift apart), with a
systematic markerless bias and keypoint noise, so the whole engine runs without MediaPipe.

paint_clip() paints dots onto a real clip from a previous engine run's track (used for the end-to-end
and browser checks; the output belongs in a scratch directory, never the repo).
"""
import math

import cv2
import numpy as np

W, H = 640, 400
FPS = 30.0
CRANK_C = np.array([330.0, 300.0])
CRANK_R = 40.0
L1 = L2 = 105.0
DOT_R = 5.0
DOT_BGR = {'green': (60, 255, 80), 'pink': (180, 60, 255), 'orange': (20, 140, 255)}
# Sticker offsets from the joint centre in the segment frame (u along a->b, v perpendicular), x thigh
OFFSETS = {'hip': (('hip', 'knee'), (-0.06, 0.08)), 'knee': (('hip', 'knee'), (0.02, 0.05)),
           'ankle': (('knee', 'ankle'), (0.06, -0.04)), 'foot': (('heel', 'toe'), (0.0, 0.05)),
           'shoulder': (('hip', 'shoulder'), (0.03, 0.05))}
# Markerless keypoint bias (px): what a pose model gets wrong on this rider
POSE_BIAS = {'knee': (4.0, -2.0), 'hip': (-3.0, -5.0), 'ankle': (2.0, 3.0)}


def _ik_knee(hip, ankle, fwd=1.0):
    v = ankle - hip
    d = float(np.hypot(*v))
    d = min(max(d, 1e-3), L1 + L2 - 1e-3)
    u = v / d
    a = (L1 ** 2 - L2 ** 2 + d ** 2) / (2 * d)
    h = math.sqrt(max(L1 ** 2 - a ** 2, 0.0))
    m = hip + a * u
    perp = np.array([-u[1], u[0]])
    k1, k2 = m + h * perp, m - h * perp
    return k1 if (k1[0] - k2[0]) * fwd > 0 else k2


def leg(theta_deg, hip_shift=(0.0, 0.0)):
    """Joint positions of one leg for crank angle theta (0 = top, rider facing right)."""
    th = math.radians(theta_deg)
    pedal = CRANK_C + CRANK_R * np.array([math.sin(th), -math.cos(th)])
    f = np.array([60.0, 6.0 + 8.0 * math.sin(th)])  # heel->toe, a little ankling
    heel, toe = pedal - 0.72 * f, pedal + 0.28 * f
    ankle = heel + np.array([14.0, -22.0])
    hip = np.array([250.0, 120.0 + 1.5 * math.sin(2 * th)]) + np.asarray(hip_shift, float)
    knee = _ik_knee(hip, ankle)
    return {'hip': hip, 'knee': knee, 'ankle': ankle, 'heel': heel, 'toe': toe, 'ball': pedal}


def body(i, rpm=90.0):
    """Near (right) and far (left) side joints for frame i."""
    theta = (360.0 * rpm / 60.0 * i / FPS) % 360.0
    near = leg(theta)
    far = leg(theta + 180.0, hip_shift=(-3.0, -2.0))
    sh = near['hip'] + np.array([110.0, -60.0])
    upper = {'shoulder': sh, 'elbow': sh + np.array([30.0, 45.0]), 'wrist': sh + np.array([70.0, 55.0]),
             'ear': sh + np.array([25.0, -35.0])}
    near.update(upper)
    far.update({k: v + np.array([-4.0, -2.0]) for k, v in upper.items()})
    return theta, near, far


def marker_points(near, landmarks=('hip', 'knee', 'ankle')):
    out = {}
    for lm in landmarks:
        (a, b), (du, dv) = OFFSETS[lm]
        anchor = near['ball'] if lm == 'foot' else near[lm]
        d = near[b] - near[a]
        u = d / np.linalg.norm(d)
        v = np.array([-u[1], u[0]])
        out[lm] = anchor + L1 * (du * u + dv * v)
    return out


def angle(a, b, c):
    v1, v2 = np.asarray(a) - b, np.asarray(c) - b
    return math.degrees(math.acos(np.clip(v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2)), -1, 1)))


def _dot(img, p, bgr, r=DOT_R):
    s = 16  # 4-bit sub-pixel shift: anti-aliased dot centred at a fractional position
    cv2.circle(img, (int(round(p[0] * s)), int(round(p[1] * s))), int(r * s), bgr, -1, cv2.LINE_AA, shift=4)


def _limb(img, a, b, bgr, w):
    cv2.line(img, tuple(int(round(v)) for v in a), tuple(int(round(v)) for v in b), bgr, w, cv2.LINE_AA)


def render(i, colour='green', landmarks=('hip', 'knee', 'ankle'), distractor=None, far_dots=False,
           drop=(), rng=None, dot_r=DOT_R):
    """One BGR frame and the painted marker positions."""
    theta, near, far = body(i)
    yy, xx = np.mgrid[0:H, 0:W]
    img = np.empty((H, W, 3), np.uint8)
    img[...] = (105 + 30 * yy / H)[..., None].astype(np.uint8)
    if rng is not None:
        img = np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
    for cx in (180, 480):  # trainer bike
        cv2.circle(img, (cx, 330), 70, (35, 35, 35), 4, cv2.LINE_AA)
    _limb(img, (180, 330), (330, 300), (50, 50, 60), 5)
    _limb(img, (330, 300), (255, 140), (50, 50, 60), 5)
    _limb(img, (255, 140), (440, 130), (50, 50, 60), 5)
    _limb(img, (440, 130), (480, 330), (50, 50, 60), 5)
    # far leg, behind
    _limb(img, far['hip'], far['knee'], (55, 55, 55), 18)
    _limb(img, far['knee'], far['ankle'], (75, 85, 100), 14)
    _limb(img, far['heel'], far['toe'], (25, 25, 25), 9)
    painted = {}
    bgr = DOT_BGR.get(colour)
    if far_dots and bgr:
        for lm, p in marker_points(far, ('knee',)).items():
            _dot(img, p, bgr, dot_r)
    # torso, arm, head
    _limb(img, near['hip'], near['shoulder'], (60, 40, 150), 30)
    _limb(img, near['shoulder'], near['elbow'], (110, 140, 190), 11)
    _limb(img, near['elbow'], near['wrist'], (110, 140, 190), 10)
    cv2.circle(img, tuple(int(v) for v in near['ear'] + np.array([6, 2])), 17, (90, 120, 170), -1, cv2.LINE_AA)
    # near leg
    _limb(img, near['hip'], near['knee'], (30, 30, 30), 20)
    _limb(img, near['knee'], near['ankle'], (120, 150, 200), 15)
    _limb(img, near['heel'], near['toe'], (20, 20, 20), 10)
    if bgr:
        for lm, p in marker_points(near, landmarks).items():
            if lm in drop:
                continue
            _dot(img, p, bgr, dot_r)
            painted[lm] = p
        if distractor is not None:
            _dot(img, distractor, bgr, dot_r)
    return img, painted, theta, near, far


def synth_clip(path, seconds=6.0, colour='green', landmarks=('hip', 'knee', 'ankle'), distractor=None,
               far_dots=False, drop_rate=0.0, seed=3, dot_r=DOT_R):
    """
    Write a small MJPG clip and return its ground truth:
    {'markers': {lm: (N,2)} painted centres (NaN where dropped), 'knee_angle': (N,) from the painted
    centres (dropped frames use the would-be position), 'theta': (N,), 'n': N}.
    """
    rng = np.random.default_rng(seed)
    n = int(round(seconds * FPS))
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'MJPG'), FPS, (W, H))
    vw.set(cv2.VIDEOWRITER_PROP_QUALITY, 95)
    marks = {lm: np.full((n, 2), np.nan) for lm in landmarks}
    knee_ang = np.zeros(n)
    thetas = np.zeros(n)
    for i in range(n):
        drop = tuple(lm for lm in landmarks if drop_rate and lm == 'knee' and rng.random() < drop_rate)
        img, painted, theta, near, _ = render(i, colour, landmarks, distractor, far_dots, drop, rng, dot_r)
        vw.write(img)
        full = marker_points(near, ('hip', 'knee', 'ankle'))
        knee_ang[i] = angle(full['hip'], full['knee'], full['ankle'])
        thetas[i] = theta
        for lm, p in painted.items():
            marks[lm][i] = p
    vw.release()
    return {'markers': marks, 'knee_angle': knee_ang, 'theta': thetas, 'n': n}


def truth_knee_ext(landmarks_offsets=None):
    """Maximum and minimum painted-marker knee angle over one stroke (1 deg steps)."""
    vals = []
    for th in np.arange(0, 360, 0.5):
        nr = leg(th)
        m = marker_points(nr, ('hip', 'knee', 'ankle'))
        vals.append(angle(m['hip'], m['knee'], m['ankle']))
    return max(vals), min(vals)


class FakeDetector:
    """Pose 'model' for synth_clip: biased, noisy keypoints for both sides, by call count."""

    def __init__(self, noise=1.2, seed=11):
        self.rng = np.random.default_rng(seed)
        self.noise = noise
        self.n = 0
        self.last_mask = None
        self.closed = False

    def process(self, frame, ts_ms=0):
        _, near, far = body(self.n)
        self.n += 1
        out = {}
        for side, pts, z in (('right', near, -0.2), ('left', far, 0.2)):
            for k in ('ear', 'shoulder', 'elbow', 'wrist', 'hip', 'knee', 'ankle', 'heel', 'toe'):
                p = pts[k] + np.asarray(POSE_BIAS.get(k, (0.0, 0.0))) + self.rng.normal(0, self.noise, 2)
                out[f'{side}_{k}'] = (float(p[0]), float(p[1]), 0.95, z)
        out['nose'] = (float(near['ear'][0] + 20), float(near['ear'][1] + 8), 0.95, 0.0)
        return out

    def close(self):
        self.closed = True


def paint_clip(src, dst, track, colour='green', offsets_px=None, radius=None, max_seconds=None):
    """
    Paint stickers onto a real clip at a previous engine run's (normalised) joint track, plus fixed
    pixel offsets. Writes H.264 via imageio-ffmpeg. Returns the painted positions {lm: (N,2)} in
    analysed-frame pixels (the clip must not be wider than the engine's max_width, so they match).
    """
    import imageio_ffmpeg
    offsets_px = offsets_px or {'hip': (-6.0, -8.0), 'knee': (3.0, 2.0), 'ankle': (-4.0, 4.0)}
    fw, fh = track['size']
    cap = cv2.VideoCapture(src)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    gen = imageio_ffmpeg.write_frames(dst, (fw, fh), fps=fps, codec='libx264', pix_fmt_out='yuv420p',
                                      quality=9, macro_block_size=2, ffmpeg_log_level='error')
    gen.send(None)
    n_track = len(track['t'])
    painted = {lm: np.full((n_track, 2), np.nan) for lm in offsets_px}
    r = radius or max(4.0, 0.012 * max(fw, fh))
    i = 0
    try:
        while True:
            ok, img = cap.read()
            if not ok or (max_seconds and i >= max_seconds * fps):
                break
            if img.shape[1] != fw:
                img = cv2.resize(img, (fw, fh), interpolation=cv2.INTER_AREA)
            if i < n_track:
                for lm, off in offsets_px.items():
                    p = track['joints'][lm][i]
                    if p is None:
                        continue
                    q = np.array([p[0] * fw, p[1] * fh]) + off
                    _dot(img, q, DOT_BGR[colour], r)
                    painted[lm][i] = q
            gen.send(np.ascontiguousarray(img[:, :, ::-1]))
            i += 1
    finally:
        cap.release()
        gen.close()
    return painted
