<p align="center"><img src="src/web/static/favicon.svg" width="96" alt="OpenVelo logo"></p>

# OpenVelo: open-source bike fitting

![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Python](https://img.shields.io/badge/python-3.11%E2%80%933.13-blue)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Pose%20Heavy-orange)
![RTMPose](https://img.shields.io/badge/RTMPose-Halpe--26-purple)
[![Ultralytics YOLO Pose](https://img.shields.io/badge/Ultralytics-YOLO%20Pose-111F68)](https://github.com/ultralytics/ultralytics)

**OpenVelo** is a studio-grade bike fit from a short phone video: no fitter, no appointment, no subscription. It tracks your joints, models every pedal stroke and reads the shape of your back, then turns it into measured angles with confidence ranges and a ranked plan of what to change: saddle, reach and bars. Everything runs privately on your own computer, with no account and no cloud service.

![OpenVelo home page](assets/screenshots/home.png)

## Why OpenVelo exists

A professional bike fit at a local shop can cost hundreds, and app-based fitting services like MyVeloFit add up too. That puts a good position out of reach for a lot of riders, even though the core of a fit is measuring a handful of joint angles while you pedal.

I built OpenVelo to do that with plain computer vision on your own computer, for free. Use it as a baseline at home: measure your position, make one small change (saddle height, setback, stem), film again, and check the numbers moved the right way. You can make fast changes yourself and still be confident your fit is in a good range, and save a paid fitter for injuries or a new bike.

OpenVelo is an independent open-source project and is not affiliated with MyVeloFit or any bike-fitting company.

| Guided onboarding | Fit report |
| :---: | :---: |
| ![Onboarding wizard](assets/screenshots/onboarding.png) | ![Fit report](assets/screenshots/report.png) |

## What you get

- **New in 3.0: back roundness and posture correctness.** OpenVelo traces your back from hips to shoulders in every frame and tells you whether you ride with a neutral or rounded back, stroke by stroke. A posture checklist combines back shape with torso, shoulder, elbow and pelvis stability, so you can ride longer and more comfortably. See [Back & posture](#back--posture).

- **Chat-style onboarding.** A fit assistant asks a few quick questions (riding style, height, flexibility, discomfort, cranks, how hard you'll pedal while filming), then three optional ones you can skip: your inseam, your current saddle height, and other bike measurements (saddle setback, bar drop, stem, reach). Answer in your own words ("5'10\"", "Ironman training", "my knees ache at the front") or tap a suggestion; it all runs offline, with no AI service. For flexibility you can also **check it with two photo tests** instead of guessing (see [Measured flexibility](#measured-flexibility)). Then a camera-setup guide, and either an upload or an in-browser recording with a **live framing check** that confirms you're side-on, in frame and pedalling.
- **Measured angles with confidence.** Knee extension and bend, hip, torso, shoulder and elbow, each reported with a 95% range. That ± is precision; a note on the report says how far 2D video typically sits from 3D motion capture (about ±3–5°), so you compare fits filmed the same way instead of chasing single degrees.
- **Effort-aware knee targets.** Tell the assistant (or the fit report) whether you filmed at an easy, steady or hard effort. Knees straighten more under load, so a hard effort raises the knee-extension target by 3°. The knee angle at the bottom of the stroke is shown against published bands for context. See [Effort, accuracy and left/right](#effort-accuracy-and-leftright).
- **A ranked adjustment plan.** Saddle height is given in millimetres when your height is known. A **saddle-height simulator** lets you preview the effect of each change.
- **Your bike, in absolute numbers.** Add your inseam and current saddle height (in the onboarding chat, or later on the fit report) and the plan says "set it to 742 mm", not just "raise ~8 mm". A saddle height check compares the video's target with the classic inseam formulas (LeMond, Hamley & Thomas 109%, Ferrer-Roca), and a **crank length simulator** predicts how shorter cranks would open your knee and hip at the top of the stroke. See [Saddle height, inseam and crank length](#saddle-height-inseam-and-crank-length).
- **Interactive report.** Your video plays with the skeleton, joint angles, crank, a tracked pedal box and your back contour (green, amber or red by roundness) drawn on top. The pedal-stroke chart and the posture charts are synced to playback.
- **More measurements.** Ankle angle and heel drop at 3 o'clock and at the bottom of the stroke, neck angle against your back, wrist bend, hip sway, stroke-to-stroke cadence variation, crank-speed smoothness, and a consistency check that shows whether your knee, hip, torso or back changed over the clip. They're informational: none of them changes your score. See [More measurements](#11-more-measurements-informational). When the foot tracking is clean enough, the Pedalling card also estimates where your **pedal spindle (cleat)** sits along your shoe. See [Cleat fore-aft](#12-cleat-fore-aft-pedal-spindle-search-informational).
- **Back & posture charts.** Hip and shoulder vertical displacement, a back roundness map, the average back shape of every pedal stroke, and stroke timing (average, fastest, slowest). Click a chart to jump the video there. All of it is in the PDF too.
- **Analysis video export.** One click on **Export video** renders a side-by-side MP4: your ride with skeleton, back contour and pedal box, next to a live panel that fills in as you pedal (displacement, roundness map, back shape per stroke, stroke timing and a per-stroke back verdict). Ready to share or send to a coach.
- **Front-view analysis.** Film from in front of (or behind) the bike to see knee tracking, left/right symmetry, pelvic rock and tilt, and sway, with a classic knee-trace chart. See [Front-view analysis](#front-view-analysis).
- **History and comparison.** Every fit is saved, so you can compare before and after each adjustment. Film both sides of the bike and compare a left-side fit with a right-side one to see **left vs right** differences, joint by joint. Export any fit as a PDF.
- **Polished, accessible UI.** Light and dark themes, [Phosphor](https://phosphoricons.com) icons (the free icon set built into Framer), an animated logo for loading states, keyboard shortcuts, and a layout that works down to phone width.
- **Private and offline.** No account, no API key and no cloud service. Video and results stay on your computer.

## Quick start

### 1. Create a conda environment and install the requirements

```bash
git clone https://github.com/pgeedh/OpenVelo.git
cd OpenVelo

conda create -n openvelo python=3.11 -y
conda activate openvelo
pip install -r requirements.txt
```

Python 3.11–3.13 all work. Without conda, use a virtual environment instead: `python3 -m venv .venv && source .venv/bin/activate`, then `pip install -r requirements.txt`.

> The `rtmlib` and `onnxruntime` lines in `requirements.txt` install the optional RTMPose engine. Remove them for a lighter install; the studio uses the bundled MediaPipe model either way.

### 2. Launch the studio

```bash
python app.py
```

The studio opens at **http://127.0.0.1:8501**. No video yet? Select **See a sample report**, or choose **Use the sample ride** in step 3 of a new fit.

Options: `--port 8600`, `--host 0.0.0.0` (to reach the studio from other devices), and `--no-browser`.

#### Running on a network

By default the studio only answers on this computer (`127.0.0.1`/`localhost`), and it refuses other Host names, so a malicious web page can't reach your fits through DNS rebinding. With `--host 0.0.0.0` (or any non-loopback address), anyone who can reach the port could otherwise see riders' videos, so OpenVelo locks itself with an access token and prints a link like `http://localhost:8501/?token=…`. Opening that link once stores the token in a cookie for 30 days; scripts can send `Authorization: Bearer <token>` instead. Treat the link like a password.

| Environment variable | Purpose |
|---|---|
| `OPENVELO_TOKEN` | Use a fixed access token instead of a random one per start (also enables the lock on loopback). |
| `OPENVELO_ALLOWED_HOSTS` | Comma-separated Host names to answer to (default `localhost,127.0.0.1,::1`; `*` for any). Needed when running `uvicorn src.web.app:app` directly on another address. |
| `OPENVELO_ALLOWED_ORIGINS` | Extra origins allowed to upload or delete, e.g. `https://fit.example.com` behind a reverse proxy that rewrites the Host header. |
| `OPENVELO_MAX_UPLOAD_MB` | Upload size limit (default 2048). |

### 3. Record a good video

| Do | Why |
| --- | --- |
| Put the camera exactly side-on (90°) to the bike | Angles are measured in the side-view plane |
| Set the lens at hip height, 2.5–3 m away, in landscape | Keeps the whole bike and rider in frame with little perspective distortion |
| Use bright, even light and fitted clothing | Helps the tracker find your joints |
| Pedal normally for 20–30 s on a trainer, at about 85–95 rpm and your normal working effort | Gives 20+ strokes to model; knee angles change with effort |
| Film your other side too | Compare left and right legs |
| Enter your height in step 1 | Converts angles into millimetre adjustments |
| Optionally add your inseam and saddle height | A better millimetre scale, and an exact target saddle height |

The browser camera check needs a secure page. It works at `http://127.0.0.1` on the same computer. Recording from a phone over your network would need HTTPS, so record on the phone instead and upload the file.

---

## How the measurement works

Reading angles frame by frame and taking the maximum (or a median per stroke) has three problems on real phone footage:

1. **Left/right leg swaps.** Side-on, pose models often swap the near and far leg for a few frames. One swap turns a 145° knee into a 70° one.
2. **Sampling aliasing.** At 30 fps and 90 rpm there are only about 20 frames per revolution, so the true peak usually falls between frames.
3. **Noise at the extremes.** Maximum and minimum are the statistics most sensitive to keypoint jitter.

OpenVelo solves all three with this pipeline (implemented in [`src/kinematics.py`](src/kinematics.py)):

```
video → pose keypoints → leg-identity tracking → cleaning → crank angle θ per frame
      → angle(θ) modelled across all strokes → extremes + 95% CI → personalised targets → plan
```

Conventions: image coordinates have *x* to the right and *y* down, in pixels. Crank angle θ is 0° at top dead centre (12 o'clock), 90° forward (3 o'clock) and 180° at bottom dead centre, increasing in the pedalling direction.

### 1. Pose estimation

Each frame is processed by **MediaPipe Pose Landmarker Heavy** (33 landmarks including heel and toe, bundled in `src/models/`), or optionally **RTMPose-m Halpe-26** via `rtmlib`. Every keypoint carries a confidence score. MediaPipe also gives a relative depth *z*, which tells the near-side limbs from the far ones.

### 2. Leg-identity tracking (two-state Viterbi)

For each limb group (knee, ankle, heel, toe; and elbow, wrist), every frame *t* has a hidden state *s<sub>t</sub>* ∈ {0 = labels as given, 1 = labels swapped}. The tracker finds the state sequence that minimises

$$
J = \sum_t \left[ \frac{\lVert A_t(s_t) - A_{t-1}(s_{t-1}) \rVert + \lVert B_t(s_t) - B_{t-1}(s_{t-1}) \rVert}{\bar L_{\text{thigh}}} + \lambda s_t \right]
$$

where *A* and *B* are the two limb tracks under each labelling, distances are mean joint displacements, $\bar L_{\text{thigh}}$ normalises for scale, and λ = 0.12 is a small prior that favours the model's own labels. A swap costs two jumps of roughly a crank diameter, so Viterbi repairs it. Normal pedalling motion between frames costs little. The near side is picked from MediaPipe depth (lower *z* is closer), or otherwise from the facing direction.

### 3. Cleaning

- Points below 0.35 confidence are discarded.
- **Hampel filter:** samples more than 3 robust SDs ($1.4826 \cdot \text{MAD}$) from the local median are rejected.
- Gaps up to 0.2 s are linearly interpolated.
- Light **zero-phase Savitzky–Golay** smoothing is applied (≈0.12 s window, order 2).

### 4. Crank geometry and crank angle

The pedal spindle is approximated by the ball of the foot, $\mathbf b = \mathbf{heel} + 0.72(\mathbf{toe} - \mathbf{heel})$, which traces the crank circle. (OpenVelo also searches the shoe for the true spindle; see [Cleat fore-aft](#12-cleat-fore-aft-pedal-spindle-search-informational). The crank angle always uses this ball point.) The circle $(c_x, c_y, r)$ is fitted robustly:

1. **Seed:** the better (lower median residual) of the algebraic Kåsa fit and a median seed. The median seed takes the coordinate-wise median as the centre and the median distance as the radius, and a full pedal circle can't be dragged by a few wild points.
2. **Trim:** points with residual $\lvert d_i - r \rvert > 3 \cdot \text{MAD}$ are dropped and the seed is re-fitted.
3. **Refine:** Gauss–Newton on the geometric (orthogonal-distance) error with Huber weights, $w_i = \min\left(1, \frac{1.345 \cdot s}{\lvert d_i - r\rvert}\right)$.

The crank angle of each frame is

$$
\theta = \mathrm{atan2}\big(f(b_x - c_x), -(b_y - c_y)\big) \bmod 360^\circ, \qquad f = \pm 1 \text{ for a rider facing right or left.}
$$

If the unwrapped θ runs backwards, the facing direction was misjudged and *f* is flipped. Cadence is nearly constant within a stroke, so the unwrapped θ is smoothed over ≈0.35 s to remove foot-keypoint jitter.

A second phase estimate comes from the **Hilbert transform** of leg extension (hip–ankle distance): $\varphi = \arg \mathcal H \lbrace d_{\text{hip–ankle}} \rbrace$. It is anchored to true crank angle by the circular-mean offset $\Delta = \mathrm{atan2}\left(\overline{\sin(\theta-\varphi)}, \overline{\cos(\theta-\varphi)}\right)$. OpenVelo then keeps whichever phase explains the knee signal with less scatter (it must be at least 10% better to replace the circle phase). With no usable circle, the Hilbert phase is used alone, with its peak placed at 180°.

**Strokes** are whole revolutions of the unwrapped θ. **Cadence** is the least-squares slope of unwrapped θ against time: $\text{rpm} = \frac{60}{360} \cdot \frac{d\theta}{dt}$.

### 5. Joint angles (per frame, side view)

| Angle | Definition |
| --- | --- |
| Knee | $\angle(\text{hip}, \text{knee}, \text{ankle})$, where 180° is a straight leg |
| Hip | $\angle(\text{shoulder}, \text{hip}, \text{knee})$ |
| Torso | acute angle of hip → shoulder against the horizontal |
| Shoulder | $\angle(\text{hip}, \text{shoulder}, \text{elbow})$ |
| Elbow | $\angle(\text{shoulder}, \text{elbow}, \text{wrist})$ |
| Ankle | $\angle(\text{knee}, \text{ankle}, \text{toe})$; ankling = its range over the stroke |

Inner angles use $\theta_{ABC} = \arccos\frac{(\mathbf A-\mathbf B)\cdot(\mathbf C-\mathbf B)}{\lVert\mathbf A-\mathbf B\rVert \lVert\mathbf C-\mathbf B\rVert}$.

### 6. Crank-angle modelling (robust Fourier regression)

Every frame becomes one sample of angle(θ). Pooling all strokes gives hundreds of samples spread densely around the circle, far denser than any single stroke. Each angle is fitted with a 4-harmonic Fourier series

$$
y(\theta) = a_0 + \sum_{k=1}^{4} \big(a_k \cos k\theta + b_k \sin k\theta\big)
$$

by **iteratively reweighted least squares with Huber weights**, so the occasional bad frame can't pull the curve. The reported values come from the fitted curve, evaluated every 1°:

- **Knee extension** = max of the knee curve; **knee bend** = its min (each reported with the crank angle where it occurs).
- **Closed hip** = min of the hip curve.
- **Torso, shoulder, elbow** = the curve mean, $a_0$.
- **Ankling** = peak-to-peak of the ankle curve.

### 7. 95% confidence ranges (stroke bootstrap)

Whole strokes are resampled with replacement (B = 200), the model is re-fitted, and each statistic is recomputed. The 2.5th–97.5th percentiles give the range shown as ± in the report. Resampling whole strokes, not single frames, respects the correlation between neighbouring frames. On clean side-on footage this typically gives ±0.5–1.5°.

### 8. Millimetre scale and derived quantities

The scale (mm per pixel) comes from, in order of preference:

- **Inseam** (when given): thigh + shank ≈ 1.02 × inseam, so $s = \dfrac{1.02\,I}{\bar L_{\text{thigh}} + \bar L_{\text{shank}}}$. The 1.02 is Winter's 0.491·H over ANSUR II crotch height (0.481·H for both men and women). Crotch height varies about 3% of stature between people, so a measured inseam beats height. It's used only if the video's thigh is 40–60% of the leg (thigh and shank are about equal), otherwise the next source is used.
- **Rider height**, using Winter's anthropometrics: thigh + shank ≈ 0.491·H, so $s = \dfrac{0.491 H}{\bar L_{\text{thigh}} + \bar L_{\text{shank}}}$.
- **Crank circle**, $s = \text{crank length}/r$. This is used only if the implied thigh length is anatomically plausible (330–560 mm), because motion blur on shoes shrinks the fitted radius.

With a scale available:

- **Saddle height change.** The leg is treated as a two-link chain (law of cosines): hip–ankle reach is $d(\theta_k) = \sqrt{L_1^2 + L_2^2 - 2L_1L_2\cos\theta_k}$, so $\Delta_{\text{saddle}} = \big(d(\theta_{\text{target}}) - d(\theta_{\text{measured}})\big)\cdot s$. The target is 1.5° inside the nearest edge of your range, and a single change is capped at 15 mm. The in-app simulator inverts the same relation.
- **Knee vs pedal spindle at 3 o'clock** (reference only) is the horizontal offset from the knee joint centre to the ball of the foot at θ = 90°, read from its own harmonic model. When the [spindle search](#12-cleat-fore-aft-pedal-spindle-search-informational) is accepted, the studio, PDF and CLI show it against the found spindle instead (`biomech.cleat.kops_mm`; `biomech.kops_mm` keeps the ball-of-foot value). It is not the classic KOPS plumb line from the tibial tuberosity, and KOPS has no biomechanical basis ([Bontrager](https://www.sheldonbrown.com/kops.html); Holliday & Swart 2021 class it as anecdotal), so it is never graded or used for advice.
- **Hip rock** is the peak-to-peak of the *periodic* part of hip height (from a harmonic fit, so noise isn't counted as rocking).

### 9. Personalised targets and score

Each discipline has published dynamic-fit ranges (table below). These shift with the rider:

- **Limited flexibility:** hip and torso targets +5°. **Flexible:** −3°. The category comes from the [measured tests](#measured-flexibility) when you take them, otherwise from your answer in the chat.
- **Lower-back pain:** hip and torso +3°.
- **Front-of-knee pain:** favour the upper end of knee extension.
- **Back-of-knee pain:** cap over-extension (−3° at the top of the range).
- **Neck, shoulder or hand pain:** shorter reach and a slightly higher front end.
- **Front-of-hip pain:** no target shift; it lets OpenVelo suggest shorter cranks (see [crank length](#saddle-height-inseam-and-crank-length)).
- **Hard effort while filming:** knee extension +3° (see [effort](#effort-accuracy-and-leftright)).

Each angle is graded **In range**, **Close** (within 3°) or **Adjust**. The fit score is a weighted share in range: knee extension ×3, hip ×2, shoulder ×1.5, knee bend and torso ×1, elbow ×0.5, with partial credit for "Close".

### 10. Capture quality grade

Each fit is graded Good, Fair or Poor from:

- detection rate;
- clip length;
- side-on alignment, the ratio of shoulder separation to torso length, which should be ≤ 0.35;
- model scatter, the robust SD of frames around the knee curve, which should be ≤ 3.5°;
- whether a stroke model could be built.

Poor captures get specific advice on how to re-film.

### 11. More measurements (informational)

These come from data the pipeline already has (implemented in [`src/extended.py`](src/extended.py)). None of them has an established, evidence-based target for 2D video, so they are reported, not graded. They never change the fit score, the posture score or the plan.

| Measurement | Definition | Evidence and why it isn't graded |
| --- | --- | --- |
| Ankle at 3 o'clock / bottom | $\angle(\text{knee}, \text{ankle}, \text{toe})$ from the ankle's crank-angle model at θ = 90° and 180°, with a stroke-bootstrap 95% range | Bike-fit targets for the ankle at BDC are expert opinion: 5–15° plantarflexion (Burt, *Bike Fit*, 2014) and about 13° (de Vey Mestdagh, 1998), both as cited in bike-fit reviews. Healthy adults move the ankle through 26.9 ± 10.5° while pedalling ([Yum et al., 2021](https://doi.org/10.1186/s12891-021-04905-2)). Those use plantarflexion from neutral, not this inner angle, and the foot is MediaPipe's least accurate point ([Bini et al., 2023](https://link.springer.com/article/10.1007/s11332-023-01075-7)). |
| Heel drop | Tilt of the heel → toe line from level, from its own crank-angle model at 90° and 180°; shown as "heel down" or "toe down" | Classic ankling descriptions have the foot roughly level at 3 o'clock and toe-down near the bottom ([Mercer, 1970](https://d.lib.msu.edu/etd/14442)), but riders vary widely and there's no accepted target. |
| Neck vs back | Signed angle from the hip → shoulder line to the shoulder → ear line, as the harmonic mean $a_0$. 0° means ear, shoulder and hip line up (the plumb-line alignment of neutral standing posture); + means the head is raised relative to the back. Also shown: the ear line's angle above level. | No cycling-specific neck threshold has been published. For context: active neck extension in young adults is about 59 ± 10° (Apti et al., 2023, n = 300), and TT riders extend the neck to see the road ([Matthys et al., 2023](https://doi.org/10.3390/app13053274)). |
| Wrist bend | Signed angle between elbow → wrist and wrist → hand, where the hand point is the midpoint of MediaPipe's index and pinky knuckles. The hand is taken from whichever raw wrist is nearest the identity-tracked wrist. MediaPipe only; skipped when hand points are missing, cover under half the frames, or are implausibly sized. | Clinical advice is to keep wrists "relatively neutral" against ulnar-nerve strain ([Physiopedia: Cyclist's palsy](https://www.physio-pedia.com/Cyclist%27s_palsy)), but there's no degree threshold. The side view shows true extension only with palms down (tops, aero extensions). |
| Hip sway | Fore–aft peak-to-peak of the periodic part of hip position (harmonic fit, mm) | No target. It sits beside hip rock in the Pedalling card. |
| Cadence variation | Coefficient of variation of whole-revolution durations, timed from interpolated 360° crossings of the unwrapped crank angle (not frame-counted), plus the slowest and fastest stroke in rpm | No target. It describes how steady the clip was. |
| Crank speed swing | Raw crank angle of the ball of the foot (not the smoothed phase), after mapping the pedal path's fitted ellipse back to a circle (Fitzgibbon direct ellipse fit on the circle-fit inliers), so a camera slightly off side-on can't fake dead spots. Then central-difference speed and a Huber harmonic model of speed against crank angle. Uniformity = (max − min) / mean of the 2-harmonic curve, plus the slowest sector (dead spot). | Within-stroke speed depends on coordination and on trainer and drivetrain inertia (a power-meter maker's white paper, [*Influence of Angular Velocity of Pedaling on the Accuracy of the Measurement of Cyclist Power*](https://media.dcrainmaker.com/images/2018/05/Influence-of-Angular-Velocity-of-Pedaling-on-the-Accuracy-of-the-Measurement-of-Cyclist-Power.pdf); critique: [arXiv:2406.10084](https://arxiv.org/abs/2406.10084)). Foot-keypoint noise easily swamps it, so a reliability gate applies (below). |
| Consistency drift | Per stroke: the whole-clip model's statistic plus that stroke's median residual near the extreme (±60° of crank angle), for knee extension, closed hip and torso, plus the per-stroke back roundness. A Theil–Sen line through those values gives the total change over the clip; resampling strokes (B = 400) gives a 95% range. | Kinematics change by the end of a test to exhaustion ([Bini et al., 2010](https://pubmed.ncbi.nlm.nih.gov/19028111/)), and a fit should account for fatigue and effort ([Holliday & Swart, 2022](https://pubmed.ncbi.nlm.nih.gov/34798992/)). A 20–45 s clip mostly shows settling in, so this is labelled consistency, not fatigue. |

**Heuristic rules** (labelled as such in the code):

- **Drift.** It needs at least 9 whole strokes. A change is flagged **Changed** only when its 95% range excludes zero **and** it exceeds 3° (2 percentage points for back roundness). A real effect has to be both beyond noise and big enough to matter. To see fatigue, film the end of a long interval.
- **Crank speed swing.** It's shown only when:
  - the 3rd- and 4th-harmonic content is under half the 1st and 2nd (real dead spots are 1× and 2× per revolution; foot-tracking jitter adds 3× and 4×);
  - the swing is at most 30%;
  - its stroke-bootstrap 95% range is narrower than the value.

  On synthetic tests, constant cadence reads under 1%, a 10% slow-down at top and bottom dead centre reads 20 ± 1.5%, and 2 px of foot jitter stays under 5%. A 10% squashed (oblique) circle at constant cadence reads 0% after the ellipse step, against a false 20% without it. On the bundled phone clips the gate reports "not resolvable": the swing reads 22–41% with strong 3×/4× content.
- **Ankle and heel drop** are hidden for the Ultralytics engine without custom foot weights, because its foot is synthesised from the shank.

Fits saved before these measurements still open. In the studio, their ankle and heel values are read from the stored stroke curves (the PDF shows them only for new fits); analyse the video again to add the rest.

### 12. Cleat fore-aft: pedal-spindle search (informational)

The 0.72 ball-of-foot point is a convention. The pedal spindle is wherever the cleat puts it, and it is the one point fixed in the shoe that moves on a true circle around the bottom bracket: any other shoe point adds the foot's rotation (ankling) to the crank circle. [`src/cleat.py`](src/cleat.py) searches the shoe for that point.

**Foot frame.** Per frame, $\mathbf v = \mathbf{toe} - \mathbf{heel}$, $L = \lVert\mathbf v\rVert$, $\mathbf u = \mathbf v / L$, and $\mathbf n = f\,(-u_y, u_x)$ with *f* = ±1 for a rider facing right or left. With image *y* pointing down, **n** is the sole normal: straight down for a level foot, whichever way the rider faces, and it turns with the foot. Candidates are

$$
\mathbf P(a, b) = \mathbf{heel} + a\,\mathbf v + b\,L\,\mathbf n, \qquad a \in [0.40, 0.90],\; b \in [0, 0.15].
$$

**Score.** Each candidate path gets the same robust circle fit as §4. Its score is the normalised geometric residual $\text{rms}/r$, with each frame's squared residual capped at $(3\sigma_0)^2$, where $\sigma_0$ is the robust residual scale of the default (0.72, 0) path. One shared cap keeps candidates comparable and stops a few mis-tracked frames from steering the search. When the millimetre scale comes from height or inseam, and so is independent of the crank circle, a small crank-length term is added: $0.1 \cdot \max(0, \lvert r s - \text{crank}\rvert/\text{crank} - 0.05)$. It has a 5% dead zone, because body-proportion scales are only good to about 5%. The search runs on a coarse grid (0.05 × 0.025), then on a fine local grid (0.01 × 0.005).

**Uncertainty.** The 95% range of *a* combines two sources:

- **Strokes.** Whole strokes are resampled (B = 40), and *a* is re-optimised at *b*\*.
- **Camera angle.** The search is repeated with the foot's horizontal coordinates stretched and squashed by 3% about the crank centre, which is roughly a camera 14° off square.

The camera term matters. A slightly oblique camera turns the crank circle into an ellipse, and an off-spindle point with once-per-revolution ankling also traces an ellipse, so the two trade off. On a synthetic rider with the spindle at 0.62, a 3% squash moved the answer to 0.66. For the same reason, the crank-speed ellipse normalisation (§11) is **not** applied per candidate: it would absorb the very distortion that locates the spindle.

**Why it is hard.** A point a distance *D* off the spindle swings around it only as the foot pitches, so the signal is *D* × the ankling angle. For a point 10% of foot length off, with 20° of ankling, that's under 2 px on a 100 px shoe. Keypoint noise also biases the search: a candidate's jitter is $(1-a)^2\sigma_\text{heel}^2 + a^2\sigma_\text{toe}^2$, so the noisier landmark pushes *a* toward the other one.

**Gates** (heuristics, tuned on synthetic riders and the bundled clips). No spindle is reported unless all of these pass:

| Gate | Threshold | Why |
| --- | --- | --- |
| Frame rate | ≥ 24 fps | Fewer than ~16 frames per stroke at 90 rpm; shoe keypoint lag dominates |
| Clip | ≥ 8 whole strokes; heel and toe tracked in ≥ 70% of frames | Enough strokes to bootstrap |
| Foot length stability | robust CV of heel–toe length ≤ 10% | A shoe doesn't change length; bigger swings mean a sliding keypoint |
| Ankling | foot pitch range ≥ 10° | Without ankling, every shoe point traces the same circle |
| Side-on | shoulder overlap ≤ 0.35 (the §10 check) | An angled view can mimic a cleat offset |
| Pedal path shape | default path ellipse axis ratio ≥ 0.90 | A clearly oval path means the camera isn't square |
| Residual | best rms/*r* ≤ 5% | Synthetic riders with 3 px jitter on a 60 px crank sit at 2.5% |
| Improvement | residual ≥ 15% lower than at (0.72, 0) (the crank-length term is left out of this ratio) | Otherwise the ball-of-foot estimate stands |
| Range | *a*\* not at 0.40 or 0.90; 95% range ≤ 0.12 wide | Edge answers and unstable answers aren't trusted |

Confidence is **high** when the 95% range is at most 0.08 wide and the improvement is at least 30%, otherwise **moderate**. On synthetic riders (60 px crank, 96 px shoe, 1.5 px keypoint jitter, 15 s at 88 rpm, about 22° peak-to-peak ankling, both facings, three noise seeds), a spindle at (0.62, 0.08) is recovered within 0.02 in *a* and 0.02 in *b* (95% range about 0.09 wide, moderate confidence), and (0.55, 0.12) within 0.01. A ±15% error in the millimetre scale moves *a* by at most 0.02. A spindle at the default 0.72 is correctly not reported as a change. 6 px jitter, 4 s clips, 15 fps and almost no ankling (about 4° peak-to-peak) are all rejected. With the camera squashed 2%, the answer is accepted and its range contains the truth; at 3–4% it is rejected. The camera term only covers about ±3% (roughly 14° off square), so a more oblique camera that still passed the other gates could give a biased answer.

**Output** (`biomech.cleat`):

- **Position.** `a`, `b` and `a_ci`.
- **`offset_mm`.** The spindle minus the ball-of-foot estimate along the foot (+ = toward the toe), plus `below_sole_mm`, when a scale exists.
- **Status.** `accepted`, `confidence` and `reason`.
- **`interpretation`.** Plain language: where the spindle sits as a percentage of heel-to-toe-tip length. Bands: around 67–77% is "close to the traditional ball-of-foot position"; 60–67% is "toward the mid-foot"; 60% or less is "mid-foot (arch)"; 77% or more is "ahead".
- **`diagnostics`.** The best guess and every gate value. It's kept for transparency and never displayed.

When a result is rejected, `a`, `b` and `offset_mm` are empty and the studio shows why.

**Evidence and why it isn't graded.**

- **Convention.** The traditional convention puts the spindle under the ball of the foot.
- **Paton 2009.** Moving the cleat from riders' preferred position to under the arch lowered steady-state oxygen use by 2.4% (±1.1%) at 60% of peak power, with no clear change in 30-minute time-trial power (−1.5% ± 2.9%) ([Paton 2009](https://pubmed.ncbi.nlm.nih.gov/20029102/)).
- **Bands.** The wording bands (ball of foot about 67–77%, mid-foot 60% or less) are OpenVelo's descriptive choice, not published cut-offs.
- **Keypoint accuracy.** The foot points are MediaPipe's least accurate ([Bini et al., 2023](https://link.springer.com/article/10.1007/s11332-023-01075-7)).
- **Not graded.** The value is informational and never changes the score or the plan.
- **Shoe, not foot.** MediaPipe's heel and toe points sit on the shoe, so the percentage is of shoe length.

**Crank angle and existing metrics are unchanged.** The crank angle keeps the 0.72 ball point even when a spindle is accepted. The ball and the spindle are a fixed distance apart in the shoe, so their crank angles differ only by an ankling wobble (up to ~3° on the synthetic rider above). Re-modelling with the true spindle's angle changed knee extension, knee bend and closed hip by under 0.02° and knee scatter by under 1%: not a measurable improvement. On the bundled clips, every metric is identical before and after this feature (Δ = 0.000°):

| Clip | Result | Main reason |
| --- | --- | --- |
| testvideo1 | Not located | Foot points wobble 15% of the crank radius off a circle; best point only 9% better than the ball, at the toe end of the range |
| testvideo2 | Not located | Heel–toe length varies 16% (sliding foot keypoints) |
| tes1 | Not located | 16% wobble; 6% improvement; oval path (axis ratio 0.77) |
| tes2 | Not located | 10% wobble; 5% improvement; range 78–90% of foot length |

On tes1 and testvideo1 the residual falls steadily from heel to toe (the heel point is the noisier one there), so the best "spindle" drifts to the toe tip; on tes2 it bottoms out near 0.75–0.85 but is still twice the 5% limit. To give the search a chance, film side-on, close enough that the shoe is clearly visible, in good light, with the near-side heel in view through the whole stroke.

## Saddle height, inseam and crank length

Angles tell you which way to move; your bike's measurements turn that into a number you can set with a tape measure (implemented in [`src/bike_fit.py`](src/bike_fit.py)). All inputs are optional: give them in the onboarding chat or add them on the fit report afterwards (**Your bike & saddle height → Edit measurements**), and the plan updates without re-running the video.

| Input | How to measure |
| --- | --- |
| Inseam | Barefoot against a wall, a book pressed up firmly between your legs, floor to the top of the book (cm) |
| Saddle height | Centre of the bottom bracket to the top of the saddle, along the seat tube (mm) |
| Saddle setback | How far the saddle nose sits behind the bottom bracket; negative if ahead (mm) |
| Bar drop | Top of the saddle to the top of the bars; negative if the bars are higher (mm) |
| Stem, reach | Stem length; saddle nose to the centre of the handlebar (mm) |

**Absolute target.** With a current saddle height, the target is *current + the plan's step*, where the step is the same law-of-cosines change shown in the plan (§8, clamped to 2–15 mm). If the change needed is bigger than 15 mm, the target is marked as a first step. If your knee extension is already in range, the target is your current height. The saddle-height simulator also shows the absolute height. With a stem length, a "reach looks short/long" item names the stem to try.

**Saddle height check.** Classic inseam methods, all converted to bottom bracket → top of saddle:

| Method | Formula | Source |
| --- | --- | --- |
| LeMond | 0.883 × inseam | LeMond & Gordis, *Greg LeMond's Complete Book of Bicycling* (1987) |
| Hamley & Thomas | 1.09 × inseam − crank (106–109% band) | Hamley & Thomas, *J Physiol* 1967;191:55P; band from Gregor & Broker 1991 |
| Ferrer-Roca regression | (22.1 + 0.896·inseam − 0.15·knee flexion) cm − crank, at 30–40° | Ferrer-Roca et al., *J Strength Cond Res* 2012;26(11):3025–3029; regression from the ISBS 2011 proceedings version (*Portuguese J Sport Sci* 11 Suppl 2:227–230) |
| Holmes (knee angle) | 25–35° knee flexion at bottom dead centre (static) | Holmes, Pruitt & Whalen, *Clin Sports Med* 1994;13(1):187–203 |

The Holmes method is what the video measures, but while riding: lateral pelvic tilt adds about 5–6° of knee flexion over the static goniometer value, so 25–35° static corresponds to about 30–40° dynamic (Ferrer-Roca et al. 2012). That is the same 140–150° knee-extension target OpenVelo already uses. **The video takes precedence.** The inseam formulas are a sanity band: 109% of inseam put the knee outside 25–35° in 73% of riders (Peveler & Green, *J Strength Cond Res* 2011;25(3):629–633), 106–109% didn't guarantee 30–40° while riding (Ferrer-Roca 2012), and a systematic review calls these methods "not well established", recommending the knee-angle method instead (Bini, Hume & Croft, *Sports Med* 2011;41(6):463–476). Formulas also ignore shoe, cleat, pedal and saddle differences. The card flags a current height more than 10 mm outside the formula band, and a gap of more than 60 mm (usually a measuring mistake).

**Leg-length cross-check.** When the scale didn't come from your inseam, the video's thigh + shank is compared with 1.02 × inseam; more than ±12% off suggests a wrong height or inseam, or a camera that isn't side-on.

**Crank length.** Crank length barely changes power: in Martin & Spirduso (*Eur J Appl Physiol* 2001;84:413–418), maximal power varied under 4% from 120 to 220 mm, and 170 mm cranks were at most ~0.5% below the optimum (~20% of leg length, or 41% of tibia length). Small reductions lower hip and knee flexion with no loss of power (Reynolds et al., *Sports Biomech* 2025, doi:10.1080/14763141.2025.2511755). So OpenVelo suggests **shorter** cranks only for a clear reason: the closed hip angle or the knee bend at the top of the stroke is below its target, or you report front-of-hip pain. It never suggests longer cranks. The rules of thumb are shown as a cross-check only: 20% of leg length, applied here to thigh + shank ≈ 1.02 × inseam (≈ 0.204 × inseam; Martin & Spirduso's own leg-length measure may differ), up to Palm/Zinn's 0.216 × inseam, a fitter convention rather than a tested finding.

The **crank length simulator** re-poses your measured leg on each shorter crank:

1. Pedal path $P(\theta) = C + r'(f\sin\theta, -\cos\theta)$ around the fitted crank centre *C*.
2. The ankle keeps its measured offset from the pedal at every crank angle (10° bins), so your ankling is preserved.
3. The saddle (hip and shoulder) is raised by $r - r'$ along a 73° seat tube, so extension at the bottom is unchanged.
4. The leg is solved as a two-link chain (thigh $L_1$, shank $L_2$) at every 5° of crank angle, giving the minimum knee angle and the most-closed hip angle (shoulder–hip–knee).
5. Only the *change* from the model's own prediction at your current crank is applied to your measured angles.

On typical geometry, 5 mm shorter opens the knee at the top of the stroke by about 1.5° and the hip by about 1°. The suggested size is the longest crank (smallest change, up to 15 mm) that brings the angles into range. If none does, it suggests about 10 mm shorter and says it may not be enough on its own.

**Bar drop.** Hamstring flexibility predicts how much handlebar drop riders run (Holliday & Swart, *Sports Med Health Sci* 2021;3(2):93–100). There's no numeric threshold, so with limited flexibility and a positive drop the card adds a note, not a rule.

## Effort, accuracy and left/right

**Effort while filming.** Set in the onboarding chat (Skip means steady), sent as the form field `effort` (`easy`, `steady` or `hard`), stored in `rider.effort` and editable on the fit report next to the riding style (`POST /api/sessions/{id}/rescore` with `effort`). Front-view fits ignore it.

| Effort | Knee extension target (peak) | Knee at bottom (180°), context only |
| --- | --- | --- |
| Easy, steady (tempo) | 140–150° (the established 30–40° flexion target) | 137–147° |
| Hard | 143–153°: **derived**, not directly published | 140–150° |

Swart & Holliday ([2019](https://pubmed.ncbi.nlm.nih.gov/31834181/)) report 33–43° of knee flexion at the bottom of the stroke at low effort and 30–40° at high effort, and Millour et al. ([2019](https://pubmed.ncbi.nlm.nih.gov/32022807/)) found the bottom reads about 3° more flexed than peak extension. The hard-effort band adds those together. The shift applies before the pain shifts, so statuses, the score, the saddle advice and the simulator all follow it. Film at your normal working effort for the most useful fit.

**Precision vs accuracy.** The ± on each angle is the stroke-bootstrap 95% range (§7): how repeatable the reading is. Against 3D motion capture, 2D video is typically off by about ±3–5°: knee angles differ by about 2° ([Fonda et al. 2014](https://pubmed.ncbi.nlm.nih.gov/24499342/)) and MediaPipe differs from markers by 3–9° across hip, knee and ankle ([Bini et al. 2023](https://link.springer.com/article/10.1007/s11332-023-01075-7)). Each result carries `accuracy_deg: [3, 5]` for the note on the Measurements card and in the PDF. It never changes a status.

**Left vs right.** A side view measures the leg nearer the camera (`extra.side`). Open **Compare** on a side-view video fit and pick a fit of the other side: a **Left vs right** table lists knee extension, knee bend, closed hip, ankle range, knee at the bottom and the ankle/heel values with L, R and L − R (`GET /api/compare?a=…&b=…`, [`src/asymmetry.py`](src/asymmetry.py)). A row is marked **Different** when |L − R| is over 3° and over the two fits' 95% half-widths added together. That is a heuristic: there is no published norm for left/right joint angles, and force asymmetry of 11–21% between legs is common ([Bini & Hume 2015](https://pubmed.ncbi.nlm.nih.gov/26470634/)). A knee-extension difference that persists across clips can point to a leg-length difference or cleat setup; have a fitter confirm it before shimming (a fitter may shim about half of a confirmed difference).

## Measured flexibility

Self-reported flexibility ("can you touch your toes?") is a guess. Holliday & Swart ([2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC9219349), *Sports Med Health Sci* 3(2):93–100, 50 male road cyclists) found that hamstring length, measured with a knee extension angle test, predicted saddle height (p < 0.01) and handlebar drop (p = 0.01), and lumbar flexion, measured with the modified Schober test, also predicted saddle height (p = 0.04). So OpenVelo can measure flexibility instead: tap **Check my flexibility** on the chat's flexibility question, or on the fit report (under the plan). Each photo test takes one side-on photo, which a helper takes with you whole in frame.

| Test | Protocol | Reported as | Limited | Average | Flexible |
| --- | --- | --- | --- | --- | --- |
| **Active knee extension** (hamstrings) | Lie on your back, other leg flat. Hold one thigh vertical (hip at 90°) with both hands and straighten that knee as far as you can (Gajdosik & Lusin, *Phys Ther* 1983;63(7):1085–90) | Knee extension deficit: 180° − hip–knee–ankle angle | over 20° | 11–20° | 10° or less |
| **Toe touch** (hamstrings + lower back) | Stand side-on, feet together, knees straight; bend forward, arms and fingers hanging straight down | Fingertip-to-floor distance (+ = above the floor) | over +5 cm | +5 to −10 cm | −10 cm or further (palms flat) |
| **Modified Schober** (lumbar flexion, typed in) | A helper marks 5 cm below and 10 cm above the lumbosacral junction (Macrae & Wright, *Ann Rheum Dis* 1969;28(6):584–9), you bend forward, they re-measure | Increase between the marks (cm) | under 5 cm moves the result one step toward limited | 5 cm or more: no change | never raises it |

**Where the thresholds come from.**
- **Knee extension, 20°:** the conventional cut-off for tight hamstrings on the active test. Published cut-offs range from 15° to 60°. Yıldırım et al. ([*Balkan Med J* 2018;35(5):388–93](https://pmc.ncbi.nlm.nih.gov/articles/PMC6158462/)) measured 33.0° for men and 23.4° for women in healthy young adults, so 20° is on the strict side.
- **Knee extension, 10°:** Holliday & Swart's benchmark for good flexibility ("within 10° of full extension"). Their test was passive and reported 90° as a straight leg (their cyclists averaged 47 ± 16°, i.e. about 43° short of straight), so applying it to an active test is **derived**.
- **Toe touch:** no published cut-offs. The bands mirror the chat's wording (can't reach the toes / fingertips reach the toes / palms on the floor) and Holliday & Swart's cyclists (−0.2 ± 9.6 cm, measured on a 20 cm box). **Heuristic.**
- **Modified Schober, 5 cm:** the long-standing convention for normal lumbar flexion. Taheri et al. ([*Sci Rep* 2024](https://doi.org/10.1038/s41598-024-54787-2)) found the 5 cm cut-off gives many false "restricted" results against device measurements (they tested the original 10 cm Schober). So here it can only nudge the result toward limited. Holliday & Swart's cyclists all gained 5–10 cm (mean 6.9).

**Precedence.** A valid knee extension test decides the category. Without one, a valid toe touch decides. Without either, your self-report does. A Schober increase under 5 cm then moves the result one step toward limited. Measured beats self-report. On the fit report, **Use my self-report instead** drops the measurement, and answering the chat question by hand replaces an earlier measurement. The fit stores values only, never the photos, in `rider.flexibility_test` (`source`, `category`, `self_report`, `basis`, `tests`, `summary`). The report and PDF read e.g. "Flexibility: Limited (measured: knee extension deficit 32°)", and the PDF lists each test against its threshold.

**How it's measured.** `POST /api/flexibility` (form fields `file`, `test` = `kea` or `toe_touch`, optional `height_cm`) runs single-image pose ([`src/flexibility.py`](src/flexibility.py), same pose engines and upload limits as fits). It stores nothing and returns the values, a category, warnings and an annotated JPEG (data URL). The category is `null` when the photo isn't a valid test.
- **Knee extension:** the measured leg is the raised one (highest knee and ankle), whichever way you lie. Hip flexion is 180° − the shoulder–hip–knee angle. Results are graded only when the hip is within 15° of 90°, the trunk lies within 30° of horizontal and the other thigh is flat. A thigh short of vertical slackens the hamstrings and flatters the result.
- **Toe touch:** the fingertips are estimated from the lower wrist plus an average hand length (10.8% of height). The floor is the lowest heel or toe point. Centimetres come from the shank (knee to ankle = 24.6% of height; Drillis & Contini, via Winter). Without your height it assumes 175 cm. The distance is also returned as a share of height (`ftf_pct_height`), which doesn't depend on the height you enter. Results are graded only with straight knees (knee angle ≥ 165°) and a real forward bend.
- **Warnings** flag a camera that isn't side-on (both shoulders visible), poorly seen joints, missing feet and an unknown height. A photo with nobody in it, or without the needed joints, returns a clear 422.

`create_job` takes the same values as the form field `flexibility_test` (JSON: `{"self_report": …, "tests": {"kea": {…}, "toe_touch": {…}, "schober_cm": …}}`), and `rescore` takes it as a body field (leave it out to keep the stored result, send `null` to drop it). The server re-validates the numbers and recomputes every category, so a client can't send its own.

**Limitations.**
- A 2D photo of a 3D test: if the camera isn't square to your side and level with your hip, the knee and hip angles are foreshortened.
- Pose tracking adds a few degrees of error. The active knee extension test itself has a minimal detectable change of about 12° between sessions ([Olivencia et al. 2020](https://pubmed.ncbi.nlm.nih.gov/33110697/)), so treat results near a threshold as borderline.
- Pose models are trained mostly on upright people, so expect more misses lying down. The supine detection and all thresholds have been checked on synthetic keypoints, not on real photos of the tests.
- The fingertip position is estimated, not tracked.
- Holliday & Swart studied 50 male road cyclists, with modest explained variance (adjusted R² 0.46 for saddle height, 0.25 for bar drop). OpenVelo uses the category only for the existing ±5°/−3° hip and torso shifts, not their regression coefficients.
- The tests measure different things: the knee extension test correlates only weakly with fingertip-to-floor ([Hansberger et al. 2019](https://pubmed.ncbi.nlm.nih.gov/30997277/)).

## Sticker calibration mode

Professional fits put markers on bony landmarks. Markerless pose estimation is typically 3–9° off 3D marker capture across hip, knee and ankle ([Bini et al. 2023](https://link.springer.com/article/10.1007/s11332-023-01075-7)), so OpenVelo can measure the leg from stickers instead (implemented in [`src/markers.py`](src/markers.py)). It is optional and side-view only.

**Protocol.** In the filming step, turn on **Use stickers for higher accuracy** and pick the sticker colour (form field `markers`: `off` (default), `green`, `orange`, `pink` or `auto`; anything else is a 400; front-view and photo fits ignore it; CLI `--markers green`). Use 15–25 mm round stickers in one fluorescent colour, matt, flat and facing the camera, on the side nearest the camera:

| Sticker | Landmark | How to find it |
| --- | --- | --- |
| Hip (needed) | Greater trochanter | The bony bump on the outside of the hip; it rolls under your fingers when you turn the foot in and out |
| Knee (needed) | Lateral femoral epicondyle | The bony point on the outside of the knee, just above the joint line |
| Ankle (needed) | Lateral malleolus | The outer ankle bone |
| Shoulder (optional) | Acromion | The bony tip of the shoulder |
| Elbow (optional) | Lateral humeral epicondyle | The outer elbow bone |
| Foot (optional) | 5th metatarsal head | The bump on the outside of the shoe at its widest point |

Avoid the sticker colour on kit, shoes and bike, film in bright even light, and follow the usual filming guide.

**Detection** (per analysed frame, on the same resized frame the pose model sees):

1. HSV segmentation with a loose preset range per colour (OpenCV hue 33–88 green; 3–22 orange with saturation ≥ 150 and value ≥ 140, because orange overlaps skin; 140–179 and 0–2 pink, which wraps past red), then a 3×3 opening and closing.
2. Connected components between about 0.2% and 8% of the frame's longer side across, kept when their second-moment ellipse is filled (0.6–1.4) and no more than about 3:1 (motion blur stretches a dot). A component that is too big or not round, typically a sticker touching fabric of a similar hue, is split once at its Otsu brightness threshold, since fluorescent stickers are brighter than dyed cloth.
3. Sub-pixel centroid: saturation-weighted over the slightly grown blob, so anti-aliased edge pixels count by how much sticker they hold. On synthetic dots this is within 0.15 px.

**Assignment and tracking** (after the pose pipeline, using its identity-corrected near-side tracks as priors):

1. Blobs are size-gated against the thigh length (equivalent diameter 1.5–25% of it).
2. *Pass 1* keeps only unambiguous matches to the pose priors (nearest blob within 0.35 thigh, runner-up at least twice as far, and not nearer another landmark). From these: each sticker's offset from its pose joint, stored in that segment's own frame (thigh, shank, foot, trunk or upper arm) so it rotates with the limb; the typical dot size; the sticker thigh and shank lengths; and, from the first confident frames, a refined colour model (hue window around the circular median, saturation and value floors). `auto` runs pass 1 for every preset and keeps the colour whose dots match hip, knee and ankle in the most frames, not the one with the most pixels, so a jersey or bike can't win.
3. *Pass 2* tracks frame by frame. Each landmark has a constant-velocity prediction from its last two detections and a pose prediction (prior plus learned offset). Blobs are assigned by the Hungarian algorithm on the normalised distance to the nearer prediction (motion gate 0.2 thigh, widening after misses; pose gate 0.35 thigh; never more than 0.7 thigh from the body), with a "missing" option, so an extra blob or a missing dot leaves a gap instead of a swap. Blobs more than twice the landmark's usual area (two merged dots) are rejected.
4. *Rigid-segment check*: the hip–knee and knee–ankle sticker distances are nearly constant (tolerance: the larger of 3 px, 8% and 3 robust SDs from pass 1). An assignment that breaks one is fixed by swapping a single landmark to another gated blob that fits, knee first; otherwise the knee is dropped when both distances break, else whichever end of the broken segment is further from its pose prediction.
5. Hampel filter and gap filling up to 0.2 s, as for the pose tracks.

**Angles and model.** Knee = ∠(hip, knee, ankle stickers); hip = ∠(shoulder sticker, or the pose shoulder, hip and knee stickers); ankle = ∠(knee, ankle, foot stickers) with a foot sticker; torso, shoulder and elbow when those stickers are present. Each runs through the same crank-angle Fourier model (§6) and stroke bootstrap (§7), using the pose pipeline's crank angle θ and stroke ids, so the two sets of numbers are directly comparable.

**Policy** (heuristic thresholds). The stickers become the source of knee extension, knee bend and the closed hip angle (value and 95% range), and so of the statuses, score, plan and saddle advice, the stroke chart, the per-frame angles and key-frame labels, and the knee at the bottom, only when all of these hold:

- the hip, knee and ankle stickers are found together in ≥ 80% of the frames with a rider;
- at least 2 whole strokes are modelled and the sticker knee scatters ≤ ±4° around its model (R² ≥ 0.8);
- the robust CV of the sticker thigh and shank lengths is ≤ 12% (larger means a sticker was confused with something);
- sticker and markerless knee extension differ by ≤ 15°, well beyond the 3–9° markerless error.

Otherwise the markerless values stay and the first failing reason is shown (colour not found, coverage, scatter, mismatch). Either way the result stores a `markers` block: mode and resolved colour, the refined colour model, coverage per landmark and for the leg, landmarks found, learned offsets (px), dot size, segment CV, rejected blobs, the per-metric sticker value, markerless value, **offset** (sticker − markerless, this rider's calibration for this camera set-up and pose engine) and 95% range, the model fit, and `used_as_primary` and `reason`. The track gains `markers` (normalised positions per frame) for the player's **Stickers** layer, and key-frame snapshots draw the detected stickers. The fit report has a **Marker calibration** card and the PDF a matching section. Ankle range from the foot sticker uses the 5th metatarsal, not the toe, so it is shown but not compared. The swapped metrics persist in `metrics`, so re-scoring (style, effort, measurements) keeps them; the saddle simulator and crank simulator keep the pose thigh and shank lengths.

**Validation.** `tests/test_markers.py` renders synthetic side-view clips on the fly (`tests/marker_synth.py`) with dots at known offsets from the joints and a fake pose model with a deliberate 4–6 px joint bias. Sticker positions come out within 1.5 px (median under 0.6 px), the per-frame sticker knee angle within 0.5° median and 1° at the 95th percentile, and modelled knee extension and bend within 1° of the painted geometry, while the biased markerless knee is more than 2° off, which the offset reports. A same-colour distractor that the knee sticker passes within one dot diameter of, plus randomly missing knee dots and dots on the far leg, never swap identities; without the rigid-segment check the same test fails. The constant-velocity prediction isn't proven by this test: it still passes without it, because the synthetic pose priors are accurate. Sticker-sized 5 px dots keep full coverage. A clip without stickers falls back with "No fluorescent green stickers were found", sparse stickers fall back on coverage, and `auto` picks pink over a red jersey. With `OPENVELO_SLOW_TESTS=1`, a real sample clip is run through MediaPipe, sticker-sized 6 px dots are painted at its tracked joints, and the full engine is run again: sticker knee extension matches the painted geometry within 1°.

**Limitations.**

- **Skin motion.** Skin markers move over the bone, and the greater trochanter is among the worst: the sticker slides several centimetres as the hip flexes, so sticker hip angles stay a few degrees uncertain and the trochanter isn't the hip joint centre. The knee and ankle stickers are much better.
- **Colour clashes.** Clothing, shoes, bike paint or lighting in the sticker colour can be mistaken for a sticker, or merge with one. The tracker and the segment check catch most of these; when they don't, coverage or scatter usually fails the policy. Pick a colour nothing else in the frame has.
- **Still 2D.** Stickers remove the pose model's joint-finding error, not perspective. A camera that isn't square to the bike, or knee travel towards and away from the camera, still skews the angles; 2D marker video is typically about 2° from 3D capture at the knee ([Fonda et al. 2014](https://pubmed.ncbi.nlm.nih.gov/24499342/)).
- **Small or blurred dots.** Dots need to be about 4 px across in the video. On a real H.264 clip with painted dots, 4 px dots were found in 98% of frames, while 3 px dropped to 75% and the fit fell back. A 15 mm sticker reaches 4 px when the thigh is about 110 px long. Heavy motion blur at the ankle also loses dots, so film closer or at a higher shutter speed. Real sticker footage hasn't been tested yet: preset hue ranges, blur and skin motion were only checked on painted dots.
- **Mixed sources.** On a sticker fit, the knee and closed-hip headlines come from the stickers. The consistency (drift) rows, the open hip angle and the capture-quality scatter still come from the pose model, so they can differ from the headline by the calibration offset. Comparing a sticker fit with a markerless one shows a warning.
- **Offsets are personal.** The calibration offset depends on the rider, sticker placement, camera position and pose engine. It isn't applied to other fits.
- The stickers aren't used as a millimetre scale.

## Back & posture

![Back & posture card](assets/screenshots/posture.png)

| Back contour on the video | Posture panel in the PDF report |
| :---: | :---: |
| ![Back contour overlay](assets/screenshots/back-contour.jpg) | ![Posture panel](assets/screenshots/posture-panel.jpg) |

Pose models give only two points on the trunk (shoulder and hip), so they can't see a hunched back. OpenVelo reads it from your silhouette instead (implemented in [`src/posture.py`](src/posture.py)):

1. **Silhouette.** MediaPipe's person segmentation mask comes with every frame.
2. **Back contour.** The hip → shoulder line is split into 15 stations (18–94% of its length, which skips the glutes and the neck). From each station OpenVelo steps along the normal pointing out of your back until it leaves the silhouette. That edge point is the back contour.
3. **Roundness.** Each contour point's signed distance from the straight line joining the contour's ends, as a percentage of back length (+ = bulging out). The **roundness index** is the peak of that curve. A 5-frame moving median removes mask flicker.
4. **Verdict.** Under 4% is a **neutral back**, 4–6.5% **slight rounding**, and 6.5% or more a **rounded back**. These bands were calibrated on the bundled clips: an upright, flat back reads about 2%, and visibly hunched road and TT positions read 7–10%.
5. **Per stroke.** Using the crank-angle strokes from the kinematics model, each stroke gets its median roundness, its average back shape and its duration. Strokes cut off by the clip's start or end are left out of the timing stats.

The report then shows:

- **Vertical displacement.** Hip and shoulder rise over time (mm when a scale is known), which shows bouncing and rocking.
- **Back roundness map.** Time across, position along the back (hips → shoulders) up. Amber and red mark where and when the back rounds; teal marks arching.
- **Average back shape.** One curve per pedal stroke, coloured by verdict, so a back that tires and rounds late in the clip stands out.
- **Posture checklist and score.** Back shape (double weight), torso angle, shoulder angle, elbow bend and pelvis stability (hip rock ≤ 10 mm), each graded In range, Close or Adjust.
- **Plan items.** A rounded back adds an adjustment to the plan. If the reach is also short, that's a sign you're cramped and folding, so it suggests a longer stem. Otherwise it suggests a shorter reach or higher bars.

### Analysis video

![Analysis video frame](assets/screenshots/analysis-video.jpg)

**Export video** on any video fit (or `--video_out` on the command line) renders the clip side by side with a live panel, in the style of a lifting-form breakdown. The panel uses a shared time axis, so the displacement traces, roundness map and back shapes grow with the video. The verdict under them follows the current pedal stroke. Black letterbox bars are cropped automatically. The render is H.264 (via `imageio-ffmpeg`) so it plays on phones and in messaging apps. It's cached next to the fit after the first export.

Back roundness needs the MediaPipe engine (RTMPose has no segmentation). Baggy clothing can add a little curve, so ride in a fitted jersey.

## Front-view analysis

A professional fit always adds a view from in front of (or behind) the rider, because a side view can't see how the knees track toward the top tube, whether the pelvis rocks or sits lower on one side, or how the upper body sways. In step 3 of a new fit, choose **Front view** (form field `view=front`; `side` is the default). The analysis lives in [`src/frontal.py`](src/frontal.py) and uses the same pose engines.

### Filming guide

| Do | Why |
| --- | --- |
| Put the camera on the rider's centre line, directly in front of (or behind) the bike, lined up with the top tube | Left and right legs are then mirror images, so they can be compared |
| 2–3 m away, lens at knee to hip height; landscape or portrait both work | Hips, both knees and both feet stay in frame |
| Keep the camera level | A tilted camera reads as a tilted pelvis (OpenVelo warns when hips and shoulders tilt the same way) |
| Shorts or tight leggings, bright even light, 20–30 s on a trainer | The tracker needs to see the knees through the whole stroke |
| Film from the front for knee tracking, from behind for the pelvis | A rear view shows pelvic drop and side-to-side shift best |
| Enter your height | Converts distances to millimetres (otherwise they are % of hip width) |

The live camera check switches its checks for a front view (camera square to the rider, both knees and feet in frame, knees rising and falling in turn).

### Method

1. **Leg identity.** Pose models label limbs anatomically. The clip-wide majority of the model's own hip labels decides whether the camera is in front (the rider's left hip is on the image right) or behind. After that, any frame where a left/right pair is in the wrong image order is swapped back: the legs can't cross each other in a frontal view. Each knee is labelled L/R on the video overlay so you can check.
2. **Cleaning.** The side view's cleaning steps: confidence gate, Hampel filter, gap fill up to 0.2 s, light Savitzky–Golay smoothing.
3. **Pedalling phase without a crank circle.** For each leg, the Hilbert phase of knee height (after removing slow drift) gives a phase that advances once per stroke. Knee height is then fitted against that phase and the curve's highest point is moved to 0°, so **0° = top dead centre (knee highest)** and 180° = bottom. Cadence and stroke counts come from the unwrapped phase, and a check confirms the two legs run about 180° apart.
4. **Knee offset from the hip–ankle line.** In every frame, the horizontal distance from the knee to the straight line from hip to ankle, at the knee's height. The sign is **+ inward (toward the top tube)** and − outward. Measuring from this line cancels upper-body sway and a camera that is slightly off-centre.
5. **Harmonic models.** As in the side view, every signal is fitted over phase with a 4-harmonic Fourier series (Huber IRLS), so frame noise isn't counted as movement. The 95% range on knee travel comes from a bootstrap over whole strokes.
6. **Scale.** With rider height, shank (knee–ankle) length is 0.246 × height (Winter, 2009). The shank's 95th-percentile image length serves as its unforeshortened length. Without a height, distances are reported as % of the hip-keypoint width. Millimetre values are approximate (perspective, keypoint placement).

### Metrics

| Metric | Definition | Grading |
| --- | --- | --- |
| **Left − right knee travel** and in/out differences at TDC, 3 o'clock and BDC | Difference between the legs' fitted values | Reported when ≥ 10 mm. Informational; the report leads with these |
| Knee lateral travel (per leg) | Peak-to-peak of the fitted knee offset over the stroke | **Not graded**: 2–8 cm is the natural range between riders |
| Knee path shape (per leg) | Offset at TDC, 90° and BDC; peak inward drift in the power phase (30–150°); knee over the foot (toe, else ankle) at 90° | Informational; inward drift ≥ 10 mm in the power phase is noted |
| Knee trace | Fitted knee x/y over the stroke, seen from the front (rider's left on the right) | Chart and PDF panel |
| Pelvic rock | Peak-to-peak of the hip-line angle over the stroke | **Worth a look above 5°** |
| Pelvic tilt | Mean hip-line angle (+ = left hip lower), and mean height difference | Noted at ≥ 5 mm (≥ 2° without a height). Informational, with "see a fitter" |
| Lateral sway | Peak-to-peak of hip and shoulder midpoint x over the stroke | Informational |
| Foot stability | Peak-to-peak of ankle (and toe) x; ankle spacing | Informational |

Findings use plain language, such as "Right knee tracks 13 mm further in than the left at the bottom of the stroke: check cleat rotation and position, stance width and insoles…". Advice stays cautious: off-the-shelf 1–4° cleat wedges are largely untested, so the report suggests a fitter for any wedge assessment. There is no fit score for a front view. Compare it with your own earlier front-view fits instead; the compare view only pairs front fits with front fits.

### Evidence behind the thresholds

- **Knee travel, 2–8 cm.** Ruby P, Hull ML, Hawkins D (1992). Three-dimensional knee joint loading during seated cycling. *J Biomech* 25(1):41–53. Summarised in FitzGibbon S, Vicenzino B, Sisto SA (2016). Intervention at the foot-shoe-pedal interface in competitive cyclists. *Int J Sports Phys Ther* 11(4):637–650 ([PMC4970853](https://pmc.ncbi.nlm.nih.gov/articles/PMC4970853)). This is variation between riders, not a clinical limit, so it isn't graded.
- **Wedges change the knee path by about 10 mm, and only at extreme angles.** Sanderson et al., reviewed in FitzGibbon et al. (2016): only 10° wedges changed frontal knee motion (about 10 mm), and the 1–4° wedges common in fitting are largely untested. This sets the 10 mm note threshold for left/right differences and the cautious wording.
- **Medial knee in the power phase.** Bailey MP, Maillardet FJ, Messenger N (2003). Kinematics of cycling in relation to anterior knee pain and patellar tendinitis. *J Sports Sci* 21(8):649–657: riders with a knee-pain history showed more medial knee position during extension. Bini RR and Hume PA (2014) found no kinematic difference between riders with and without knee pain, so this stays informational.
- **Pelvic roll of a few degrees.** Sauer JL, Potter JJ, Weisshaar CL, Ploeg HL, Thelen DG (2007). Influence of gender, power, and hand position on pelvic motion during seated cycling. *Med Sci Sports Exerc* 39(12):2204–2211. The 5° peak-to-peak "worth a look" limit is a conservative heuristic based on this, not a published cut-off (only the abstract was checked).
- **Sideways pelvic shift.** Rodseth J, Stewart A (2017), *S Afr J Sports Med* ([link](https://journals.assaf.org.za/index.php/sajsm/article/view/4239)).
- **Stance width.** Disley BX, Li FX (2012). The effect of Q factor on gross mechanical efficiency and muscular activation in cycling. *Scand J Med Sci Sports* ([PubMed 22612455](https://pubmed.ncbi.nlm.nih.gov/22612455/)): 19.4% efficiency at 90–120 mm vs about 19.1% at 150–180 mm. Ankle spacing is shown only as context.
- **Leg-length differences.** There is no peer-reviewed shim threshold. Fitter convention is to check cleats and saddle first, confirm a structural difference clinically, and shim only above about 5–6 mm, often half the difference ([BikeRadar](https://www.bikeradar.com/advice/fitness-and-training/how-to-deal-with-different-length-legs)). OpenVelo only says "see a fitter".

### Front-view limitations

- These are **2D estimates**. The knee also moves toward the camera, so its image size changes by a few percent over the stroke, and hip keypoints sit on clothing, not on the hip joints.
- From behind, some pose engines confuse left and right. Check the L/R labels on the video overlay.
- No front-view sample clip is bundled. The method is validated on synthetic riders (`tests/test_frontal.py`), with known offsets recovered within 3 mm.
- The analysis-video export and saddle simulator are side-view only. The PDF report has a front-view layout.

## Riding-style target ranges

| Metric | Endurance road | Race road | Triathlon / TT | Gravel / MTB |
| :--- | :---: | :---: | :---: | :---: |
| Knee extension (max) | 140–150° | 140–150° | 140–150° | 138–148° |
| Knee bend (min) | 65–80° | 65–80° | 65–80° | 65–80° |
| Hip angle (min) | 50–65° | 45–55° | 40–55° | 55–70° |
| Torso vs horizontal | 45–55° | 35–45° | 10–28° | 45–60° |
| Shoulder | 80–95° | 85–100° | 80–100° | 75–90° |
| Elbow | 150–165° | 150–165° | 85–115° | 140–160° |

A hard effort while filming adds 3° to both ends of the knee-extension range.

## Limitations

- These are **2D side-view estimates**, not a medical assessment. Comfort and pain-free riding come first. Accuracy against 3D motion capture is roughly ±3–5°.
- The two pose engines place joints slightly differently (RTMPose's knee extension can read several degrees lower than MediaPipe's on the same clip). Compare fits made with the same engine; the compare view warns when they differ.
- Sticker calibration mode measures the leg from skin stickers: better than markerless pose, but the hip sticker slides with the skin and it is still 2D (see [Sticker calibration mode](#sticker-calibration-mode)).
- Millimetre values are estimates that depend on the height or inseam you enter. The crank simulator is a 2D geometric model and ignores how you'd adapt your pedalling.

## Command line

```bash
python src/analyze_video.py -i assets/examples/videos/tes2.mp4 -p tri_tt --rider_height 170 -op output/fit.pdf
python src/analyze_video.py -i assets/examples/videos/tes2.mp4 -p tri_tt --inseam 80 --saddle_height 700 -op output/fit.pdf
python src/analyze_video.py -i assets/examples/videos/tes2.mp4 -p tri_tt --effort hard -op output/fit-hard.pdf
python src/analyze_video.py -i my_ride_with_stickers.mp4 -p road_endurance --markers green -op output/fit-stickers.pdf
python src/analyze_video.py -i assets/examples/videos/tes1.mp4 -p tri_tt -op output/tes1.pdf -ov output/tes1.mp4
python src/analyze_image.py -i assets/examples/images/1.jpg -p road_endurance -op output/photo.pdf
python scripts/build_demo.py      # rebuild the bundled sample report
python -m pytest -q               # run the test suite
```

## Project layout

```
app.py                      Launches the studio (FastAPI + Uvicorn)
src/
  kinematics.py             Leg tracking, crank angle, Fourier models, bootstrap CIs
  frontal.py                Front/rear-view analysis: knee paths, symmetry, pelvis, sway
  posture.py                Back contour from the silhouette, roundness, posture checks
  extended.py               More measurements: ankle, heel drop, neck, wrist, smoothness, drift
  cleat.py                  Cleat fore-aft: pedal-spindle search from the foot landmarks

  markers.py                Sticker calibration mode: colour dots on bony landmarks, tracking, marker angles
  video_export.py           Side-by-side analysis video (ride + live posture panel)
  engine.py                 Video/photo analysis pipeline and scoring
  pose_backends.py          MediaPipe and RTMPose adapters
  fit_profiles.py           Target ranges, personalisation (flexibility, pain, effort), recommendations
  flexibility.py            Measured flexibility tests: knee extension and toe touch from a photo, Schober, precedence
  asymmetry.py              Left vs right comparison of two side-view fits
  bike_fit.py               Inseam & bike measurements: saddle-height formulas, absolute targets, crank simulator
  report.py · coach.py      PDF report and plain-language coach notes
  web/app.py                REST API: background jobs, saved fits, media, PDF
  web/static/               The studio UI (HTML, CSS, ES modules; no build step)
assets/demo/                Pre-computed sample fit shown on first launch
assets/examples/            Sample videos (incl. two portrait TT-bike clips, tes1/tes2) and photos
scripts/build_demo.py       Regenerates assets/demo
tests/                      Unit tests for the maths, scoring and reports
```

Saved fits live in `output/sessions/` (git-ignored).

## Ultralytics YOLO pose engine (optional)

OpenVelo can use [Ultralytics YOLO pose](https://github.com/ultralytics/ultralytics) as an alternative engine. Install it with `pip install ultralytics`, then pick **Ultralytics YOLO** in the studio or run `python -m src.analyze_video -i your_ride.mp4 -b yolo-pose`. Thanks to the [Ultralytics](https://www.ultralytics.com) team for the open-source models.

### How to use it

1. Install the package in your OpenVelo environment:

   ```bash
   pip install ultralytics
   ```

2. Pick the engine, either in the studio or on the command line.

   - **Studio:** run `python app.py`, then in step 3 of a new fit choose **Ultralytics YOLO** in the engine selector. It only appears once `ultralytics` is installed.
   - **Command line:**

     ```bash
     python -m src.analyze_video -i your_ride.mp4 -b yolo-pose
     python -m src.analyze_image -i your_photo.jpg -b yolo-pose
     ```

3. The first run downloads the default weights (`yolo11m-pose.pt`). To use another model, or your own, set it first:

   ```bash
   export OPENVELO_YOLO_MODEL=yolo11x-pose.pt   # larger and more accurate; or a path to custom weights
   ```

If `ultralytics` is not installed, OpenVelo falls back to MediaPipe automatically.

It uses COCO-17 keypoints, which have no heel or toe, so the foot is estimated from the shank and ankle/foot-angle readings are approximate. Set `OPENVELO_YOLO_MODEL` to your own weights (a 26-keypoint Halpe model gives real feet).

**License note:** Ultralytics is licensed separately under [AGPL-3.0](https://github.com/ultralytics/ultralytics/blob/main/LICENSE), with an [enterprise license](https://www.ultralytics.com/license) available. OpenVelo does not bundle it; it is an optional install, and you are responsible for complying with its license if you use it.

## License

MIT, see [LICENSE](LICENSE). Created with love for the passion of triathlon by **Pruthvi**.
