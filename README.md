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

- **Chat-style onboarding.** A fit assistant asks a few quick questions (riding style, height, flexibility, discomfort, cranks), then three optional ones you can skip: your inseam, your current saddle height, and other bike measurements (saddle setback, bar drop, stem, reach). Answer in your own words ("5'10\"", "Ironman training", "my knees ache at the front") or tap a suggestion; it all runs offline, with no AI service. Then a camera-setup guide, and either an upload or an in-browser recording with a **live framing check** that confirms you're side-on, in frame and pedalling.
- **Measured angles with confidence.** Knee extension and bend, hip, torso, shoulder and elbow, each reported with a 95% range.
- **A ranked adjustment plan.** Saddle height is given in millimetres when your height is known. A **saddle-height simulator** lets you preview the effect of each change.
- **Your bike, in absolute numbers.** Add your inseam and current saddle height (in the onboarding chat, or later on the fit report) and the plan says "set it to 742 mm", not just "raise ~8 mm". A saddle height check compares the video's target with the classic inseam formulas (LeMond, Hamley & Thomas 109%, Ferrer-Roca), and a **crank length simulator** predicts how shorter cranks would open your knee and hip at the top of the stroke. See [Saddle height, inseam and crank length](#saddle-height-inseam-and-crank-length).
- **Interactive report.** Your video plays with the skeleton, joint angles, crank, a tracked pedal box and your back contour (green, amber or red by roundness) drawn on top. The pedal-stroke chart and the posture charts are synced to playback.
- **Back & posture charts.** Hip and shoulder vertical displacement, a back roundness map, the average back shape of every pedal stroke, and stroke timing (average, fastest, slowest). Click a chart to jump the video there. All of it is in the PDF too.
- **Analysis video export.** One click on **Export video** renders a side-by-side MP4: your ride with skeleton, back contour and pedal box, next to a live panel that fills in as you pedal (displacement, roundness map, back shape per stroke, stroke timing and a per-stroke back verdict). Ready to share or send to a coach.
- **History and comparison.** Every fit is saved, so you can compare before and after each adjustment. Export any fit as a PDF.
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
| Pedal normally for 20–30 s on a trainer, at about 85–95 rpm | Gives 20+ strokes to model |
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

The pedal spindle is approximated by the ball of the foot, $\mathbf b = \mathbf{heel} + 0.72(\mathbf{toe} - \mathbf{heel})$, which traces the crank circle. The circle $(c_x, c_y, r)$ is fitted robustly:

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
- **KOPS** is the horizontal knee-to-spindle offset at θ = 90°, read from its own harmonic model.
- **Hip rock** is the peak-to-peak of the *periodic* part of hip height (from a harmonic fit, so noise isn't counted as rocking).

### 9. Personalised targets and score

Each discipline has published dynamic-fit ranges (table below). These shift with the rider:

- **Limited flexibility:** hip and torso targets +5°. **Flexible:** −3°.
- **Lower-back pain:** hip and torso +3°.
- **Front-of-knee pain:** favour the upper end of knee extension.
- **Back-of-knee pain:** cap over-extension (−3° at the top of the range).
- **Neck, shoulder or hand pain:** shorter reach and a slightly higher front end.
- **Front-of-hip pain:** no target shift; it lets OpenVelo suggest shorter cranks (see [crank length](#saddle-height-inseam-and-crank-length)).

Each angle is graded **In range**, **Close** (within 3°) or **Adjust**. The fit score is a weighted share in range: knee extension ×3, hip ×2, shoulder ×1.5, knee bend and torso ×1, elbow ×0.5, with partial credit for "Close".

### 10. Capture quality grade

Each fit is graded Good, Fair or Poor from:

- detection rate;
- clip length;
- side-on alignment, the ratio of shoulder separation to torso length, which should be ≤ 0.35;
- model scatter, the robust SD of frames around the knee curve, which should be ≤ 3.5°;
- whether a stroke model could be built.

Poor captures get specific advice on how to re-film.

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

## Riding-style target ranges

| Metric | Endurance road | Race road | Triathlon / TT | Gravel / MTB |
| :--- | :---: | :---: | :---: | :---: |
| Knee extension (max) | 140–150° | 140–150° | 140–150° | 138–148° |
| Knee bend (min) | 65–80° | 65–80° | 65–80° | 65–80° |
| Hip angle (min) | 50–65° | 45–55° | 40–55° | 55–70° |
| Torso vs horizontal | 45–55° | 35–45° | 10–28° | 45–60° |
| Shoulder | 80–95° | 85–100° | 80–100° | 75–90° |
| Elbow | 150–165° | 150–165° | 85–115° | 140–160° |

## Limitations

- These are **2D side-view estimates**, not a medical assessment. Comfort and pain-free riding come first.
- The two pose engines place joints slightly differently (RTMPose's knee extension can read several degrees lower than MediaPipe's on the same clip). Compare fits made with the same engine; the compare view warns when they differ.
- Millimetre values are estimates that depend on the height or inseam you enter. The crank simulator is a 2D geometric model and ignores how you'd adapt your pedalling.

## Command line

```bash
python src/analyze_video.py -i assets/examples/videos/tes2.mp4 -p tri_tt --rider_height 170 -op output/fit.pdf
python src/analyze_video.py -i assets/examples/videos/tes2.mp4 -p tri_tt --inseam 80 --saddle_height 700 -op output/fit.pdf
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
  posture.py                Back contour from the silhouette, roundness, posture checks
  video_export.py           Side-by-side analysis video (ride + live posture panel)
  engine.py                 Video/photo analysis pipeline and scoring
  pose_backends.py          MediaPipe and RTMPose adapters
  fit_profiles.py           Target ranges, personalisation, recommendations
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
