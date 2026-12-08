# Bike-fit depth: research notes and gap analysis

Background research for OpenVelo's roadmap (December 2026). Angles use OpenVelo's convention (180° = straight leg), so 30–40° of knee *flexion* = 140–150° here. "Convention" marks fitter practice or press sources rather than peer-reviewed research. Some sources were read only as abstracts or search excerpts: Fintelman, Reynolds 2025, Rodseth & Stewart, Disley & Li, Van Sickle & Hull, García-López, Gajdosik & Lusin 1983, Olivencia 2020, Hansberger 2019, Yıldırım 2018, and all press articles. The 20° AKE convention (Feland 2001; Hamid 2013) and the Macrae & Wright 1969 marks came from secondary sources (search excerpts; Taheri 2024 for the Schober 5 cm convention). For Holliday & Swart 2021, the flexibility protocols were read in the article's supplementary appendix.

## What professional fits include

- **Retül:** 3D tracking of 8 points per side, including knee lateral travel, plus bike measurement. Its ranges became discipline-specific between 2019 and 2026, and riders moved from sitting behind the pedals to over them ([Cyclingnews](https://www.cyclingnews.com/cycling-tech-components/the-past-present-and-future-of-bike-fit-how-the-guidance-has-changed-and-how-a-treadmill-could-revolutionise-our-sport/)).
- **Specialized Body Geometry:** about 90 minutes. An 18-step physical assessment (flexibility, sit-bone width, arch, varus/valgus wedges), then a 15-step ride analysis ([BikeRadar](https://www.bikeradar.com/features/the-science-behind-specialized-body-geometry-2/)).
- **GebioMized:** saddle and foot pressure mapping ([Bikerumor](https://bikerumor.com/2020/02/06/review-pressure-map-saddle-fitting-to-join-the-gebiomized-secret-saddle-club/)).
- **MyVeloFit:** mobility videos plus angles at 3 crank positions.
- **idmatch:** 3D capture ([PMID 40910034](https://pubmed.ncbi.nlm.nih.gov/40910034/)).

## Gaps and evidence

| Gap | Evidence / target | Feasibility | Status |
|---|---|---|---|
| Effort-dependent knee targets | Knee at BDC: 33–43° flexion at low effort, 30–40° at high effort ([Swart & Holliday 2019](https://pubmed.ncbi.nlm.nih.gov/31834181/)). BDC reads about 3° more flexed than max extension ([Millour 2019](https://pubmed.ncbi.nlm.nih.gov/32022807/)). Higher effort adds 6–9% knee extension and 39% more elbow flexion ([Holliday 2023](https://pubmed.ncbi.nlm.nih.gov/31475880/)) | High | Implemented: effort input (easy / steady / hard). Hard raises the knee-extension target to 143–153° (derived from the two papers, labelled as such). Knee at BDC shown as ungraded context |
| Front-view knee tracking | Knee centre lateral travel is 2–8 cm across cyclists. No clinical threshold ([FitzGibbon 2016](https://pmc.ncbi.nlm.nih.gov/articles/PMC4970853)) | Medium (front clip) | Implemented: front-view mode |
| Left/right asymmetry | Dominant leg produces 11–21% more force ([Bini & Hume 2015](https://pubmed.ncbi.nlm.nih.gov/26470634/)). No kinematic norm | High (film both sides) | Implemented: Left vs right in Compare, with a heuristic "Different" flag |
| Lateral pelvic shift | Studied as a pain factor ([Rodseth & Stewart 2017](https://journals.assaf.org.za/index.php/sajsm/article/view/4239)). Rear view preferred | Medium | Partly: front/rear mode |
| Cleat fore-aft | Ball of foot is the tradition. A cleat further back cut oxygen use 2.4% at 60% effort ([Paton 2009](https://pubmed.ncbi.nlm.nih.gov/20029102/)) | Medium (foot landmarks are noisy) | Implemented: pedal-spindle search (`src/cleat.py`). It looks for the shoe point that traces the truest crank circle, with a stroke-bootstrap and camera-angle 95% range and strict heuristic gates. It is informational, never graded. When accepted, "knee vs pedal spindle" uses the found spindle. All four bundled clips are rejected (foot keypoints too noisy) |
| Crank length | Optimum about 20% of leg length or 41% of tibia length; 170 mm costs little (Martin & Spirduso 2001). Small reductions lower hip/knee flexion with no power loss ([Reynolds 2025](https://repository.derby.ac.uk/item/qy8v2/the-impact-of-minor-crank-length-adjustments-on-lower-body-cycling-kinematics)) | High | Implemented: rider/bike inputs, crank simulator |
| Measured flexibility | Knee-extension-angle and modified Schober tests predict saddle height; hamstring flexibility predicts bar drop ([Holliday & Swart 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC9219349); their appendix protocol: passive KEA at 90° hip, "within 10° of full extension" as the benchmark; fingertip-to-floor on a 20 cm box; Schober marks 5 cm below and 10 cm above the lumbosacral joint). AKE protocol: [Gajdosik & Lusin 1983](https://pubmed.ncbi.nlm.nih.gov/6867117/). 20° active cut-off is convention; [Yıldırım 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC6158462/) measured 33.0°/23.4° (m/f). AKE MDC95 about 12° ([Olivencia 2020](https://pubmed.ncbi.nlm.nih.gov/33110697/)). The Schober 5 cm cut-off has many false positives ([Taheri 2024](https://doi.org/10.1038/s41598-024-54787-2)) | Medium (single photo of the test) | Implemented: photo tests (active knee extension, toe touch) plus typed-in modified Schober. Measured beats self-report; knee extension > toe touch; Schober < 5 cm only moves toward limited. Toe-touch bands are heuristic; 10° "flexible" is derived from a passive benchmark. Not yet checked on real test photos |
| Inseam formulas | 106–109% of inseam doesn't guarantee 30–40° flexion; regression suggests 108.6–110.4% ([Ferrer-Roca 2012](https://pubmed.ncbi.nlm.nih.gov/22190163/)). 109% fell outside 25–35° for 73% of riders ([Peveler 2011](https://lida.sport-iat.de/twm/Record/4022865?lng=en)). Methods "not well established" ([Bini 2011](https://pubmed.ncbi.nlm.nih.gov/21615188/)) | High | Implemented: range check and absolute saddle target |
| Fatigue drift | Kinematics change by the end of a test to exhaustion ([Bini 2010](https://pubmed.ncbi.nlm.nih.gov/19028111/)). Fit should account for fatigue and effort ([Holliday & Swart 2022](https://pubmed.ncbi.nlm.nih.gov/34798992/)) | High | Implemented: consistency drift |
| Stance width | Efficiency 19.38% at 90–120 mm vs about 19.05–19.09% at 150–180 mm ([Disley & Li](https://pubmed.ncbi.nlm.nih.gov/22612455/)) | Low–medium | Informational |
| Pressure mapping, sit bones, arch/varus wedges | Commercial 1–4° wedges are untested; only 10° wedges show effects (FitzGibbon) | Needs hardware | Out of scope |
| Ankle at BDC | 90–100° at BDC, 20–30° range (convention). Ankle is MediaPipe's least accurate joint ([Bini 2023](https://link.springer.com/article/10.1007/s11332-023-01075-7)) | Medium | Implemented: informational (More measurements) |

## Corrections to current methods

- **Knee extension 140–150°:** matches 30–40° flexion at max extension (Ferrer-Roca 2012). Valid for low-to-moderate effort.
- **Knee bend 65–80°:** convention only. Retül quotes 110° ±3 flexion ([BikeRadar 2010](https://www.bikeradar.com/gear/category/tools/cycling-tools/fitting-systems/product/review-retul-fit-system-42715/)).
- **KOPS:** has no biomechanical basis ([Bontrager](https://www.sheldonbrown.com/kops.html)); Holliday & Swart 2021 class it as anecdotal. OpenVelo measures from the knee joint centre to the estimated ball of the foot, not the tibial tuberosity plumb line. Done: relabelled "Knee vs pedal spindle at 3 o'clock (reference only)" in the studio, PDF and CLI, never graded or used for advice. Saddle and bar fore-aft changes alter muscle activity and saddle pressure ([McDonald 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC9219297)).
- **Hip, shoulder and torso ranges; flexibility (+5°/−3°) and pain (+3°) shifts:** no research source found. The direction is supported by Holliday & Swart 2021. For TT, the best torso angle depends on speed: aero losses outweigh power losses above about 46 km/h ([Fintelman](https://research.birmingham.ac.uk/en/publications/optimal-cycling-time-trial-position-models-aerodynamics-versus-po)).
- **Elbow 150–165°:** consistent with a static 19° ±8 of flexion (Holliday & Swart 2021).
- **Hip rock 10/15 mm:** no evidence found. These are heuristic thresholds.
- **Back roundness bands:** self-calibrated. The direction is supported by Muyor's review ([PMID 35440291](https://pubmed.ncbi.nlm.nih.gov/35440291/)).
- **2D vs 3D:**
  - Knee angles differ by about 2° ([Fonda 2014](https://pubmed.ncbi.nlm.nih.gov/24499342/)).
  - MediaPipe vs markers: about 3–9° typical error across hip, knee and ankle together (Bini 2023).
  - 2D still detects small saddle-height changes ([García-López 2017](https://commons.nmu.edu/isbs/vol35/iss1/125)).
  - Static vs dynamic differ by less than 1.4° at 3 o'clock ([Bini & Hume 2016](https://openrepository.aut.ac.nz/items/9fba7a89-48d4-43cd-8515-9925d3aefd63)).
  - The ± ranges OpenVelo reports are precision. Accuracy against 3D is roughly ±3–5°. Done: a note on the Measurements card and in the PDF (`accuracy_deg` in each result); it never changes a status.
  - Done: sticker calibration mode. Optional fluorescent stickers on the greater trochanter, lateral femoral epicondyle and lateral malleolus (plus optional acromion, lateral elbow, 5th metatarsal head). When the three leg stickers are found in at least 80% of frames and their model is sound, knee extension, knee bend and the closed hip come from the stickers; the sticker − markerless offset is reported per rider. It removes the pose model's joint-finding error, not 2D perspective, and the trochanter sticker has large skin-motion artefact.

## Implementation status (December 2026)

Implemented on `feat/deeper-fit`:

- Front-view mode (knee tracking, pelvis, sway).
- Extended measurements: ankle and heel drop, neck, wrist, cadence variation, crank-speed swing, consistency drift.
- Rider and bike inputs: inseam formulas, absolute saddle target, crank-length simulator.
- Effort-aware knee targets, with knee angle at BDC as context.
- Precision vs accuracy note.
- KOPS relabelled as reference only.
- Left vs right comparison of two side-view fits.
- Cleat fore-aft: a pedal-spindle search from the foot landmarks (informational; `biomech.cleat`).
- Measured flexibility: active knee extension and toe-touch photo tests, typed-in modified Schober test, precedence over self-report (`src/flexibility.py`, `POST /api/flexibility`).
- Sticker calibration mode: coloured dots on bony landmarks, detected, tracked and modelled through the pedal stroke; used for the knee and hip when coverage and fit allow, with the per-rider marker vs markerless offset (README "Sticker calibration mode").

Still open:

- A millimetre scale from stickers of known size (sticker mode currently uses stickers for angles only).
- Pressure mapping, sit-bone width and arch/varus wedges stay out of scope (they need hardware).
