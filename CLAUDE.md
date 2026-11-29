# Project context

## Who and what

MSc Machine Learning student, American University of Sharjah.
This repo is the course project for Advanced Computer Vision (Fall 2026),
built on a survey paper written with two teammates.

Project deadline: Nov 29, 2026.

The survey PDF lives in `docs/` and should be read before doing anything
substantive. Everything below is a summary of it.

## The survey it builds on

Title: Cross-City Generalization and Transfer Learning for Building-Height
Estimation from Optical Remote-Sensing Imagery: A Survey

It reviews 58 core papers (available by November 2026) on predicting
building height from a single optical satellite or aerial image, and asks
how much the literature actually knows about moving a model to a city it
was not trained on.

Thesis: comparable cross-city evaluation, rather than another architecture,
is the main unmet need.

Two-axis taxonomy, every paper gets one label on each axis:

Axis M, what the model outputs:
- M1 continuous dense regression, one height value per pixel (31 papers)
- M2 distribution-aware, pixels sorted into height bins, levels or ordinal
  classes, or balanced regression, built to stop the model underestimating
  rare tall buildings (15)
- M3 instance and offset, one height per building, or height derived from
  the roof-to-footprint displacement in an angled view (8)
- M4 geometric, height from a shadow or side-wall formula (4)

Axis T, where knowledge beyond in-domain labels comes from:
- T1 pretrained depth or vision-language prior (5)
- T2 synthetic-to-real (4)
- T3 unsupervised domain adaptation, unlabelled target images (2)
- T4 unlabelled or unpaired data (3)
- T5 cheaper height supervision (4)
- T0 none (40)

## Key findings the project follows from

- Only 20 of 58 papers report a held-out test (a city, dataset or
  resolution that gave no height labels to training): 17 direct transfer,
  3 adaptation with unlabelled target images, 4 with some target labels
  (rows overlap). 33 papers have no held-out test. 12 of the 18 papers with
  a transfer strategy test held-out, against 8 of the 40 without one.
- The share with a held-out test has barely moved: 33% up to 2022, 33% in
  2023-2024, 37% from 2025 on.
- The transfer gap is large where measured, but not stable across studies.
  Potsdam to Vaihingen, the only setting reused by independent groups, gives
  gamma 3.2 in Zhao et al. (2.032 m in-domain, 6.564 m transferred) and 1.72
  in Amirkolaee and Arefi (2.871 m, 4.930 m).
- Results cannot be pooled. Five source-target settings recur, but four are
  reused only by the same authors. 8 of the 20 held-out tests come from one
  research group.
- Under controlled comparisons the target city changes the error more than
  the network: on held-out GBH cities the same U-Net goes from 3.58 m (Los
  Angeles) to 10.20 m (Sao Paulo), while networks differ by at most 2.9 m
  within one city. Fine-tuned depth foundation models come within 0.16 m of
  the best height-specific network in-domain.
- Reported numbers are not comparable even within one dataset. At least six
  papers report relative error on Vaihingen, from 0.185 to 1.163.
- Gap G2: distribution-aware (M2) models have not been the primary design of
  any synthetic-transfer or UDA study. TSE-Net applies an M2 design to a
  synthetic-to-real direction, but its gains reverse in other directions, so
  the question is open: which height heads and transfer mechanisms work
  together under matched conditions.
- Gap G3: errors by height band on unseen cities are almost never reported.
  Only LRE plots errors by height range on held-out cities (two GBH cities).
  The survey asks for height-band RMSE and signed bias before and after
  transfer.

Reporting checklist from the survey (Table XIII, with Section X-B), to
follow in every experiment here:
- Training and test cities, with spatial buffers between them.
- Target images and labels used during learning. Direct transfer, adaptation
  with unlabelled target images and adaptation with target labels are
  reported separately, never ranked together.
- Sensor, GSD and reference-height source.
- Metric formula, units, mask and aggregation. Pixel, building-pixel and
  instance errors kept separate.
- In-domain, transferred and adapted results, so gamma and rho can be
  computed.
- Height-band errors (0-3, 3-10, 10-30, above 30 m), signed bias per band,
  share of target heights outside a learned bin range, and run-to-run
  variation.
- Code, weights and split files.

Two metrics defined in the survey, to be reported in any experiment here:
- gamma = RMSE(source to target) / RMSE(target to target).
  How many times worse naive transfer is than training locally.
- rho = (RMSE(source to target) - RMSE(adapted))
        / (RMSE(source to target) - RMSE(target to target)).
  The fraction of the available gap an adaptation method closes.

## Start here (for a new session)

Read these before doing anything substantive:
- docs/experiment_plan.md: the agreed experiments (split, models, E1 to E4,
  reporting rules, order, status table). The single source of truth for
  what to build next.
- docs/gpu_server.md: how to reach and use the GPU server (VPN, `ssh gpu`,
  conda env `height`, data and code on the server, remote Jupyter kernel,
  screen for long runs, fp16 only).
- docs/discussion_log.md: team discussion points with one-line verdicts.
- docs/dfc2023_metadata_check.md: DFC2023 facts and per-city statistics.
- docs/datasets.md: other datasets considered.
- docs/survey.pdf: the final survey (21 pages).

## Repo layout

- src/data/dfc2023.py: list tiles by city, load RGB and nDSM, building mask.
- src/eval/height_metrics.py: additive per-tile error sums, RMSE / MAE /
  bias by true-height band, all pixels and building pixels.
- src/eval/zero_shot_rs3dada.py: RS3DAda zero-shot on all tiles.
- src/models/rs3dada/: RS3DAda model copied from SynRS3D (MIT), loader.
- scripts/gpu_check.py, notebooks/00_gpu_check.ipynb: GPU check.
- notebooks/01: a training sample; notebooks/02: RS3DAda results viewer.
- results/: committed small result tables. data/ is gitignored (raw data,
  weights in data/weights/, saved predictions in data/preds/).
- configs/: split files and run configs go here (configs/splits/ planned).
- Local Python: .venv (uv); Jupyter kernel "Python (cross-city-height)".
- protocol_s/: Protocol S (Berlin source, sealed New York and San Diego
  tests) as shared from Colab: notebooks with outputs, Phase A scripts,
  frozen splits and few-shot lists, protocol notes, CHECKSUMS.csv. Not
  runnable here (needs the team Drive); never rerun its final evaluation.

## Results so far

- RS3DAda zero-shot (direct transfer, no DFC2023 labels), all 1773 tiles:
  pixel RMSE 8.45 m, building-pixel RMSE 13.21 m, building bias -7.30 m.
  Error follows city height: SanDiego 2.99 m, Brasilia 3.11 m, NewYork
  16.35 m; above 30 m the RMSE is about 30 m in every city. Model finds
  buildings but compresses heights (regression to the mean).

- UNET E1 / E2 on the target test halves (results/e1e2/summary.md, 2 seeds
  each, ResNet-34 U-Net, L1, 5000 steps). Pixel RMSE E1 / E2 / gamma:
  NewYork 14.72 / 22.99 / 1.56, Barcelona 8.41 / 11.08 / 1.32,
  Rio 10.66 / 9.48 / 0.89, SanDiego 1.97 / 2.42 / 1.23,
  Brasilia 1.53 / 3.88 / 2.54. RS3DAda on the same halves: 17.15, 12.79,
  8.50, 2.58, 3.30. Caveats: the NewYork E2 model predicts about 0 m
  everywhere (low-contrast imagery), so its gamma understates the failure;
  Rio gamma < 1 because its two halves differ and 36 local tiles are few.
  Gamma is clearly above 1 in 4 of 5 cities, so the direction holds.

- DAV2 E1 / E2 (Depth Anything V2 Base fine-tuned, same recipe, 2 seeds).
  Pixel RMSE E1 / E2 / gamma: NewYork 13.16 / 18.10 / 1.38, Barcelona
  6.67 / 8.55 / 1.28, Rio 7.85 / 7.61 / 0.97, SanDiego 1.92 / 2.09 / 1.09,
  Brasilia 1.42 / 1.90 / 1.34. Better than UNET everywhere, smaller gamma in
  4 of 5 cities, no NewYork collapse (RS3DAda still slightly better there).
  Above 30 m transfer still doubles the underestimate (NewYork bias -20.5 to
  -37.2 m). DAV2 has 4x UNET's parameters; capacity is not controlled.

- BINS E1 / E2 (UNET backbone, AdaBins-style 128-bin head, 2 seeds).
  Pixel RMSE E1 / E2 / gamma: NewYork 14.81 / 22.88 / 1.54, Barcelona
  8.28 / 10.33 / 1.25, Rio 11.80 / 11.20 / 0.95, SanDiego 1.95 / 2.40 / 1.23,
  Brasilia 1.58 / 5.36 / 3.40 (source seeds 4.04 and 6.68). No better than
  UNET, same NewYork collapse and same tall-building bias; under 0.07% of
  target pixels lie above the top bin, so range is not the limit. A bin head
  alone does not fix the long tail under city shift (G2); DAV2 does more.

- E3 few-shot (results/e3/summary.md): seed-0 E2 model fine-tuned on 10 or
  25 target tiles, 3 draws, 1000 steps. Pixel rho n=10 / n=25, NewYork,
  Barcelona, SanDiego: UNET 0.90/0.95, 0.42/0.61, 0.79/0.88; DAV2 0.96/1.08,
  0.89/1.02, 1.03/1.11. 10 tiles undo the NewYork UNET collapse. SanDiego
  gap is under 0.5 m, so its rho is noise. Above 30 m few-shot returns the
  bias to the in-domain level (NewYork DAV2 -18.8 m vs E1 -20.5 m), not to 0.

- DA3 (Depth Anything 3 Base, DAV2 recipe but linear output x 10 m; ReLU
  and softplus collapsed to 0 m). E1 / E2 / gamma: NewYork 14.87 / 22.42 /
  1.51, Barcelona 8.57 / 9.10 / 1.06, Rio 9.54 / 9.05 / 0.95, SanDiego
  2.15 / 2.27 / 1.06, Brasilia 1.73 / 2.61 / 1.51. Worse than DAV2 in all 10
  cells, about UNET level, nearly collapses on NewYork (mean pred 0.5 m).
  E3 rho looks high (Barcelona 2.5 to 2.9) only
  because its E1 is weak; E3 RMSE stays above DAV2 everywhere.

- LLM edit (stretch, docs/llm_edit_plan.md, results/llm_edit/summary.md,
  notebook 03 section 8): glm-5.3 rewrites the last layer (33 numbers) of
  DAV2 E2 seed 0 from the stats of the 10 E3 tiles, 3 edits per run, final
  edit tested once; 36 runs (2 cities x 3 draws x 3 tries x conditions A
  band errors / B overall only). Median final test pixel RMSE: NewYork
  A 14.75 / B 15.04 (E2 18.08, gradient fit 15.45, E3 13.36, ceiling
  14.05), Barcelona A 8.49 / B 8.85 (E2 8.67, gradient fit 7.32, E3 6.89).
  NewYork works (10 of 18 beat the gradient fit), Barcelona does not (0 of
  18). One-shot edits are mostly worse than E2 and some runs blow up (worst
  149 m), so the feedback rounds do the work. A beats B on the first edit,
  barely on the final. Even the ceiling leaves NewYork towers about 19 m
  low. Manual Claude chat runs are kept but not reported.

- Weights: the four seed-0 E2 models are public on Hugging Face as
  AmmarAlmzayek/dfc2023-crosscity-{unet,bins,dav2,da3}-e2s0 (linked in README).
- Report: submitted 2026-11-29. The LaTeX source now lives outside the repo
  (report/ is gitignored); src/eval/report_assets.py still writes its tables
  and figures to report/tables and report/figures.

## The project

Decided (2026-11-24): direction 1 as the core with a slice of direction 2,
run as the experiments in docs/experiment_plan.md.

Direction 1, leave-city-out benchmark (gaps G1, G7). DFC2023 is a
multi-city satellite collection labelled by one process (nDSMs from
satellite stereo, Gaofen-7 and WorldView, about 2 m GSD). Five papers in the
corpus use it and none makes explicit use of its city structure; Chen et al.
report Brasilia, New Delhi, Sao Luis and Rio subsets, but not as a
city-disjoint split. The public Track 2 release has 1773 labelled tiles
from 11 cities, with the city in each filename (see
docs/dfc2023_metadata_check.md). Train on some cities, test on the held-out
ones, report gamma and rho.

Direction 2, long-tail models under shift (gaps G2, G3). Cross height heads
(continuous M1 against bin-based M2) with transfer settings on the same
split, and report height-band RMSE and signed bias before and after a change
of city.

## Next steps

Follow the order in docs/experiment_plan.md and update its status table as
items finish. Split files, model code and E1/E2 for UNET,
DAV2 and BINS and E3 few-shot are done; the agreed core plan is complete,
and so is the LLM-edit stretch item. Remaining: write-up. Optional: a contrast
normalisation or colour augmentation check for the NewYork collapse, applied
to every model alike.

Decisions already made, do not reopen without new evidence:
- Compare methods under our own protocol; do not rank against numbers from
  other papers (HeightCLIP, THE Benchmark, BuildMamba).
- Training runs on the AUS lab GPU server (docs/gpu_server.md), not the Mac.
- HTC-DC Net and Depth2Elevation code are not used (old PyTorch3D
  dependency; no public code). The BINS model is our own AdaBins-style head
  and must not be called HTC-DC Net.

## Open questions

- Whether the repo is solo or shared with the two teammates.
- Two survey fixes found while reading sources (docs/discussion_log.md,
  points 5 and 7): THE Benchmark's 17.6 m Atlanta figure comes from an
  impossible MAE > RMSE row, and HeightCLIP's Vaihingen input is not RGB.

## Terms used throughout

- nDSM: normalized digital surface model. Height above the ground beneath,
  per pixel. DSM minus DTM. Mostly zeros, since most of an image is ground,
  which is why depth-borrowed metrics (Rel, delta_k, RMSE_log) need ground
  pixels masked.
- GSD: ground sample distance. How much ground one pixel covers. The corpus
  spans 5 cm to 4.75 m.
- LoD-1: level of detail 1. A building as a footprint extruded to one
  height, a box. No roof shape.
- Off-nadir: the sensor looking at an angle rather than straight down. The
  roof appears displaced from the footprint, and the displacement carries
  height information.

## Working preferences

- No em dashes or en dashes in drafted text.
- Explain technical terms rather than assuming they land.
- Keep responses concise, avoid walls of text.
- Be critical. If an approach is weaker than it looks, say so directly.
