# Experiment plan

Agreed in the team discussion of 2026-11-24 (see docs/discussion_log.md).
Deadline: 2026-11-29. Status of each item is tracked at the bottom.

## Goal

Measure how much monocular building-height models lose when moved to a city
they were not trained on, under ONE protocol, which is what the survey says
the field lacks (gaps G1, G3, G7; thesis: comparable cross-city evaluation
matters more than another architecture).

Concretely, on DFC2023 Track 2 (one label process, 11 cities):
- gamma per model and target city: RMSE(source to target) / RMSE(target to target)
- rho for few-shot adaptation: (RMSE(S to T) - RMSE(adapted)) / (RMSE(S to T) - RMSE(T to T))
- error and signed bias by true-height band, before and after the city change

## Where the design comes from

- HeightCLIP (Zhang et al., JAG 2026, docs not in repo): retrained 13 models
  under one protocol on Vaihingen, Potsdam and DFC2019, in-domain only.
  Foundation models (Depth Anything V2, Metric3D V2, ZoeDepth) came within
  0.16 m of the best height network. We take its QUESTION: does that parity
  survive a change of city? We take its model families and its Depth
  Anything V2 setup (Base, fine-tuned). We do not compare to its numbers.
- THE Benchmark (Xiong et al., TGRS 2023, survey ref. [4]): synthetic GTAH pretraining,
  zero-shot and 1%/5% few-shot on five real targets. We take its
  zero-shot plus few-shot PROTOCOL, but with fixed tile counts and repeated
  random draws, because 1% of a DFC2023 city is about one tile.
- Our added value over both: real-to-real city change with one label
  process, in-domain reference so gamma and rho exist, height-band errors
  with signed bias, M1 vs M2 vs foundation model under one protocol,
  repeated draws with spread, released split files.

## Data

DFC2023 Track 2, public training release: 1773 tiles of 512 x 512 at 0.5 m,
11 cities, city in each filename (`SENSOR_City_lat_lon.tif`). RGB input
only (SAR is not used). Labels: nDSM in metres (`dsm/`). Building outlines
(COCO json) give the building-pixel mask. Details and per-city statistics:
docs/dfc2023_metadata_check.md.

Known label issues to state in the report: label content outside building
outlines differs by city (13 to 42% of pixels above 3 m); Brasilia and New
Delhi mix two sensors (Gaofen-2 0.8 m, SuperView-1 0.5 m); New Delhi max
183 m may be a stereo artefact; Rio has forested hills (high ground error).

## Split (fixed once, saved as files in configs/splits/)

- Target cities (held out from source training): NewYork (tall), Barcelona,
  Rio (mid to tall), SanDiego, Brasilia (low-rise).
- Source cities: Berlin, Copenhagen, Portsmouth, NewDelhi, Sydney, SaoLuis.
- Each target city is split by area into a local-train half and a test half,
  with a buffer of at least one tile (256 m) between halves (tile centres
  from the filename lat/lon). Every result for a target city is scored on
  the SAME test half.
- Source training logs a small validation subset of source tiles for
  monitoring only. There is no early stopping: every run uses a fixed step
  budget and the last checkpoint is the one scored (src/train.py). No target
  tiles are used for model selection.

## Models (all trained by us with the same recipe unless noted)

| Code | Model | Survey class | Notes |
|---|---|---|---|
| UNET | U-Net, ImageNet-pretrained encoder (segmentation_models_pytorch) | M1 | Main baseline |
| BINS | Same U-Net, AdaBins-style head (K bins, expected value) | M2 | HeightCLIP minus CLIP. Bin range must cover target heights; report share of target pixels outside the learned range |
| DAV2 | Depth Anything V2 Base, fine-tuned | T1 | As set up in HeightCLIP |
| RS3D | RS3DAda (SynRS3D), released weights, zero-shot only | T2+T3 | Already run on all tiles; re-score on the test halves |

Training recipe (same for UNET, BINS, DAV2): fp16 mixed precision (the GPU
has no fast bf16 or TF32), AdamW, fixed step budget (last checkpoint scored), L1 or scale-invariant
loss on raw heights (no log: nDSM is mostly zero). At least 2 seeds for
source models.

## Experiments

E1. In-domain reference. Train each model on a target city's local-train
half, test on its test half. Gives RMSE(T to T).

E2. Direct transfer (zero-shot). Train on source cities, test on every
target test half with no target data. Gives RMSE(S to T) and gamma. RS3D is
also scored here (synthetic direct transfer).

E3. Few-shot recovery. Fine-tune the E2 source model on 10 and 25 tiles of
a target's local-train half, 3 random draws each, test on the test half.
Gives rho as mean and spread. Scope to keep it affordable: UNET and DAV2,
targets NewYork, Barcelona, SanDiego (about 36 short runs).

E4. Tall-building analysis (free once E1 to E3 exist). RMSE, MAE and signed
bias per true-height band (0-3, 3-10, 10-30, above 30 m), all pixels and
building pixels, before and after transfer.

## Reporting (survey checklist, Table XIII)

For every number: training and test cities, buffer, target data used
(none / unlabelled / labelled, never ranked together), sensor and GSD,
metric formula, mask and aggregation (pooled over pixels), pixel vs
building-pixel vs per-building kept separate, seeds and spread. Release
split files and the evaluator (src/eval/height_metrics.py).

## Order and minimum viable result

1. Split files + UNET for E1 and E2 (first gamma).
2. DAV2, then BINS.
3. E3 few-shot.
4. E4 throughout.

If time runs out: E1 + E2 + E4 with UNET, DAV2 and RS3D is enough.

Rough GPU cost on the RTX 4000: E1+E2 about 18 runs (UNET tens of minutes
each, DAV2 a few times longer), E3 short runs of minutes. About 1 to 1.5
days of GPU time in total.

## Optional stretch (only after the above)

LLM weight editing of the output head (analogue of experiment 4 in
rikiyat.github.io/blog/weight-space-programming), with a gradient-recalibration
control under the same information. Goal changed on 2026-11-28 from tall
buildings to the same goal as E3 (lowest overall error); bands analysed
afterwards. Counts as target-label adaptation (the 10 E3 tiles). Full design
in docs/llm_edit_plan.md.

## Status

| Item | Status |
|---|---|
| DFC2023 per-city metadata check | Done (docs/dfc2023_metadata_check.md) |
| RS3D zero-shot on all 1773 tiles | Done (results/rs3dada_zero_shot/) |
| GPU server set up | Done (docs/gpu_server.md) |
| Split files | Done (configs/splits/, src/data/make_splits.py) |
| UNET / BINS / DAV2 training code | Done (src/train.py, src/models/dav2.py, src/models/bins.py) |
| E1 / E2 | UNET, DAV2 and BINS done, 2 seeds each (results/e1e2/summary.md); RS3D re-scored on test halves |
| DA3 (extra) | E1/E2 2 seeds and E3 done (results/e1e2, results/e3) |
| Report | Draft in report/main.tex |
| E3 | UNET and DAV2 done, 3 targets x n 10/25 x 3 draws, rho in results/e3/summary.md |
| E4 | UNET, DAV2, BINS and RS3D bands, BINS out-of-range share, in results/e1e2/summary.md |
| LLM edit (stretch) | Done: glm-5.3, NewYork and Barcelona, 36 runs, ceiling and baselines (results/llm_edit/summary.md, notebook 03 section 8) |
