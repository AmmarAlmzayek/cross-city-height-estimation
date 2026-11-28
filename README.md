# Cross-city building-height estimation on DFC2023

How much does a model that predicts building height from a single RGB
satellite image lose when it is moved to a city it was never trained on?
This repo is a leave-city-out benchmark on the IEEE GRSS Data Fusion
Contest 2023 (DFC2023) Track 2 data, built as the course project for
Advanced Computer Vision (Fall 2026, American University of Sharjah). It
follows a survey we wrote on cross-city generalisation for building-height
estimation, whose main point is that the field lacks a comparable
cross-city evaluation.

The model input is RGB only. The label is an nDSM: the height of every
pixel above the ground, in metres.

## The protocol

- **Data:** DFC2023 Track 2, 1773 tiles of 512 x 512 px at 0.5 m, 11 cities,
  one labelling process for all of them.
- **Source cities (training only):** Berlin, Copenhagen, Portsmouth, New
  Delhi, Sydney, Sao Luis.
- **Target cities:** New York, Barcelona, Rio, San Diego, Brasilia. Each is
  cut into a train half and a test half at least 256 m apart, so no test tile
  overlaps a training tile. Every score is on a target test half.
- **Split files:** `configs/splits/` (see `configs/splits/README.txt`).

| Experiment | Train on | Test on |
|---|---|---|
| E1 in-domain | the target city's train half | its test half |
| E2 direct transfer | the 6 source cities only | every target test half |
| E3 few-shot | the E2 model fine-tuned on 10 or 25 target tiles (3 random draws) | the target test half |
| E4 height bands | no training; errors of E1 to E3 split by true height (0-3, 3-10, 10-30, above 30 m) with signed bias | |

Two metrics, defined in the survey:

- **gamma** = RMSE(E2) / RMSE(E1): how many times worse transfer is than
  training locally (1 = no loss).
- **rho** = (RMSE(E2) - RMSE(E3)) / (RMSE(E2) - RMSE(E1)): the share of that
  gap a few-shot fine-tune closes (1 = full recovery).

## Models

| Code | Model | Notes |
|---|---|---|
| UNET | U-Net, ImageNet ResNet-34 encoder | continuous regression baseline |
| BINS | the same U-Net with an AdaBins-style head, 128 adaptive bins over 0-200 m | distribution-aware head |
| DAV2 | Depth Anything V2 Base, fine-tuned end to end | pretrained depth prior, 4x UNET's parameters |
| DA3 | Depth Anything 3 Base, fine-tuned end to end | newer depth prior, DAV2's size; linear output x 10 m (ReLU and softplus outputs collapsed to 0 m) |
| RS3DAda | released SynRS3D weights | zero-shot only, never trained on DFC2023 |

UNET, BINS, DAV2 and DA3 share one recipe: L1 loss on raw metres, AdamW, 200
warmup steps then cosine decay, 5000 steps at an effective batch of 8, flips
and 90 degree rotations, fp16. The last checkpoint is scored; no target
data is used to choose anything. 2 seeds for E1 and E2. 102 trained models
in total.

## Results

Pixel RMSE in metres on the target test halves, E1 / E2 / gamma, mean of 2
seeds:

| City | UNET | BINS | DAV2 | DA3 | RS3DAda (E2) |
|---|---|---|---|---|---|
| New York | 14.72 / 22.99 / 1.56 | 14.81 / 22.88 / 1.54 | 13.16 / 18.10 / 1.38 | 14.87 / 22.42 / 1.51 | 17.15 |
| Barcelona | 8.41 / 11.08 / 1.32 | 8.28 / 10.33 / 1.25 | 6.67 / 8.55 / 1.28 | 8.57 / 9.10 / 1.06 | 12.79 |
| Rio | 10.66 / 9.48 / 0.89 | 11.80 / 11.20 / 0.95 | 7.85 / 7.61 / 0.97 | 9.54 / 9.05 / 0.95 | 8.50 |
| San Diego | 1.97 / 2.42 / 1.23 | 1.95 / 2.40 / 1.23 | 1.92 / 2.09 / 1.09 | 2.15 / 2.27 / 1.06 | 2.58 |
| Brasilia | 1.53 / 3.88 / 2.54 | 1.58 / 5.36 / 3.40 | 1.42 / 1.90 / 1.34 | 1.73 / 2.61 / 1.51 | 3.30 |

E3 pixel rho with 10 / 25 tiles, mean of 3 draws:

| City | UNET | DAV2 | DA3 |
|---|---|---|---|
| New York | 0.90 / 0.95 | 0.96 / 1.08 | 1.00 / 1.09 |
| Barcelona | 0.42 / 0.61 | 0.89 / 1.02 | 2.50 / 2.88 |
| San Diego | 0.79 / 0.88 | 1.03 / 1.11 | -1.80 / 1.26 |

DA3's rho is not a win: its in-domain model is weak, so its gaps are small,
and its E3 errors stay above DAV2's in every city. One San Diego draw with 10
tiles ended worse than E2.

Findings:

- Transfer costs accuracy: gamma is clearly above 1 in 4 of 5 cities.
- The target city changes the error far more than the model does.
- DAV2 is best everywhere. BINS is no better than UNET, so a bin head alone
  does not fix tall buildings.
- DA3, the newer Depth Anything, is worse than DAV2 in every city under the
  same recipe, about at UNET's level.
- Transferred UNET and BINS collapse to about 0 m on New York, and DA3 nearly
  does (mean prediction 0.5 m); 10 labelled tiles undo it.
- Above 30 m, buildings are underestimated by about 20 m even with local
  training, and transfer roughly doubles that.

Caveats: E1 has only 36 to 42 local tiles per city (112 for Brasilia), so
gamma is likely a lower bound; DAV2 differs from UNET in both size and
pretraining; DA3 runs its multi-view Base checkpoint with an untuned learning
rate; hyperparameters are standard defaults, not tuned; 2 seeds and
3 draws give only rough spreads.

Full tables, height-band errors and notes: `results/e1e2/summary.md` and
`results/e3/summary.md`. A guided walk-through with figures:
`notebooks/03_experiments_overview.ipynb`.

## Setup

Training ran on a single 8 GB GPU (Quadro RTX 4000) with Python 3, PyTorch
2.5.1 (CUDA 12.1), segmentation_models_pytorch 0.6.0 and transformers
4.57.6. The local environment in `requirements.txt` is enough for the
notebooks and the result tables, not for training.

```bash
pip install -r requirements.txt
pip install segmentation-models-pytorch==0.6.0 transformers==4.57.6   # for training and scoring
```

DA3 runs in a separate copy of the training env, because the full
`depth-anything-3` dependency list would replace PyTorch:

```bash
pip install depth-anything-3==0.1.1 --no-deps
pip install einops omegaconf addict
```

### Data

Download DFC2023 Track 2 (training release) and place it as:

```
data/raw/dfc2023/track2/
  rgb/                         RGB tiles, e.g. SV_NewYork_40.7400_-73.9901.tif
  dsm/                         nDSM labels, same file names
  buildings_only_train.json    COCO building outlines
```

`data/` is gitignored; nothing in it is committed.

## Reproducing

All commands run from the repo root.

```bash
python -m src.data.make_splits                      # writes configs/splits/ (already committed)
python -m src.data.make_fewshot                     # writes configs/splits/fewshot/ (already committed)
MODEL=unet SEEDS_E1="0 1" bash scripts/run_e1e2.sh  # E1 and E2, also MODEL=bins and MODEL=dav2
bash scripts/run_e3.sh                              # E3 for UNET and DAV2 (needs the E2 seed-0 runs)
bash scripts/run_da3.sh                             # all DA3 runs (env height-da3, see below)
python -m src.eval.e1e2_table                       # results/e1e2/summary.md
python -m src.eval.e3_table                         # results/e3/summary.md
```

RS3DAda zero-shot: `python -m src.eval.zero_shot_rs3dada` (weights in
`data/weights/RS3DAda_vitl_DPT_height.pth`). Checkpoints go to `runs/`
(gitignored). Each run's `config.json` and `log.txt` are kept in
`results/train_logs/`.

## Repo layout

```
configs/splits/     split files (train halves, test halves, source train/val, few-shot draws)
src/data/           DFC2023 loading, split and few-shot draw generation
src/models/         BINS head, DAV2 and DA3 wrappers, RS3DAda (copied from SynRS3D)
src/train.py        training for all four models
src/eval/           metrics, scoring, result tables, notebook exports
scripts/            batch runners for E1/E2, E3 and DA3; notebook 03 generator
results/            per-tile error sums, summaries, training logs
notebooks/          GPU check, data viewer, RS3DAda results, experiments overview
report/             IEEE report (main.tex), tables and figures from src/eval/report_assets.py
docs/               experiment plan, dataset notes, discussion log
```

## Credits

- Data: IEEE GRSS Data Fusion Contest 2023, Track 2.
- `src/models/rs3dada/` is copied from SynRS3D (MIT licence, see the
  `LICENSE` file there).
- Depth Anything V2 weights: `depth-anything/Depth-Anything-V2-Base-hf` on
  Hugging Face.
- Depth Anything 3: the `depth-anything-3` package and `depth-anything/DA3-BASE`
  weights (Apache 2.0).
