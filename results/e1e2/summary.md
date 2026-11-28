# E1 / E2 results, UNET, DAV2, BINS, DA3 (and RS3DAda zero-shot) on DFC2023 target test halves

Protocol: train and test cities in configs/splits/ (256 m footprint buffer between a
target's local-train and test halves). E1 = model trained on the target's local-train
half (target labels). E2 = model trained on the six source cities, no target data
(direct transfer). UNET = U-Net, ImageNet ResNet-34 encoder (M1). DAV2 = Depth
Anything V2 Base fine-tuned (T1). BINS = the UNET backbone with an AdaBins-style head
(128 adaptive bins over 0-200 m, expected value, plus chamfer loss; M2). All: L1 on
raw metres, 5000 steps of effective batch 8, fp16. RS3D = RS3DAda released weights, zero-shot (synthetic source plus
UDA to other real datasets, no DFC2023 data). SuperView-1 / Gaofen-2 RGB at 0.5 m,
reference nDSM from DFC2023. RMSE, MAE and bias in metres, pooled over pixels of the
test half; bias = mean(pred - true). px = all pixels, bldg = inside COCO building
outlines. Bands by TRUE height. Predictions clamped at 0, no TTA (RS3D used TTA).
Runs: BINS E1 seeds ['0', '1']; BINS E2 seeds ['0', '1']; DA3 E1 seeds ['0', '1']; DA3 E2 seeds ['0', '1']; DAV2 E1 seeds ['0', '1']; DAV2 E2 seeds ['0', '1']; UNET E1 seeds ['0', '1']; UNET E2 seeds ['0', '1']. Values are seed means, (min-max) over seeds.

## RMSE and gamma per target city

gamma = RMSE(E2) / RMSE(E1) of the same model, seed means; range over all seed pairs in
brackets. RS3D has no in-domain run; its zero-shot RMSE is listed under E2 without a gamma.

| City | test tiles | subset | model | E1 RMSE | E2 RMSE | gamma |
|---|---|---|---|---|---|---|
| NewYork | 42 | px | UNET | 14.72 (14.68-14.77) | 22.99 (22.99-22.99) | 1.56 (1.56-1.57) |
| NewYork | 42 | px | DAV2 | 13.16 (13.15-13.17) | 18.10 (18.08-18.12) | 1.38 (1.37-1.38) |
| NewYork | 42 | px | BINS | 14.81 (14.78-14.85) | 22.88 (22.85-22.91) | 1.54 (1.54-1.55) |
| NewYork | 42 | px | DA3 | 14.87 (14.86-14.87) | 22.42 (22.41-22.42) | 1.51 (1.51-1.51) |
| NewYork | 42 | px | RS3D | n/a | 17.15 | n/a |
| NewYork | 42 | bldg | UNET | 20.88 (20.72-21.04) | 35.63 (35.63-35.63) | 1.71 (1.69-1.72) |
| NewYork | 42 | bldg | DAV2 | 18.34 (18.34-18.35) | 27.52 (27.45-27.59) | 1.50 (1.50-1.50) |
| NewYork | 42 | bldg | BINS | 20.96 (20.90-21.02) | 35.45 (35.41-35.50) | 1.69 (1.68-1.70) |
| NewYork | 42 | bldg | DA3 | 21.03 (21.00-21.05) | 34.63 (34.62-34.63) | 1.65 (1.64-1.65) |
| NewYork | 42 | bldg | RS3D | n/a | 25.75 | n/a |
| Barcelona | 36 | px | UNET | 8.41 (8.29-8.53) | 11.08 (10.96-11.21) | 1.32 (1.28-1.35) |
| Barcelona | 36 | px | DAV2 | 6.67 (6.66-6.69) | 8.55 (8.42-8.67) | 1.28 (1.26-1.30) |
| Barcelona | 36 | px | BINS | 8.28 (8.28-8.29) | 10.33 (9.33-11.32) | 1.25 (1.13-1.37) |
| Barcelona | 36 | px | DA3 | 8.57 (8.56-8.57) | 9.10 (8.98-9.22) | 1.06 (1.05-1.08) |
| Barcelona | 36 | px | RS3D | n/a | 12.79 | n/a |
| Barcelona | 36 | bldg | UNET | 9.38 (9.24-9.52) | 13.14 (12.95-13.33) | 1.40 (1.36-1.44) |
| Barcelona | 36 | bldg | DAV2 | 6.93 (6.91-6.95) | 9.54 (9.35-9.73) | 1.38 (1.35-1.41) |
| Barcelona | 36 | bldg | BINS | 9.20 (9.19-9.20) | 12.07 (10.65-13.50) | 1.31 (1.16-1.47) |
| Barcelona | 36 | bldg | DA3 | 9.39 (9.39-9.40) | 10.53 (10.35-10.72) | 1.12 (1.10-1.14) |
| Barcelona | 36 | bldg | RS3D | n/a | 15.75 | n/a |
| Rio | 36 | px | UNET | 10.66 (10.66-10.66) | 9.48 (9.43-9.54) | 0.89 (0.88-0.89) |
| Rio | 36 | px | DAV2 | 7.85 (7.84-7.86) | 7.61 (7.57-7.65) | 0.97 (0.96-0.98) |
| Rio | 36 | px | BINS | 11.80 (11.14-12.46) | 11.20 (10.79-11.61) | 0.95 (0.87-1.04) |
| Rio | 36 | px | DA3 | 9.54 (9.51-9.57) | 9.05 (8.96-9.15) | 0.95 (0.94-0.96) |
| Rio | 36 | px | RS3D | n/a | 8.50 | n/a |
| Rio | 36 | bldg | UNET | 16.04 (15.80-16.27) | 14.29 (14.18-14.39) | 0.89 (0.87-0.91) |
| Rio | 36 | bldg | DAV2 | 11.98 (11.98-11.99) | 12.67 (12.66-12.68) | 1.06 (1.06-1.06) |
| Rio | 36 | bldg | BINS | 17.85 (17.60-18.11) | 14.77 (14.76-14.79) | 0.83 (0.81-0.84) |
| Rio | 36 | bldg | DA3 | 14.27 (14.25-14.28) | 14.15 (14.04-14.26) | 0.99 (0.98-1.00) |
| Rio | 36 | bldg | RS3D | n/a | 13.50 | n/a |
| SanDiego | 36 | px | UNET | 1.97 (1.96-1.98) | 2.42 (2.36-2.47) | 1.23 (1.19-1.26) |
| SanDiego | 36 | px | DAV2 | 1.92 (1.92-1.92) | 2.09 (2.08-2.10) | 1.09 (1.08-1.09) |
| SanDiego | 36 | px | BINS | 1.95 (1.93-1.96) | 2.40 (2.40-2.41) | 1.23 (1.22-1.24) |
| SanDiego | 36 | px | DA3 | 2.15 (2.14-2.15) | 2.27 (2.26-2.27) | 1.06 (1.05-1.06) |
| SanDiego | 36 | px | RS3D | n/a | 2.58 | n/a |
| SanDiego | 36 | bldg | UNET | 2.70 (2.69-2.71) | 3.65 (3.48-3.82) | 1.35 (1.28-1.42) |
| SanDiego | 36 | bldg | DAV2 | 2.65 (2.64-2.65) | 3.12 (3.09-3.14) | 1.18 (1.17-1.19) |
| SanDiego | 36 | bldg | BINS | 2.67 (2.66-2.69) | 3.74 (3.71-3.77) | 1.40 (1.38-1.42) |
| SanDiego | 36 | bldg | DA3 | 3.07 (3.04-3.10) | 3.57 (3.53-3.60) | 1.16 (1.14-1.18) |
| SanDiego | 36 | bldg | RS3D | n/a | 2.38 | n/a |
| Brasilia | 114 | px | UNET | 1.53 (1.52-1.54) | 3.88 (3.51-4.25) | 2.54 (2.27-2.80) |
| Brasilia | 114 | px | DAV2 | 1.42 (1.41-1.43) | 1.90 (1.88-1.92) | 1.34 (1.31-1.36) |
| Brasilia | 114 | px | BINS | 1.58 (1.53-1.62) | 5.36 (4.04-6.68) | 3.40 (2.49-4.36) |
| Brasilia | 114 | px | DA3 | 1.73 (1.72-1.74) | 2.61 (2.59-2.64) | 1.51 (1.49-1.53) |
| Brasilia | 114 | px | RS3D | n/a | 3.30 | n/a |
| Brasilia | 114 | bldg | UNET | 2.82 (2.80-2.84) | 5.66 (4.99-6.33) | 2.01 (1.75-2.26) |
| Brasilia | 114 | bldg | DAV2 | 2.39 (2.38-2.40) | 2.97 (2.97-2.98) | 1.24 (1.24-1.25) |
| Brasilia | 114 | bldg | BINS | 2.93 (2.80-3.07) | 6.82 (5.41-8.24) | 2.33 (1.76-2.95) |
| Brasilia | 114 | bldg | DA3 | 3.04 (2.99-3.10) | 4.46 (4.39-4.54) | 1.47 (1.42-1.52) |
| Brasilia | 114 | bldg | RS3D | n/a | 2.57 | n/a |

## BINS: share of target pixels above the tile's top bin centre

Pixels whose true height exceeds the highest bin centre the model chose for that tile;
a bin head cannot predict them. Seed means, in percent.

| City | subset | BINS E1 | BINS E2 |
|---|---|---|---|
| NewYork | px | 0.002% | 0.017% |
| NewYork | bldg | 0.000% | 0.000% |
| Barcelona | px | 0.000% | 0.000% |
| Barcelona | bldg | 0.000% | 0.000% |
| Rio | px | 0.064% | 0.068% |
| Rio | bldg | 0.043% | 0.055% |
| SanDiego | px | 0.000% | 0.000% |
| SanDiego | bldg | 0.000% | 0.000% |
| Brasilia | px | 0.000% | 0.000% |
| Brasilia | bldg | 0.000% | 0.000% |

## RMSE / signed bias by true-height band, all pixels

Each cell: RMSE / bias (m), seed means. Share of the test half's pixels in the band in the header row per city.

| City | setting | all | 0-3 | 3-10 | 10-30 | >30 |
|---|---|---|---|---|---|---|
| NewYork | share | 100.0% | 62.9% | 2.9% | 16.5% | 17.7% |
| NewYork | UNET E1 | 14.72 / -3.42 | 6.60 / +1.83 | 12.18 / +3.96 | 11.27 / -3.81 | 30.46 / -22.93 |
| NewYork | UNET E2 | 22.99 / -12.09 | 0.22 / -0.03 | 6.77 / -6.48 | 20.51 / -19.91 | 50.87 / -48.61 |
| NewYork | DAV2 E1 | 13.16 / -2.57 | 6.78 / +2.09 | 12.07 / +5.38 | 9.65 / -2.49 | 26.55 / -20.54 |
| NewYork | DAV2 E2 | 18.10 / -8.02 | 3.05 / +0.89 | 5.74 / -1.74 | 13.43 / -11.85 | 40.56 / -37.19 |
| NewYork | BINS E1 | 14.81 / -3.45 | 6.62 / +1.88 | 12.60 / +4.03 | 11.39 / -4.02 | 30.62 / -23.10 |
| NewYork | BINS E2 | 22.88 / -11.95 | 0.38 / +0.07 | 6.69 / -6.37 | 20.42 / -19.81 | 50.62 / -48.27 |
| NewYork | DA3 E1 | 14.87 / -3.00 | 7.51 / +2.43 | 12.87 / +4.45 | 11.48 / -3.10 | 29.97 / -23.44 |
| NewYork | DA3 E2 | 22.42 / -11.57 | 0.89 / +0.04 | 6.78 / -6.25 | 19.99 / -19.22 | 49.57 / -46.58 |
| NewYork | RS3D | 17.15 / -5.12 | 5.64 / +4.45 | 4.85 / +0.76 | 12.29 / -10.97 | 37.48 / -34.69 |
| Barcelona | share | 100.0% | 38.8% | 7.0% | 40.1% | 14.1% |
| Barcelona | UNET E1 | 8.41 / -2.60 | 4.80 / +1.50 | 5.74 / -0.74 | 9.76 / -4.98 | 12.25 / -8.00 |
| Barcelona | UNET E2 | 11.08 / -6.55 | 3.72 / +1.02 | 6.08 / -1.42 | 13.45 / -11.48 | 17.32 / -15.82 |
| Barcelona | DAV2 E1 | 6.67 / -0.86 | 5.73 / +2.01 | 6.55 / +1.06 | 6.72 / -2.23 | 8.70 / -5.75 |
| Barcelona | DAV2 E2 | 8.55 / -3.42 | 5.71 / +2.17 | 6.74 / +1.92 | 9.26 / -6.88 | 12.70 / -11.59 |
| Barcelona | BINS E1 | 8.28 / -2.31 | 5.17 / +1.74 | 5.76 / -0.29 | 9.37 / -4.54 | 12.11 / -8.10 |
| Barcelona | BINS E2 | 10.33 / -4.96 | 4.82 / +1.77 | 6.80 / +1.03 | 11.90 / -9.21 | 16.20 / -14.29 |
| Barcelona | DA3 E1 | 8.57 / -1.88 | 6.20 / +2.09 | 7.03 / -0.32 | 9.34 / -3.92 | 11.90 / -7.77 |
| Barcelona | DA3 E2 | 9.10 / -3.88 | 5.27 / +1.91 | 7.35 / +3.19 | 9.98 / -7.59 | 14.15 / -12.73 |
| Barcelona | RS3D | 12.79 / -7.44 | 4.20 / +3.25 | 3.22 / -0.66 | 15.12 / -14.31 | 21.32 / -20.56 |
| Rio | share | 100.0% | 77.0% | 7.7% | 9.9% | 5.5% |
| Rio | UNET E1 | 10.66 / -1.97 | 3.40 / +0.67 | 6.20 / -1.97 | 10.51 / -6.58 | 40.72 / -30.86 |
| Rio | UNET E2 | 9.48 / -0.41 | 4.82 / +1.60 | 6.28 / +1.31 | 6.93 / -2.67 | 34.25 / -27.12 |
| Rio | DAV2 E1 | 7.85 / -0.87 | 3.41 / +0.72 | 5.78 / -0.22 | 6.16 / -2.40 | 29.12 / -21.43 |
| Rio | DAV2 E2 | 7.61 / -1.26 | 3.55 / +0.56 | 5.27 / -1.14 | 5.78 / -3.20 | 27.95 / -23.38 |
| Rio | BINS E1 | 11.80 / -2.25 | 5.19 / +0.82 | 7.37 / -2.77 | 13.44 / -9.44 | 41.35 / -31.72 |
| Rio | BINS E2 | 11.20 / +1.99 | 7.71 / +4.04 | 9.74 / +6.65 | 5.94 / -0.94 | 35.36 / -28.19 |
| Rio | DA3 E1 | 9.54 / -1.22 | 3.77 / +1.08 | 6.27 / -0.71 | 10.31 / -6.70 | 34.87 / -24.35 |
| Rio | DA3 E2 | 9.05 / -1.18 | 3.66 / +0.87 | 5.64 / +0.41 | 7.34 / -3.56 | 34.15 / -27.98 |
| Rio | RS3D | 8.50 / +0.13 | 5.77 / +2.31 | 5.87 / -0.25 | 8.22 / -6.26 | 26.15 / -18.48 |
| SanDiego | share | 100.0% | 75.7% | 24.0% | 0.2% | 0.0% |
| SanDiego | UNET E1 | 1.97 / -0.06 | 1.43 / +0.41 | 3.02 / -1.50 | 7.36 / -6.86 | n/a |
| SanDiego | UNET E2 | 2.42 / -0.36 | 1.52 / +0.42 | 4.05 / -2.78 | 7.91 / -7.28 | n/a |
| SanDiego | DAV2 E1 | 1.92 / -0.04 | 1.42 / +0.38 | 2.93 / -1.30 | 6.52 / -5.92 | n/a |
| SanDiego | DAV2 E2 | 2.09 / +0.31 | 1.70 / +0.50 | 2.99 / -0.28 | 4.52 / -2.43 | n/a |
| SanDiego | BINS E1 | 1.95 / -0.02 | 1.42 / +0.50 | 2.99 / -1.59 | 7.15 / -6.77 | n/a |
| SanDiego | BINS E2 | 2.40 / -0.60 | 1.19 / +0.35 | 4.33 / -3.53 | 9.52 / -9.25 | n/a |
| SanDiego | DA3 E1 | 2.15 / -0.10 | 1.50 / +0.40 | 3.39 / -1.60 | 7.70 / -7.08 | n/a |
| SanDiego | DA3 E2 | 2.27 / -0.54 | 1.18 / +0.18 | 4.06 / -2.77 | 7.03 / -6.10 | n/a |
| SanDiego | RS3D | 2.58 / +1.22 | 2.70 / +2.00 | 2.10 / -1.18 | 5.78 / -5.55 | n/a |
| Brasilia | share | 100.0% | 82.0% | 17.2% | 0.7% | 0.0% |
| Brasilia | UNET E1 | 1.53 / -0.13 | 0.95 / +0.15 | 2.77 / -1.25 | 6.16 / -4.93 | n/a |
| Brasilia | UNET E2 | 3.88 / +0.91 | 3.41 / +1.09 | 5.51 / +0.14 | 6.03 / -1.45 | n/a |
| Brasilia | DAV2 E1 | 1.42 / +0.06 | 1.04 / +0.19 | 2.45 / -0.42 | 3.52 / -2.36 | n/a |
| Brasilia | DAV2 E2 | 1.90 / +0.32 | 1.61 / +0.47 | 2.85 / -0.30 | 3.38 / -2.29 | n/a |
| Brasilia | BINS E1 | 1.58 / -0.08 | 0.97 / +0.25 | 2.82 / -1.40 | 6.88 / -6.12 | n/a |
| Brasilia | BINS E2 | 5.36 / +1.80 | 5.04 / +1.94 | 6.62 / +1.16 | 6.44 / +0.16 | n/a |
| Brasilia | DA3 E1 | 1.73 / +0.08 | 1.24 / +0.25 | 3.01 / -0.57 | 4.83 / -3.43 | n/a |
| Brasilia | DA3 E2 | 2.61 / +0.44 | 2.04 / +0.53 | 4.26 / -0.01 | 6.28 / +0.88 | n/a |
| Brasilia | RS3D | 3.30 / +1.80 | 3.47 / +2.40 | 2.16 / -0.76 | 5.35 / -4.76 | n/a |

## RMSE / signed bias by true-height band, building pixels

Each cell: RMSE / bias (m), seed means. Share of the test half's pixels in the band in the header row per city.

| City | setting | all | 0-3 | 3-10 | 10-30 | >30 |
|---|---|---|---|---|---|---|
| NewYork | share | 100.0% | 15.3% | 4.0% | 36.7% | 44.0% |
| NewYork | UNET E1 | 20.88 / -8.10 | 16.12 / +9.97 | 14.52 / +8.30 | 10.03 / -1.87 | 28.23 / -21.05 |
| NewYork | UNET E2 | 35.63 / -28.91 | 0.39 / -0.08 | 7.10 / -6.84 | 20.89 / -20.32 | 50.14 / -48.07 |
| NewYork | DAV2 E1 | 18.34 / -6.33 | 17.23 / +12.13 | 13.87 / +9.57 | 8.04 / -0.68 | 24.28 / -18.88 |
| NewYork | DAV2 E2 | 27.52 / -19.32 | 7.54 / +5.28 | 5.64 / -0.12 | 12.89 / -11.30 | 39.48 / -36.28 |
| NewYork | BINS E1 | 20.96 / -8.18 | 16.29 / +10.09 | 15.03 / +8.81 | 10.13 / -2.07 | 28.28 / -21.15 |
| NewYork | BINS E2 | 35.45 / -28.70 | 0.51 / +0.02 | 7.02 / -6.74 | 20.79 / -20.22 | 49.89 / -47.72 |
| NewYork | DA3 E1 | 21.03 / -7.69 | 18.19 / +12.26 | 15.66 / +9.43 | 10.29 / -1.03 | 27.90 / -21.71 |
| NewYork | DA3 E2 | 34.63 / -27.61 | 1.58 / +0.09 | 7.12 / -6.63 | 20.30 / -19.53 | 48.72 / -45.86 |
| NewYork | RS3D | 25.75 / -17.47 | 10.57 / +8.87 | 5.35 / +1.81 | 12.08 / -10.74 | 36.64 / -33.96 |
| Barcelona | share | 100.0% | 7.0% | 8.8% | 60.4% | 23.8% |
| Barcelona | UNET E1 | 9.38 / -3.67 | 11.60 / +8.52 | 5.26 / -0.08 | 8.94 / -4.18 | 10.82 / -7.28 |
| Barcelona | UNET E2 | 13.14 / -9.84 | 9.09 / +5.98 | 5.85 / -0.20 | 12.77 / -10.90 | 16.57 / -15.35 |
| Barcelona | DAV2 E1 | 6.93 / -1.37 | 12.89 / +9.83 | 6.02 / +1.80 | 5.74 / -1.61 | 7.47 / -5.24 |
| Barcelona | DAV2 E2 | 9.54 / -5.61 | 11.90 / +9.34 | 6.36 / +3.00 | 8.41 / -6.37 | 12.10 / -11.28 |
| Barcelona | BINS E1 | 9.20 / -3.40 | 12.24 / +9.11 | 5.21 / +0.37 | 8.58 / -3.81 | 10.71 / -7.41 |
| Barcelona | BINS E2 | 12.07 / -7.60 | 11.72 / +9.02 | 6.89 / +2.68 | 11.17 / -8.59 | 15.30 / -13.78 |
| Barcelona | DA3 E1 | 9.39 / -2.88 | 14.00 / +10.29 | 6.58 / +0.19 | 8.46 / -3.17 | 10.74 / -7.13 |
| Barcelona | DA3 E2 | 10.53 / -6.07 | 12.92 / +10.50 | 7.49 / +4.87 | 9.29 / -7.14 | 13.32 / -12.28 |
| Barcelona | RS3D | 15.75 / -12.98 | 8.26 / +7.58 | 3.02 / -0.07 | 15.16 / -14.37 | 20.85 / -20.24 |
| Rio | share | 100.0% | 14.8% | 19.3% | 46.5% | 19.4% |
| Rio | UNET E1 | 16.04 / -6.82 | 9.96 / +5.41 | 7.20 / -0.67 | 10.14 / -6.21 | 30.87 / -23.80 |
| Rio | UNET E2 | 14.29 / -3.44 | 13.79 / +10.45 | 6.72 / +2.09 | 6.34 / -2.28 | 27.69 / -22.39 |
| Rio | DAV2 E1 | 11.98 / -2.23 | 13.87 / +9.42 | 6.39 / +2.53 | 5.14 / -1.81 | 22.14 / -16.90 |
| Rio | DAV2 E2 | 12.67 / -3.29 | 15.97 / +10.35 | 5.51 / +1.35 | 4.68 / -2.62 | 23.47 / -19.97 |
| Rio | BINS E1 | 17.85 / -8.76 | 12.35 / +5.60 | 8.66 / -2.00 | 13.26 / -9.39 | 31.96 / -24.96 |
| Rio | BINS E2 | 14.77 / -1.78 | 15.74 / +13.57 | 8.12 / +5.14 | 5.39 / -0.59 | 28.30 / -23.28 |
| Rio | DA3 E1 | 14.27 / -5.34 | 12.96 / +7.25 | 7.16 / -0.36 | 9.86 / -6.35 | 25.25 / -17.51 |
| Rio | DA3 E2 | 14.15 / -4.16 | 14.65 / +10.07 | 6.39 / +1.10 | 6.67 / -2.98 | 26.86 / -23.14 |
| Rio | RS3D | 13.50 / -2.99 | 23.37 / +14.91 | 6.99 / +0.61 | 7.88 / -6.03 | 18.02 / -12.97 |
| SanDiego | share | 100.0% | 27.3% | 72.1% | 0.6% | 0.0% |
| SanDiego | UNET E1 | 2.70 / +0.08 | 3.36 / +2.43 | 2.34 / -0.75 | 6.51 / -6.06 | n/a |
| SanDiego | UNET E2 | 3.65 / -1.40 | 3.00 / +1.35 | 3.82 / -2.40 | 7.60 / -6.91 | n/a |
| SanDiego | DAV2 E1 | 2.65 / +0.25 | 3.45 / +2.44 | 2.22 / -0.53 | 5.54 / -5.08 | n/a |
| SanDiego | DAV2 E2 | 3.12 / +1.36 | 4.35 / +3.28 | 2.50 / +0.65 | 3.18 / -1.09 | n/a |
| SanDiego | BINS E1 | 2.67 / -0.03 | 3.25 / +2.41 | 2.36 / -0.90 | 6.55 / -6.21 | n/a |
| SanDiego | BINS E2 | 3.74 / -2.22 | 2.10 / +0.60 | 4.12 / -3.23 | 9.36 / -9.04 | n/a |
| SanDiego | DA3 E1 | 3.07 / -0.00 | 3.49 / +2.31 | 2.83 / -0.83 | 6.95 / -6.33 | n/a |
| SanDiego | DA3 E2 | 3.57 / -1.40 | 2.83 / +1.04 | 3.78 / -2.29 | 6.08 / -5.09 | n/a |
| SanDiego | RS3D | 2.38 / +0.18 | 3.43 / +3.07 | 1.78 / -0.87 | 5.21 / -5.03 | n/a |
| Brasilia | share | 100.0% | 17.0% | 78.8% | 4.1% | 0.0% |
| Brasilia | UNET E1 | 2.82 / -0.70 | 2.72 / +1.35 | 2.55 / -0.93 | 6.15 / -4.92 | n/a |
| Brasilia | UNET E2 | 5.66 / +0.75 | 6.12 / +3.24 | 5.53 / +0.33 | 6.00 / -1.39 | n/a |
| Brasilia | DAV2 E1 | 2.39 / +0.25 | 3.08 / +1.95 | 2.15 / +0.01 | 3.30 / -2.24 | n/a |
| Brasilia | DAV2 E2 | 2.97 / +0.26 | 3.80 / +2.40 | 2.75 / -0.08 | 3.23 / -2.19 | n/a |
| Brasilia | BINS E1 | 2.93 / -0.90 | 2.73 / +1.41 | 2.62 / -1.12 | 6.85 / -6.08 | n/a |
| Brasilia | BINS E2 | 6.82 / +1.82 | 7.68 / +4.18 | 6.65 / +1.39 | 6.39 / +0.21 | n/a |
| Brasilia | DA3 E1 | 3.04 / +0.02 | 3.32 / +1.79 | 2.86 / -0.19 | 4.77 / -3.38 | n/a |
| Brasilia | DA3 E2 | 4.46 / +0.76 | 4.80 / +2.63 | 4.27 / +0.34 | 6.24 / +1.09 | n/a |
| Brasilia | RS3D | 2.57 / -0.26 | 3.40 / +2.88 | 2.10 / -0.70 | 5.26 / -4.69 | n/a |

## Notes on reading these numbers (UNET 2026-11-24, DAV2 2026-11-25, BINS 2026-11-26)

- NewYork E2 is a collapse, not a degraded estimate: both source seeds predict
  about 0 m everywhere on the NewYork test half (mean prediction 0.01 m, 0.1% of
  pixels above 3 m), so E2 RMSE equals the RMSE of an all-zero map (22.99 m).
  NewYork RGB has far lower contrast than every source city (per-channel std
  37 / 27 / 21 against 30 to 53 elsewhere); rescaling brightness to the source
  mean does not revive it. Its gamma of 1.56 therefore understates the failure.
- Rio gamma is below 1 (0.89): the UNET trained on Rio's own west half does worse
  on the east half than the source model. Rio's halves differ (forested hills,
  stereo ground error), and 36 local tiles is little data. The area split itself
  is a domain shift for small cities, so E1 is a local reference, not an upper
  bound.
- E1 trains on 36 to 112 tiles for the same 5000-step budget as E2 (955 tiles),
  so E1 runs see each tile far more often; no target tiles are used to stop early.
- Brasilia has the largest stable gamma (2.54 px, 2.01 building), from E2
  overpredicting ground (0-3 m bias +1.09 m) on low-rise blocks.
- Tall buildings: above 30 m every setting underestimates heavily (bias -8 to
  -49 m); the change of city roughly doubles that bias in NewYork and Barcelona.

- DAV2 (Depth Anything V2 Base, fine-tuned) beats UNET in every target city,
  both in-domain (E1) and transferred (E2), and has the smaller gamma in 4 of 5
  cities (Brasilia 1.34 vs 2.54, NewYork 1.38 vs 1.56, SanDiego 1.09 vs 1.23,
  Barcelona 1.28 vs 1.32; Rio about 1 for both). So in this setup the
  foundation-model parity seen in-domain by HeightCLIP survives a change of
  city, and the pretrained prior shrinks but does not close the gap. Caveat:
  DAV2 has about 4x the parameters of UNET (97M vs 24M); capacity is not
  controlled.
- DAV2 does not collapse on NewYork (E2 18.10 m, below the 22.99 m all-zero
  error), but RS3DAda zero-shot is still slightly better there (17.15 m).
  DAV2 E2 beats RS3DAda in the other four cities.
- Tall buildings stay the weak point under transfer for both trained models:
  above 30 m the DAV2 bias goes from -20.5 m (E1) to -37.2 m (E2) in NewYork and
  from -5.8 to -11.6 m in Barcelona (all pixels). The depth prior does not fix
  the long tail after a change of city (gap G3).
- BINS (same U-Net backbone, AdaBins-style bin head) is no better than UNET
  under transfer: pixel E2 RMSE within 0.1 m of UNET in NewYork and SanDiego,
  0.75 m better in Barcelona, 1.7 m worse in Rio and 1.5 m worse in Brasilia,
  where its two source seeds disagree (4.04 vs 6.68 m, gamma 3.40). It also
  collapses on NewYork like UNET. Above 30 m its transferred bias is the same
  as UNET's (NewYork -48.3 vs -48.6 m).
- The bin range is not what limits BINS: at most 0.07% of target pixels (Rio)
  lie above the tile's top bin centre, 0% in Barcelona, SanDiego and Brasilia.
  The underestimate comes from where the head puts probability, not from bins
  that cannot reach tall heights. So on this split a distribution-aware head
  alone does not fix tall-building underestimation after a change of city
  (gap G2), while the pretrained depth prior (DAV2) does far more.
