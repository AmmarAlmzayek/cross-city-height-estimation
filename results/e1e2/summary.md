# E1 / E2 results, UNET (and RS3DAda zero-shot) on DFC2023 target test halves

Protocol: train and test cities in configs/splits/ (256 m footprint buffer between a
target's local-train and test halves). E1 = UNET trained on the target's local-train
half (target labels). E2 = UNET trained on the six source cities, no target data
(direct transfer). RS3D = RS3DAda released weights, zero-shot (synthetic source plus
UDA to other real datasets, no DFC2023 data). SuperView-1 / Gaofen-2 RGB at 0.5 m,
reference nDSM from DFC2023. RMSE, MAE and bias in metres, pooled over pixels of the
test half; bias = mean(pred - true). px = all pixels, bldg = inside COCO building
outlines. Bands by TRUE height. Predictions clamped at 0, no TTA (RS3D used TTA).
Seeds: E1 ['0', '1'], E2 ['0', '1']; values are seed means, (min-max) over seeds.

## RMSE and gamma per target city

gamma = RMSE(E2) / RMSE(E1), seed means; range over all seed pairs in brackets.
RS3D/E1 = RMSE(RS3D) / RMSE(UNET E1), not a gamma in the strict sense.

| City | test tiles | subset | E1 RMSE | E2 RMSE | gamma | RS3D RMSE | RS3D/E1 |
|---|---|---|---|---|---|---|---|
| NewYork | 42 | px | 14.72 (14.68-14.77) | 22.99 (22.99-22.99) | 1.56 (1.56-1.57) | 17.15 | 1.16 |
| NewYork | 42 | bldg | 20.88 (20.72-21.04) | 35.63 (35.63-35.63) | 1.71 (1.69-1.72) | 25.75 | 1.23 |
| Barcelona | 36 | px | 8.41 (8.29-8.53) | 11.08 (10.96-11.21) | 1.32 (1.28-1.35) | 12.79 | 1.52 |
| Barcelona | 36 | bldg | 9.38 (9.24-9.52) | 13.14 (12.95-13.33) | 1.40 (1.36-1.44) | 15.75 | 1.68 |
| Rio | 36 | px | 10.66 (10.66-10.66) | 9.48 (9.43-9.54) | 0.89 (0.88-0.89) | 8.50 | 0.80 |
| Rio | 36 | bldg | 16.04 (15.80-16.27) | 14.29 (14.18-14.39) | 0.89 (0.87-0.91) | 13.50 | 0.84 |
| SanDiego | 36 | px | 1.97 (1.96-1.98) | 2.42 (2.36-2.47) | 1.23 (1.19-1.26) | 2.58 | 1.31 |
| SanDiego | 36 | bldg | 2.70 (2.69-2.71) | 3.65 (3.48-3.82) | 1.35 (1.28-1.42) | 2.38 | 0.88 |
| Brasilia | 114 | px | 1.53 (1.52-1.54) | 3.88 (3.51-4.25) | 2.54 (2.27-2.80) | 3.30 | 2.16 |
| Brasilia | 114 | bldg | 2.82 (2.80-2.84) | 5.66 (4.99-6.33) | 2.01 (1.75-2.26) | 2.57 | 0.91 |

## RMSE / signed bias by true-height band, all pixels

Each cell: RMSE / bias (m), seed means. Share of the test half's pixels in the band in the header row per city.

| City | setting | all | 0-3 | 3-10 | 10-30 | >30 |
|---|---|---|---|---|---|---|
| NewYork | share | 100.0% | 62.9% | 2.9% | 16.5% | 17.7% |
| NewYork | E1 | 14.72 / -3.42 | 6.60 / +1.83 | 12.18 / +3.96 | 11.27 / -3.81 | 30.46 / -22.93 |
| NewYork | E2 | 22.99 / -12.09 | 0.22 / -0.03 | 6.77 / -6.48 | 20.51 / -19.91 | 50.87 / -48.61 |
| NewYork | RS3D | 17.15 / -5.12 | 5.64 / +4.45 | 4.85 / +0.76 | 12.29 / -10.97 | 37.48 / -34.69 |
| Barcelona | share | 100.0% | 38.8% | 7.0% | 40.1% | 14.1% |
| Barcelona | E1 | 8.41 / -2.60 | 4.80 / +1.50 | 5.74 / -0.74 | 9.76 / -4.98 | 12.25 / -8.00 |
| Barcelona | E2 | 11.08 / -6.55 | 3.72 / +1.02 | 6.08 / -1.42 | 13.45 / -11.48 | 17.32 / -15.82 |
| Barcelona | RS3D | 12.79 / -7.44 | 4.20 / +3.25 | 3.22 / -0.66 | 15.12 / -14.31 | 21.32 / -20.56 |
| Rio | share | 100.0% | 77.0% | 7.7% | 9.9% | 5.5% |
| Rio | E1 | 10.66 / -1.97 | 3.40 / +0.67 | 6.20 / -1.97 | 10.51 / -6.58 | 40.72 / -30.86 |
| Rio | E2 | 9.48 / -0.41 | 4.82 / +1.60 | 6.28 / +1.31 | 6.93 / -2.67 | 34.25 / -27.12 |
| Rio | RS3D | 8.50 / +0.13 | 5.77 / +2.31 | 5.87 / -0.25 | 8.22 / -6.26 | 26.15 / -18.48 |
| SanDiego | share | 100.0% | 75.7% | 24.0% | 0.2% | 0.0% |
| SanDiego | E1 | 1.97 / -0.06 | 1.43 / +0.41 | 3.02 / -1.50 | 7.36 / -6.86 | n/a |
| SanDiego | E2 | 2.42 / -0.36 | 1.52 / +0.42 | 4.05 / -2.78 | 7.91 / -7.28 | n/a |
| SanDiego | RS3D | 2.58 / +1.22 | 2.70 / +2.00 | 2.10 / -1.18 | 5.78 / -5.55 | n/a |
| Brasilia | share | 100.0% | 82.0% | 17.2% | 0.7% | 0.0% |
| Brasilia | E1 | 1.53 / -0.13 | 0.95 / +0.15 | 2.77 / -1.25 | 6.16 / -4.93 | n/a |
| Brasilia | E2 | 3.88 / +0.91 | 3.41 / +1.09 | 5.51 / +0.14 | 6.03 / -1.45 | n/a |
| Brasilia | RS3D | 3.30 / +1.80 | 3.47 / +2.40 | 2.16 / -0.76 | 5.35 / -4.76 | n/a |

## RMSE / signed bias by true-height band, building pixels

Each cell: RMSE / bias (m), seed means. Share of the test half's pixels in the band in the header row per city.

| City | setting | all | 0-3 | 3-10 | 10-30 | >30 |
|---|---|---|---|---|---|---|
| NewYork | share | 100.0% | 15.3% | 4.0% | 36.7% | 44.0% |
| NewYork | E1 | 20.88 / -8.10 | 16.12 / +9.97 | 14.52 / +8.30 | 10.03 / -1.87 | 28.23 / -21.05 |
| NewYork | E2 | 35.63 / -28.91 | 0.39 / -0.08 | 7.10 / -6.84 | 20.89 / -20.32 | 50.14 / -48.07 |
| NewYork | RS3D | 25.75 / -17.47 | 10.57 / +8.87 | 5.35 / +1.81 | 12.08 / -10.74 | 36.64 / -33.96 |
| Barcelona | share | 100.0% | 7.0% | 8.8% | 60.4% | 23.8% |
| Barcelona | E1 | 9.38 / -3.67 | 11.60 / +8.52 | 5.26 / -0.08 | 8.94 / -4.18 | 10.82 / -7.28 |
| Barcelona | E2 | 13.14 / -9.84 | 9.09 / +5.98 | 5.85 / -0.20 | 12.77 / -10.90 | 16.57 / -15.35 |
| Barcelona | RS3D | 15.75 / -12.98 | 8.26 / +7.58 | 3.02 / -0.07 | 15.16 / -14.37 | 20.85 / -20.24 |
| Rio | share | 100.0% | 14.8% | 19.3% | 46.5% | 19.4% |
| Rio | E1 | 16.04 / -6.82 | 9.96 / +5.41 | 7.20 / -0.67 | 10.14 / -6.21 | 30.87 / -23.80 |
| Rio | E2 | 14.29 / -3.44 | 13.79 / +10.45 | 6.72 / +2.09 | 6.34 / -2.28 | 27.69 / -22.39 |
| Rio | RS3D | 13.50 / -2.99 | 23.37 / +14.91 | 6.99 / +0.61 | 7.88 / -6.03 | 18.02 / -12.97 |
| SanDiego | share | 100.0% | 27.3% | 72.1% | 0.6% | 0.0% |
| SanDiego | E1 | 2.70 / +0.08 | 3.36 / +2.43 | 2.34 / -0.75 | 6.51 / -6.06 | n/a |
| SanDiego | E2 | 3.65 / -1.40 | 3.00 / +1.35 | 3.82 / -2.40 | 7.60 / -6.91 | n/a |
| SanDiego | RS3D | 2.38 / +0.18 | 3.43 / +3.07 | 1.78 / -0.87 | 5.21 / -5.03 | n/a |
| Brasilia | share | 100.0% | 17.0% | 78.8% | 4.1% | 0.0% |
| Brasilia | E1 | 2.82 / -0.70 | 2.72 / +1.35 | 2.55 / -0.93 | 6.15 / -4.92 | n/a |
| Brasilia | E2 | 5.66 / +0.75 | 6.12 / +3.24 | 5.53 / +0.33 | 6.00 / -1.39 | n/a |
| Brasilia | RS3D | 2.57 / -0.26 | 3.40 / +2.88 | 2.10 / -0.70 | 5.26 / -4.69 | n/a |

## Notes on reading these numbers (2026-11-24)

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
