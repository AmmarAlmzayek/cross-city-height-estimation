# LLM edit of DAV2's last layer: results

Pixel RMSE (m) on the target test half. All rows start from DAV2 E2 seed 0 and change only
the last layer (33 numbers) except E3 (whole network). Information: the 10 labelled tiles of
E3 draws d0 to d2. rho = (E2 - row) / (E2 - E1). LLM rows: final = edit 3 (fixed in advance),
one-shot = edit 1. Setting: adaptation with target labels (reported with E3).

## NewYork

| Row | Test RMSE | rho |
|---|---|---|
| E2, no edit | 18.08 | 0 |
| Scale and offset (2 numbers), 3 draws | 15.51 (median 15.64, 15.24 to 15.65) | mean 0.52, median 0.49 |
| Gradient fit (33 weights), 3 draws | 15.45 (median 15.43, 15.31 to 15.61) | mean 0.53, median 0.54 |
| GLM 5.3 (API, low effort), cond A, final, 9 runs | 18.71 (median 14.75, 14.46 to 35.48) | mean -0.13, median 0.68; 3 of 9 worse than E2 |
| GLM 5.3 (API, low effort), cond A, one-shot, 9 runs | 27.47 (median 28.32, 14.37 to 36.52) | mean -1.91, median -2.08; 8 of 9 worse than E2 |
| GLM 5.3 (API, low effort), cond B, final, 9 runs | 31.86 (median 15.04, 14.46 to 149.26) | mean -2.80, median 0.62; 2 of 9 worse than E2 |
| GLM 5.3 (API, low effort), cond B, one-shot, 9 runs | 33.10 (median 34.84, 18.52 to 46.64) | mean -3.06, median -3.41; 9 of 9 worse than E2 |
| Claude Opus 5.5 (claude.ai, thinking), cond A, final, 1 runs | 14.98 | 0.63; 0 of 1 worse than E2 |
| Claude Opus 5.5 (claude.ai, thinking), cond A, one-shot, 1 runs | 18.02 | 0.01; 0 of 1 worse than E2 |
| E3, whole network, 10 tiles, 3 draws | 13.36 (median 13.28, 13.25 to 13.54) | mean 0.96, median 0.98 |
| Ceiling (33 weights fitted on test; diagnostic) | 14.05 | 0.82 |
| E1, trained locally | 13.16 | 1 |

### NewYork, draw 0, condition A: same tiles, same prompt

| Model, try | 10-tile RMSE edit 1 / 2 / 3 | Test RMSE edit 1 / 2 / 3 | Test bias >30 m (final) | Test bias 0-3 m (final) |
|---|---|---|---|---|
| GLM 5.3 (API, low effort), t0 | 13.43 / 13.32 / 12.77 | 14.37 / 14.81 / 14.55 | -21.6 | +2.0 |
| GLM 5.3 (API, low effort), t1 | 36.24 / 33.27 / 31.97 | 28.45 / 25.99 / 25.01 | -19.4 | +4.7 |
| GLM 5.3 (API, low effort), t2 | 36.13 / 14.21 / 13.73 | 30.97 / 15.39 / 14.68 | -19.6 | +1.9 |
| Claude Opus 5.5 (claude.ai, thinking), t0 | 20.28 / 11.29 / 11.85 | 18.02 / 15.34 / 14.98 | -26.0 | +1.9 |
| Gradient fit | (10 tiles: see baselines) | 15.61 | -29.2 | +3.6 |
| E3 draw 0 | | 13.28 | | |

GLM final edits in NewYork: 13 of 18 beat E2; 10 of 18 beat the gradient fit on the same draw.

## Barcelona

| Row | Test RMSE | rho |
|---|---|---|
| E2, no edit | 8.67 | 0 |
| Scale and offset (2 numbers), 3 draws | 7.86 (median 7.85, 7.83 to 7.89) | mean 0.41, median 0.41 |
| Gradient fit (33 weights), 3 draws | 7.32 (median 7.32, 7.29 to 7.33) | mean 0.68, median 0.67 |
| GLM 5.3 (API, low effort), cond A, final, 9 runs | 8.63 (median 8.49, 8.06 to 9.44) | mean 0.02, median 0.09; 4 of 9 worse than E2 |
| GLM 5.3 (API, low effort), cond A, one-shot, 9 runs | 8.99 (median 8.85, 8.33 to 9.96) | mean -0.16, median -0.09; 7 of 9 worse than E2 |
| GLM 5.3 (API, low effort), cond B, final, 9 runs | 9.97 (median 8.85, 7.98 to 19.77) | mean -0.65, median -0.09; 5 of 9 worse than E2 |
| GLM 5.3 (API, low effort), cond B, one-shot, 9 runs | 11.34 (median 9.43, 8.76 to 19.22) | mean -1.34, median -0.38; 9 of 9 worse than E2 |
| Claude Opus 5.5 (claude.ai, thinking), cond A, final, 1 runs | 7.92 | 0.38; 0 of 1 worse than E2 |
| Claude Opus 5.5 (claude.ai, thinking), cond A, one-shot, 1 runs | 9.15 | -0.24; 1 of 1 worse than E2 |
| E3, whole network, 10 tiles, 3 draws | 6.89 (median 6.88, 6.83 to 6.95) | mean 0.89, median 0.90 |
| Ceiling (33 weights fitted on test; diagnostic) | 7.10 | 0.79 |
| E1, trained locally | 6.67 | 1 |

### Barcelona, draw 0, condition A: same tiles, same prompt

| Model, try | 10-tile RMSE edit 1 / 2 / 3 | Test RMSE edit 1 / 2 / 3 | Test bias >30 m (final) | Test bias 0-3 m (final) |
|---|---|---|---|---|
| GLM 5.3 (API, low effort), t0 | 9.14 / 8.78 / 7.15 | 9.96 / 9.76 / 8.06 | -4.6 | +2.5 |
| GLM 5.3 (API, low effort), t1 | 8.87 / 9.09 / 7.28 | 9.55 / 9.81 / 8.23 | -4.4 | +2.3 |
| GLM 5.3 (API, low effort), t2 | 8.09 / 8.39 / 7.99 | 8.98 / 9.25 / 8.91 | -1.3 | +2.1 |
| Claude Opus 5.5 (claude.ai, thinking), t0 | 8.26 / 6.81 / 6.85 | 9.15 / 7.93 / 7.92 | -7.3 | +2.5 |
| Gradient fit | (10 tiles: see baselines) | 7.33 | -7.2 | +2.6 |
| E3 draw 0 | | 6.83 | | |

GLM final edits in Barcelona: 9 of 18 beat E2; 0 of 18 beat the gradient fit on the same draw.

