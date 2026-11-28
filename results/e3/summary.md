# E3 few-shot results, UNET and DAV2 on DFC2023 target test halves

Protocol: the E2 source model (seed 0, six source cities) fine-tuned on n tiles drawn at
random from the target's local-train half (configs/splits/fewshot/, 3 draws per n),
tested on the target's test half (256 m buffer). Recipe fixed in advance, no target
validation: 1000 steps, warmup 50, cosine, effective batch 8, L1 on raw metres, fp16,
learning rate one third of the E1/E2 rate (UNET 1e-4, DAV2 1.7e-5 head, 0.1x backbone).
Setting: adaptation WITH target labels (n labelled tiles), reported apart from direct
transfer (E2). Tiles overlap about 2x, so n tiles cover less than n distinct tiles of ground.

## RMSE and rho

E1 = local training on the full local-train half (seed mean). E2 = the seed-0 source model
E3 starts from. E3 and rho: mean over draws (min-max). rho = (E2 - E3) / (E2 - E1).

| City | model | n | subset | E1 RMSE | E2 RMSE | E3 RMSE | rho | draws |
|---|---|---|---|---|---|---|---|---|
| NewYork | UNET | 10 | px | 14.72 | 22.99 | 15.58 (15.33-16.07) | 0.90 (0.84-0.93) | 3 |
| NewYork | UNET | 10 | bldg | 20.88 | 35.63 | 22.47 (21.88-23.47) | 0.89 (0.82-0.93) | 3 |
| NewYork | UNET | 25 | px | 14.72 | 22.99 | 15.16 (14.95-15.41) | 0.95 (0.92-0.97) | 3 |
| NewYork | UNET | 25 | bldg | 20.88 | 35.63 | 21.76 (21.29-22.30) | 0.94 (0.90-0.97) | 3 |
| Barcelona | UNET | 10 | px | 8.41 | 11.21 | 10.04 (9.57-10.59) | 0.42 (0.22-0.59) | 3 |
| Barcelona | UNET | 10 | bldg | 9.38 | 13.33 | 11.59 (10.93-12.35) | 0.44 (0.25-0.61) | 3 |
| Barcelona | UNET | 25 | px | 8.41 | 11.21 | 9.50 (9.35-9.63) | 0.61 (0.56-0.66) | 3 |
| Barcelona | UNET | 25 | bldg | 9.38 | 13.33 | 10.89 (10.67-11.06) | 0.62 (0.57-0.67) | 3 |
| SanDiego | UNET | 10 | px | 1.97 | 2.47 | 2.07 (2.06-2.10) | 0.79 (0.74-0.82) | 3 |
| SanDiego | UNET | 10 | bldg | 2.70 | 3.82 | 2.87 (2.87-2.89) | 0.84 (0.83-0.85) | 3 |
| SanDiego | UNET | 25 | px | 1.97 | 2.47 | 2.03 (2.01-2.05) | 0.88 (0.83-0.91) | 3 |
| SanDiego | UNET | 25 | bldg | 2.70 | 3.82 | 2.89 (2.86-2.95) | 0.83 (0.78-0.86) | 3 |
| NewYork | DAV2 | 10 | px | 13.16 | 18.08 | 13.36 (13.25-13.54) | 0.96 (0.92-0.98) | 3 |
| NewYork | DAV2 | 10 | bldg | 18.34 | 27.45 | 18.64 (18.36-19.04) | 0.97 (0.92-1.00) | 3 |
| NewYork | DAV2 | 25 | px | 13.16 | 18.08 | 12.79 (12.70-12.90) | 1.08 (1.05-1.09) | 3 |
| NewYork | DAV2 | 25 | bldg | 18.34 | 27.45 | 17.81 (17.60-18.06) | 1.06 (1.03-1.08) | 3 |
| Barcelona | DAV2 | 10 | px | 6.67 | 8.67 | 6.89 (6.83-6.95) | 0.89 (0.86-0.92) | 3 |
| Barcelona | DAV2 | 10 | bldg | 6.93 | 9.73 | 7.03 (7.01-7.05) | 0.96 (0.96-0.97) | 3 |
| Barcelona | DAV2 | 25 | px | 6.67 | 8.67 | 6.63 (6.58-6.67) | 1.02 (1.00-1.05) | 3 |
| Barcelona | DAV2 | 25 | bldg | 6.93 | 9.73 | 6.82 (6.71-6.90) | 1.04 (1.01-1.08) | 3 |
| SanDiego | DAV2 | 10 | px | 1.92 | 2.08 | 1.92 (1.88-1.94) | 1.03 (0.91-1.25) | 3 |
| SanDiego | DAV2 | 10 | bldg | 2.65 | 3.09 | 2.64 (2.57-2.68) | 1.02 (0.93-1.18) | 3 |
| SanDiego | DAV2 | 25 | px | 1.92 | 2.08 | 1.90 (1.89-1.93) | 1.11 (0.96-1.20) | 3 |
| SanDiego | DAV2 | 25 | bldg | 2.65 | 3.09 | 2.69 (2.67-2.73) | 0.90 (0.81-0.95) | 3 |
| NewYork | DA3 | 10 | px | 14.87 | 22.42 | 14.86 (14.50-15.15) | 1.00 (0.96-1.05) | 3 |
| NewYork | DA3 | 10 | bldg | 21.03 | 34.63 | 20.79 (20.28-21.14) | 1.02 (0.99-1.05) | 3 |
| NewYork | DA3 | 25 | px | 14.87 | 22.42 | 14.15 (14.03-14.27) | 1.09 (1.08-1.11) | 3 |
| NewYork | DA3 | 25 | bldg | 21.03 | 34.63 | 19.83 (19.65-20.03) | 1.09 (1.07-1.10) | 3 |
| Barcelona | DA3 | 10 | px | 8.57 | 9.22 | 7.58 (7.56-7.60) | 2.50 (2.47-2.53) | 3 |
| Barcelona | DA3 | 10 | bldg | 9.39 | 10.72 | 7.99 (7.92-8.10) | 2.06 (1.98-2.11) | 3 |
| Barcelona | DA3 | 25 | px | 8.57 | 9.22 | 7.33 (7.26-7.46) | 2.88 (2.69-2.99) | 3 |
| Barcelona | DA3 | 25 | bldg | 9.39 | 10.72 | 7.83 (7.74-8.02) | 2.18 (2.04-2.25) | 3 |
| SanDiego | DA3 | 10 | px | 2.15 | 2.26 | 2.47 (2.02-2.98) | -1.80 (-6.18-2.06) | 3 |
| SanDiego | DA3 | 10 | bldg | 3.07 | 3.53 | 3.05 (2.75-3.44) | 1.05 (0.20-1.69) | 3 |
| SanDiego | DA3 | 25 | px | 2.15 | 2.26 | 2.12 (2.03-2.26) | 1.26 (-0.01-1.98) | 3 |
| SanDiego | DA3 | 25 | bldg | 3.07 | 3.53 | 2.83 (2.75-2.97) | 1.51 (1.20-1.68) | 3 |

## Signed bias by true-height band, E1 / E2 / E3 (m)

E3 is the mean over draws. Bands by TRUE height.

| City | model | n | subset | all | 0-3 | 3-10 | 10-30 | >30 |
|---|---|---|---|---|---|---|---|---|
| NewYork | UNET | 10 | px | -3.4 / -12.1 / -4.5 | +1.8 / -0.0 / +1.8 | +4.0 / -6.5 / +3.2 | -3.8 / -19.9 / -5.4 | -22.9 / -48.6 / -27.3 |
| NewYork | UNET | 10 | bldg | -8.1 / -28.9 / -11.1 | +10.0 / -0.1 / +8.9 | +8.3 / -6.8 / +6.9 | -1.9 / -20.3 / -3.8 | -21.1 / -48.1 / -25.8 |
| NewYork | UNET | 25 | px | -3.4 / -12.1 / -4.1 | +1.8 / -0.0 / +1.7 | +4.0 / -6.5 / +3.8 | -3.8 / -19.9 / -4.5 | -22.9 / -48.6 / -25.8 |
| NewYork | UNET | 25 | bldg | -8.1 / -28.9 / -9.9 | +10.0 / -0.1 / +9.3 | +8.3 / -6.8 / +8.2 | -1.9 / -20.3 / -2.7 | -21.1 / -48.1 / -24.1 |
| Barcelona | UNET | 10 | px | -2.6 / -6.7 / -5.3 | +1.5 / +1.0 / +0.9 | -0.7 / -1.7 / -4.4 | -5.0 / -11.8 / -8.6 | -8.0 / -16.0 / -13.4 |
| Barcelona | UNET | 10 | bldg | -3.7 / -10.2 / -7.7 | +8.5 / +5.9 / +5.0 | -0.1 / -0.5 / -4.2 | -4.2 / -11.3 / -7.7 | -7.3 / -15.5 / -12.8 |
| Barcelona | UNET | 25 | px | -2.6 / -6.7 / -4.9 | +1.5 / +1.0 / +0.9 | -0.7 / -1.7 / -4.0 | -5.0 / -11.8 / -8.0 | -8.0 / -16.0 / -12.2 |
| Barcelona | UNET | 25 | bldg | -3.7 / -10.2 / -7.0 | +8.5 / +5.9 / +5.7 | -0.1 / -0.5 / -3.6 | -4.2 / -11.3 / -7.1 | -7.3 / -15.5 / -11.6 |
| SanDiego | UNET | 10 | px | -0.1 / -0.5 / -0.0 | +0.4 / +0.3 / +0.5 | -1.5 / -2.9 / -1.6 | -6.9 / -7.6 / -6.4 | +nan / +nan / +nan |
| SanDiego | UNET | 10 | bldg | +0.1 / -1.6 / -0.1 | +2.4 / +1.1 / +2.3 | -0.8 / -2.6 / -1.0 | -6.1 / -7.3 / -6.2 | +nan / +nan / +nan |
| SanDiego | UNET | 25 | px | -0.1 / -0.5 / -0.1 | +0.4 / +0.3 / +0.4 | -1.5 / -2.9 / -1.6 | -6.9 / -7.6 / -6.9 | +nan / +nan / +nan |
| SanDiego | UNET | 25 | bldg | +0.1 / -1.6 / -0.0 | +2.4 / +1.1 / +2.3 | -0.8 / -2.6 / -0.9 | -6.1 / -7.3 / -6.4 | +nan / +nan / +nan |
| NewYork | DAV2 | 10 | px | -2.6 / -8.0 / -2.6 | +2.1 / +0.9 / +2.0 | +5.4 / -1.8 / +4.1 | -2.5 / -11.9 / -2.7 | -20.5 / -37.2 / -19.7 |
| NewYork | DAV2 | 10 | bldg | -6.3 / -19.3 / -6.0 | +12.1 / +5.4 / +12.0 | +9.6 / -0.1 / +8.2 | -0.7 / -11.3 / -0.8 | -18.9 / -36.2 / -17.9 |
| NewYork | DAV2 | 25 | px | -2.6 / -8.0 / -2.5 | +2.1 / +0.9 / +1.8 | +5.4 / -1.8 / +3.9 | -2.5 / -11.9 / -2.6 | -20.5 / -37.2 / -18.8 |
| NewYork | DAV2 | 25 | bldg | -6.3 / -19.3 / -5.7 | +12.1 / +5.4 / +11.5 | +9.6 / -0.1 / +8.2 | -0.7 / -11.3 / -0.7 | -18.9 / -36.2 / -17.0 |
| Barcelona | DAV2 | 10 | px | -0.9 / -3.6 / -0.8 | +2.0 / +2.1 / +2.1 | +1.1 / +1.9 / +0.3 | -2.2 / -7.1 / -2.6 | -5.7 / -11.8 / -4.2 |
| Barcelona | DAV2 | 10 | bldg | -1.4 / -5.9 / -1.1 | +9.8 / +9.1 / +10.6 | +1.8 / +2.9 / +1.1 | -1.6 / -6.6 / -1.7 | -5.2 / -11.5 / -3.8 |
| Barcelona | DAV2 | 25 | px | -0.9 / -3.6 / -1.0 | +2.0 / +2.1 / +1.6 | +1.1 / +1.9 / -0.2 | -2.2 / -7.1 / -2.5 | -5.7 / -11.8 / -4.0 |
| Barcelona | DAV2 | 25 | bldg | -1.4 / -5.9 / -1.1 | +9.8 / +9.1 / +9.4 | +1.8 / +2.9 / +0.8 | -1.6 / -6.6 / -1.6 | -5.2 / -11.5 / -3.6 |
| SanDiego | DAV2 | 10 | px | -0.0 / +0.3 / +0.0 | +0.4 / +0.5 / +0.4 | -1.3 / -0.3 / -1.2 | -5.9 / -2.3 / -4.5 | +nan / +nan / +nan |
| SanDiego | DAV2 | 10 | bldg | +0.3 / +1.3 / +0.3 | +2.4 / +3.3 / +2.5 | -0.5 / +0.6 / -0.6 | -5.1 / -1.0 / -4.0 | +nan / +nan / +nan |
| SanDiego | DAV2 | 25 | px | -0.0 / +0.3 / +0.0 | +0.4 / +0.5 / +0.4 | -1.3 / -0.3 / -1.1 | -5.9 / -2.3 / -4.2 | +nan / +nan / +nan |
| SanDiego | DAV2 | 25 | bldg | +0.3 / +1.3 / +0.5 | +2.4 / +3.3 / +2.7 | -0.5 / +0.6 / -0.2 | -5.1 / -1.0 / -3.5 | +nan / +nan / +nan |
| NewYork | DA3 | 10 | px | -3.0 / -11.6 / -2.6 | +2.4 / +0.0 / +2.4 | +4.5 / -6.3 / +4.3 | -3.1 / -19.2 / -2.5 | -23.4 / -46.5 / -21.5 |
| NewYork | DA3 | 10 | bldg | -7.7 / -27.6 / -6.5 | +12.3 / +0.0 / +12.8 | +9.4 / -6.6 / +8.7 | -1.0 / -19.6 / -0.4 | -21.7 / -45.8 / -19.6 |
| NewYork | DA3 | 25 | px | -3.0 / -11.6 / -2.2 | +2.4 / +0.0 / +2.4 | +4.5 / -6.3 / +4.7 | -3.1 / -19.2 / -2.0 | -23.4 / -46.5 / -19.5 |
| NewYork | DA3 | 25 | bldg | -7.7 / -27.6 / -5.4 | +12.3 / +0.0 / +13.3 | +9.4 / -6.6 / +9.1 | -1.0 / -19.6 / +0.0 | -21.7 / -45.8 / -17.8 |
| Barcelona | DA3 | 10 | px | -1.9 / -4.0 / -0.6 | +2.1 / +1.9 / +2.6 | -0.3 / +3.3 / +1.9 | -3.9 / -7.9 / -2.3 | -7.8 / -13.2 / -6.1 |
| Barcelona | DA3 | 10 | bldg | -2.9 / -6.3 / -1.3 | +10.3 / +10.7 / +12.4 | +0.2 / +5.0 / +2.6 | -3.2 / -7.4 / -1.7 | -7.1 / -12.8 / -5.6 |
| Barcelona | DA3 | 25 | px | -1.9 / -4.0 / -1.2 | +2.1 / +1.9 / +2.0 | -0.3 / +3.3 / +0.5 | -3.9 / -7.9 / -2.9 | -7.8 / -13.2 / -5.9 |
| Barcelona | DA3 | 25 | bldg | -2.9 / -6.3 / -1.7 | +10.3 / +10.7 / +10.7 | +0.2 / +5.0 / +1.4 | -3.2 / -7.4 / -2.2 | -7.1 / -12.8 / -5.4 |
| SanDiego | DA3 | 10 | px | -0.1 / -0.5 / +0.6 | +0.4 / +0.2 / +1.0 | -1.6 / -2.6 / -0.4 | -7.1 / -6.2 / -4.4 | +nan / +nan / +nan |
| SanDiego | DA3 | 10 | bldg | -0.0 / -1.2 / +1.0 | +2.3 / +1.2 / +3.5 | -0.8 / -2.1 / +0.1 | -6.3 / -5.2 / -4.0 | +nan / +nan / +nan |
| SanDiego | DA3 | 25 | px | -0.1 / -0.5 / +0.4 | +0.4 / +0.2 / +0.7 | -1.6 / -2.6 / -0.5 | -7.1 / -6.2 / -4.4 | +nan / +nan / +nan |
| SanDiego | DA3 | 25 | bldg | -0.0 / -1.2 / +1.1 | +2.3 / +1.2 / +3.4 | -0.8 / -2.1 / +0.3 | -6.3 / -5.2 / -3.8 | +nan / +nan / +nan |

## Findings

- A few labelled tiles close most of the gap. Pixel rho with 10 tiles: UNET 0.90 / 0.42 /
  0.79, DAV2 0.96 / 0.89 / 1.03 (NewYork / Barcelona / SanDiego). With 25 tiles: UNET
  0.95 / 0.61 / 0.88, DAV2 1.08 / 1.02 / 1.11. Spread over draws is small except UNET
  Barcelona n=10 (0.22-0.59).
- The NewYork UNET collapse (E2 predicts about 0 m) is undone by 10 tiles (22.99 to 15.58 m,
  rho 0.90), so the source model's features still carry height; what failed was the mapping
  for that imagery, not the representation.
- DAV2 recovers faster and with less spread than UNET in every city; UNET Barcelona is the
  one setting where 25 tiles still leave about 40% of the gap.
- rho above 1 (DAV2 n=25) means source training plus a few target tiles beats local
  training alone. Caveat: 25 tiles is most of a local-train half (36 to 42 tiles, which
  overlap), so n=25 is not much less target data than E1.
- SanDiego's gap is small (DAV2 0.16 m, UNET 0.50 m), so its rho is noise-dominated
  (DAV2 range 0.91-1.25); do not read the SanDiego rho as a method difference.
- Above 30 m, few-shot brings the bias back to the in-domain level, not to zero: NewYork
  DAV2 -37.2 m (E2) to -18.8 m (E3, n=25) against -20.5 m (E1); UNET -48.6 to -25.8 against
  -22.9. The tall-building underestimate is partly a transfer effect and partly present
  even with local labels (G3).
- Recipe caveat: 1000 steps and lr one third of E1/E2 were fixed in advance without target
  validation and not tuned; only the seed-0 source model was fine-tuned.
