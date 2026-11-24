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
