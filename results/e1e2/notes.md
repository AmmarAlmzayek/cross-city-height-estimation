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
