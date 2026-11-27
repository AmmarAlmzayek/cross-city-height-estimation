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
