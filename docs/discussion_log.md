# Team discussion log

One-line verdict per point, in order. Add new points at the bottom.

## 2026-11-24: experiment planning

1. Baselines (HeightCLIP, THE Benchmark, train on German data, test Depth
   Anything elsewhere). Verdict: keep Depth Anything, but compare methods
   under our own DFC2023 leave-city-out protocol (U-Net, U-Net with bins,
   Depth Anything V2, RS3DAda zero-shot) instead of matching published
   HeightCLIP or THE Benchmark numbers; a German-data run is an optional
   recipe check only.

2. Weight-space programming (rikiyat.github.io/blog/weight-space-programming,
   experiments 4 and 5). Verdict: skip experiment 5 (writing image networks
   from scratch does not fit); keep a narrow experiment 4 analogue (LLM edits
   only the output head to fix tall-building underestimation, with a
   gradient-recalibration control) as an optional stretch after the
   baselines.

3. What the survey says about HeightCLIP and THE Benchmark. Verdict: both
   are praised for protocol, not scores. HeightCLIP for its 13-method
   controlled comparison (foundation models within 0.16 m in-domain, never
   tested across cities); THE Benchmark for the only reusable zero-shot plus
   1%/5% few-shot design (one group, synthetic source). Adopt HeightCLIP's
   question and THE Benchmark's few-shot protocol on DFC2023.

4. Why results from different papers cannot be compared. Verdict: splits,
   metric definitions (pixel, building-pixel or per building; ground mask;
   formulas), inputs, training recipes and target access all differ, and
   re-running one method under another protocol moves its error (1.698 to
   1.990 m for the ordinal network) by more than typical gaps between
   methods.

5. THE Benchmark in detail. Verdict: synthetic GTA V pretraining tested on
   five real targets zero-shot and with 1%/5% labels; zero-shot is poor and
   city-dependent, synthetic pretraining mostly helps few-shot. Borrow the
   design with fixed tile counts and repeated draws. Survey fix needed: its
   "2.7 to 17.6 m" zero-shot range quotes an Atlanta row where MAE (17.6)
   exceeds RMSE (14.57), which is impossible; also the module is
   "scale-deformable", not "scale-adaptive", convolution.

6. Added value over THE Benchmark. Verdict: real-to-real city split under
   one label process, in-domain references giving gamma and rho, height-band
   errors with signed bias, M1 vs M2 vs foundation model under one protocol,
   repeated few-shot draws with spread, released splits; we lack its
   synthetic pretraining and its scale.

7. HeightCLIP in detail (paper read in full). Verdict: AdaBins-style bin
   model (256 bins, EfficientNet-B5) plus CLIP interval prompts and
   reciprocal cross-attention; 13 models retrained, each trained and tested
   within Vaihingen, Potsdam or DFC2019 (about 39 in-domain runs, no
   transfer test); foundation models within 0.16 m; 5-seed spread about
   0.01 m; Vaihingen and Potsdam use the official ISPRS splits (DFC2019
   split not released); bin range set per dataset; "valid pixel" mask
   undefined (code excludes ground). Survey fix needed: Vaihingen input is
   near-infrared, red, green, so "RGB-only" is wrong for Vaihingen.

8. Did HeightCLIP study transferability? Verdict: no, in-domain accuracy
   only; it is our in-domain reference and an example of the gap the survey
   describes.

9. Suggested experiments. Verdict: fixed DFC2023 city split (targets
   NewYork, Barcelona, Rio, SanDiego, Brasilia; sources Berlin, Copenhagen,
   Portsmouth, NewDelhi, Sydney, SaoLuis; area-based halves with buffer),
   models UNET, BINS, DAV2, RS3D; E1 in-domain, E2 direct transfer (gamma),
   E3 few-shot 10 and 25 tiles over 3 draws (rho), E4 height bands and bias.
   Minimum viable: E1 + E2 + E4 with UNET, DAV2, RS3D. Full plan:
   docs/experiment_plan.md.

10. Teammate's Experiment Atlas (PDF, 26 Nov 2026, not in repo). Verdict:
    a separate study on a different protocol (DFC2019 Jacksonville to Omaha
    pilot; DFC2023 Berlin-only source, Copenhagen development, New York and
    San Diego sealed final; dual-head ResNet34 U-Net, partial HTC-DC, frozen
    DINOv3 ViT-S/16; few-shot = 17-parameter height-head only or 1 to 2
    parameter calibration; MAE on reference building pixels). It has no
    in-domain baseline, so no gamma or rho, and its numbers cannot be pooled
    with ours. Its "few-shot hurts New York" (15.47 to 17.11 m) is not in
    conflict with our full fine-tuning result (UNET 22.99 to 15.58 m pixel
    RMSE): different adaptation (head-only vs full), source (Berlin vs six
    cities) and metric. Worth borrowing: the 2-parameter affine calibration
    as a cheap E3 baseline. Team must pick one main protocol for the report.
