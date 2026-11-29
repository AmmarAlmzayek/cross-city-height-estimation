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

## 2026-11-29: report

11. How to combine the teammate's Experiment Atlas with our benchmark.
    Verdict: one main protocol (ours: 6 sources, 5 targets, E1 so gamma and
    rho exist); the Atlas enters as a protocol-sensitivity case in the
    Discussion (same New York question, different source, model, adaptation
    and metric, opposite few-shot direction), shown as within-protocol
    before/after changes, never as scores side by side with ours. Its
    Copenhagen result (2-parameter affine beats 17-parameter head) is cited
    as agreeing with our cheap-calibration baseline. The only way to put
    numbers on one scale is to run its frozen Berlin checkpoints on our
    target test halves with our evaluator; optional, only if done today.

12. Call the Atlas a "pilot study" or a separate experiment? Verdict:
    neither. Not a pilot: it ran in parallel (dated 26 Nov, after our plan of
    24 Nov) and only the affine baseline was borrowed, so "pilot" would
    misstate the history and undersell its sealed test. Not an experiment
    section: its numbers share no protocol with ours and would invite
    ranking. Present it as a parallel study with its own protocol (short
    section after Results); it becomes a real
    experiment row only if its Berlin checkpoint is scored on our test halves.

13. Narrate the Atlas as a pilot anyway? Verdict: no claim that it shaped
    the benchmark design (only the affine baseline came from it). Instead
    give it equal billing as one of two team studies: Study A (Atlas,
    single-source Berlin, sealed New York and San Diego test, head-only
    adaptation) and Study B (leave-city-out benchmark), its own section of
    about 0.6 page.

14. Two-studies layout reads as uncoordinated work. Verdict: one project,
    two protocols on the same data, results organised by research question
    (gap, few-shot, where the error sits, backbone), each question answered
    under both protocols in labelled paragraphs, directions compared, scores
    never pooled. Common ground stated up front (DFC2023, New York and San
    Diego targets, RGB only, fixed label budgets with repeats, frozen splits,
    no target data for selection). No claim that one protocol shaped the other.

15. Releasing trained weights. Verdict: Hugging Face, the four seed-0 E2
    source models (UNET, BINS, DAV2, DA3, about 950 MB); each keeps its base
    model's license (DAV2 CC-BY-NC-4.0, DA3 Base Apache 2.0, UNET/BINS from
    ImageNet ResNet-34). Weights only, no DFC2023 data. Ammar creates the
    account; upload only after an explicit go. DFC2023 terms also require
    citing Huang et al. 2022 (UBC) and the DataPort entry, plus an
    Acknowledgement section (added to report/draft.tex).

16. Report review, Introduction: gamma and rho had no formula there.
    Verdict: formulas stay in Section IV-E (Eqs. 1 and 2); the Introduction
    names the equations and gives their plain meaning (gamma = 1 no loss,
    rho = 1 gap fully closed).

17. Report review, Introduction: research questions were only implied.
    Verdict: RQ1 to RQ5 listed in the Introduction; the five Results
    subsections are tagged RQ1 to RQ5.

18. Report review, Introduction: RQs and contributions. Verdict: keep both;
    RQs state the questions, contributions state the deliverables and point
    to the RQs. Added split files, code and weights as contribution 5.

19. Report review, Introduction: result numbers. Verdict: no result numbers
    in the Introduction; the Protocol S vs L head-only contrast paragraph is
    dropped (contribution 4 and Section VII carry it, with the model and
    metric caveats: DAV2 pixel RMSE vs U-Net building-pixel MAE).

20. Report review, RQ3 (LLM weight edits). Verdict: name it weight-space
    programming (WSP), no citation for the term; lead with what works (New
    York: 10 of 18 final edits beat the gradient fit, median 14.75 m vs
    15.45 m, best 14.46 m vs ceiling 14.05 m), then the feedback mechanism,
    then the limits (disastrous tail, Barcelona never beats the fit).

21. Protocol S code in the repo. Verdict: added as protocol_s/ (notebooks
    with outputs, Phase A scripts, frozen splits, protocol notes), without
    the duplicate code exports, the inner zip or the Google Drive links;
    one README covers both protocols. Its result JSONs are not in the
    bundle yet.
