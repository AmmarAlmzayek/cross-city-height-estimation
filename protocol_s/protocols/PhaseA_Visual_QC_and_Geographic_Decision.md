# Phase A — DFC2023 visual-label review and locked geographic roles

23 November 2026. **Dataset/manifests are frozen for experimental design; architecture, adaptation learning rules, and training hyperparameters are NOT yet frozen.**

## Evidence inspected

- `track2.zip` verified in original Google Drive. Nested Track 2 training ZIP: 1,773 paired 512×512 three-channel RGB and single-channel nDSM TIFFs, matching COCO building image records across 11 cities.
- Full CPU QC of all 1,773 paired rasters found zero unreadable pairs, zero raster shape/CRS/transform mismatches; each at 0.5m/pixel. This establishes grid correspondence **not perfect roof-edge coregistration**.
- Visual check of 12 deliberately selected panels (representative and high-zero-height per city) for Berlin, Copenhagen, New York, San Diego, Brasília, and Sydney. Selection oversamples height anomalies and is not a random 12-image quality estimate.

## Visual observations (direct inspection of exported four-panel RGB/nDSM/COCO/zero-height maps)

1. **Berlin, representative**: projected building silhouettes and COCO outlines generally correspond with visible roofs, but thin/partial zero nDSM bands exist at some roof boundaries. Representative 10.1% zero-in-footprint.
2. **Berlin, high-zero**: roofs/dense small buildings visible in RGB and polygon footprints but nDSM almost entirely zero; 80.0% zero within annotated building footprints. This sample cannot be treated as reliable zero-height building truth.
3. **Copenhagen, representative**: broad structures/roof silhouettes and reference heights correspond; 14.0% zero-in-footprint, mainly along boundaries and fragmented internal roof features.
4. **Copenhagen, high-zero**: large, clearly roof-shaped annotated areas have missing/zero nDSM height (36.9% inside polygons); avoid supervising height=0 at these pixels.
5. **New York, representative**: tall-building contours are present and generally aligned; substantial buildings have zero-reference patches/boundary differences (11.9%).
6. **New York, high-zero**: substantial annotated roof regions are zero in the nDSM despite plausible buildings in RGB; 36.2%. This could bias tall-building learning/evaluation if zeros were treated as ground truth.
7. **San Diego, representative**: predominantly low-rise residential structures; polygons broadly map to roofs, with missing/boundary zero-height pixels (15.8%).
8. **San Diego, high-zero**: 38.5% zero-in-footprint, with plausible roofs/annotations and local zero-height holes. Some outlines appear less precise in vegetated areas.
9. **Brasília, representative**: RGB/nDSM building groups broadly correspond; 5.9% zero inside polygons.
10. **Brasília, high-zero**: 100% of the sampled annotated building pixels have zero reference height despite visible structures. Flag as unusable for positive-height regression but still potentially usable for COCO segmentation. (This city is not in the four-city core study.)
11. **Sydney, representative**: large waterfront structures broadly correspond, but some substantial footprint strips have zero reference heights (26.3%).
12. **Sydney, high-zero**: image is mostly water/landscape and has very little building footprint area; ~89.3% zero inside the small visible annotated building regions. This high fraction needs context; not evidence that the entire Sydney reference product fails.

**Visual verdict:** CONDITIONAL PASS for building-height research with a declared valid-height mask. None of the 12 shows an unmistakable global RGB-to-nDSM displacement that would force dataset rejection. Nonetheless local missing height, irregular footprints, and coarse/blurred nDSM boundaries are visually apparent. The sample cannot certify all 1,773 pairs.

## Locked dataset protocol (v1)

- Source **Berlin**: 395 source-train / 118 source-validation, 53 excluded by spatial buffer.
- Development **Copenhagen**: 86 target adaptation / 80 target evaluation, 50 excluded by buffer.
- Final unseen evaluation target A **New York**: 36 target adaptation / 48 fixed test, 24 excluded by buffer.
- Final unseen evaluation target B **San Diego**: 36 target adaptation / 72 fixed test, 0 excluded.
- Each source/adaptation vs source-val/dev-eval/final-test pair is verified **≥512m edge-to-edge**, with observed minima 588m (Berlin), 588m (Copenhagen), 624m (NYC), 535m (San Diego).
- All four cities use the **SuperView (SV)** sensor. The additional GF2 imagery is not mixed into core transfer tests.
- Within a retained area 512×512-pixel images overlap; adaptation selection orders are nested across budgets 1/5/10/25 and favor incremental unique area. Report both raw patch count and unique labeled square kilometers.
- Five fixed adaptation seeds: 154, 271, 389, 523, 701. `shot_manifests/` has 60 immutable city×seed×budget definitions (Copenhagen, New York, San Diego × 5 × 4).
- No training or inference has occurred on any DFC2023 target data. Entire final-test footprints are restricted to reporting after all training choices are made.

## Height-label rules (predeclared)

- Segmentation targets: COCO building footprint binary mask (whether nDSM positive or zero).
- Height-regression training and raw-height evaluation: `COCO_mask & np.isfinite(nDSM) & (nDSM>0)`. Zero inside annotated footprints is **missing/ambiguous height**, *not* negative building segmentation class and not a valid height of zero meters.
- Report per-city count/fraction of excluded footprint-zero pixels, possible polygon skips, and an all-city QC appendix.
- Keep nDSM heights in meters; do not clip at the **60m figure visualization range**; New York and Berlin heights are observed above 100m.
- Sensitivity: report separate performance on lower-QC-noise subset vs full positive-height mask, using a predeclared zero-in-footprint fraction threshold; do not select masks after seeing test model errors.
- The primary evaluation aggregation should handle overlapping test imagery via deterministic geographic de-duplication or an area-weighted mosaic; also report equal-image and city-level metrics for transparency. Do not treat overlapping images as independent observations for confidence intervals.
- Other required metrics: MAE, RMSE, signed bias, height bands, source-median constant prediction, segmentation F1/IoU, RGB-only end-to-end evaluation. Distinguish oracle-mask raw height metrics from RGB-only system metrics.

## Research validity boundaries

The full-dataset QC has inspected height labels (including future final-test labels) for dataset integrity and city selection. **Do not describe those labels as literally never inspected.** They have **not** been used to train a model, choose a checkpoint, or inspect prediction errors. Freeze the core architecture/optimization plan using Berlin train/val + Copenhagen dev before making any model predictions on New York/San Diego final-test subsets. Do not adapt method choices after studying target test errors.

This dataset provides reference stereo nDSM, unlike the prior DFC2019 LiDAR labels; direct cross-dataset MAE rankings are inappropriate without discussing differences in reference uncertainty.

## Current gate

**Phase A geographic/label protocol complete.** Phase B: choose reproducible source-model recipe, run source training only in Berlin, develop few-shot methods on Copenhagen, and preserve New York/San Diego final-test for final frozen reporting.
