# Phase A / Step 1 — DFC2023 and THE Benchmark feasibility note

Status: **provisional, public-document audit only**. No DFC2023 source archives have been inspected in Colab yet. No datasets, cities or train/test splits are approved for new training.

## Goal and non-negotiable constraints

Test RGB-only building-height models for zero-shot and few-shot transfer on new city-disjoint targets. Reference heights and footprint masks are training/evaluation labels, never model inputs. The original DFC2019 Jacksonville-to-Omaha test has already been examined, so a new independent geographic final test is needed for newly designed adaptation methods.

## DFC2023 Track 2: public evidence

- Official GRSS contest: https://www.grss-ieee.org/community/technical-committees/2023-ieee-grss-data-fusion-contest/
- IEEE DataPort: https://ieee-dataport.org/competitions/2023-ieee-grss-data-fusion-contest-large-scale-fine-grained-building-classification
- 17 cities are asserted for the **overall collection**. Do not assume 17 labeled, city-identified Track 2 training cities. A secondary participant paper names 11 cities in a Track 2 subset; this needs raw-data verification: https://geomundus.org/2023/docs/DATA%20FUSION%20FOR%20MULTI-TASK%20LEARNING%20%20-%20Saad_Arioluwa.pdf
- Official source: SuperView-1 optical 0.5 m, Gaofen-2 optical 0.8 m, Gaofen-3 SAR 1 m; stereo Gaofen-7 and WorldView 1/2 height references ~2 m. Use only optical RGB as input. This changes sensor, reference generation, and GSD relative to DFC2019 (LiDAR labels). Therefore JAX→DFC23 is a **cross-dataset plus cross-city** test, not an isolated city effect.
- Official competition training images have building and nDSM references; original validation and test images **withhold** references. Do not regard their labels as available merely because the competition is archived.
- Third-party format guide: https://github.com/TangToutou/2023-IEEE-GRSS-DATA-FUSION-CONTEST (512x512 RGB/height TIFF, COCO annotations, archive organization). Need verify actual files upon download.
- Independent quality audit: https://github.com/ahmad-naghavi-ozu/DFC2023-annotation-issue reports 9063/125153 building footprints (7.2%) with zero height and 1509/1773 images affected in its audited data. This is a caution, **not yet validated against our copy**; causes are hypotheses. Do not globally replace zero with valid height or silently discard affected images.

## THE Benchmark fallback

- https://thebenchmarkh.github.io/
- University-hosted mediaTUM record: https://mediatum.ub.tum.de/1662763; public archive 26 GB total across two files, listing synthetic and real-world data plus four existing datasets.
- Designed for zero-shot and few-shot **cross-dataset** transfer; attractive if DFC23 lacks defensible city labels and geo identifiers. Cross-dataset transfer confounds city with sensor/GSD and reference differences; report it separately.

## Gates before committing GPU resources

1. Accessible actual RGB+height files with legal reuse terms; log archive names, byte sizes and checksums.
2. City identity available for each labeled training example via trustworthy metadata/crosswalk; sufficient labeled examples in at least three city-disjoint roles (source, development, final test).
3. Geospatial footprints/CRS or credible provenance enabling non-overlapping city or geographic blocks; report unverified physical buffers honestly.
4. Verify height unit, nDSM semantics, no-data, zero/negative anomalies, RGB/height coregistration and image GSD; sample QA by city and sensor.
5. Freeze selection and test access before experiment design; record masks, per-tile/per-pixel and end-to-end metrics.

## Decision

DFC2023 is promising but **not approved** yet: city-level label availability, train-city coverage, georeferencing and height-label quality must be empirically checked. THE Benchmark is a downloadable fallback, not automatically a better city-disjoint test.

## Next operational step (Colab CPU)

Obtain the official DFC2023 training archives through IEEE DataPort, then place them in `Advanced CV - Building Height Estimation/datasets/DFC2023/` under the *original shared folder*. The `phaseA_dfc2023_inspect.py` script scans archive member paths and any extracted RGB/height/COCO metadata without training or predicting. Do **not** download original validation/test data for supervised evaluation unless label access is separately verified.
