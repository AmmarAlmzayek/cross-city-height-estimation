# Phase A — DFC2023 Track 2 feasibility, after nested train.zip inspection

**Evidence status:** Direct audit of the original 4,161,902,788-byte `track2.zip`, its nested `track2/train.zip`, COCO training annotations, and a bounded sample of training TIFFs. Full pixel-label and image-overlap inspection remains pending.

## 1. Confirmed training-set structure

- Nested `train.zip`: 5,319 TIFFs, exactly 1,773 each of `rgb/`, `dsm/`, `sar/`.
- Training annotations: `track2/buildings_only_train.json`, 1,773 training-image references, 125,153 building polygons, 1 category (`building`).
- **Every one of the 1,773 RGB stems matches a DSM stem and a COCO image record.** No unmatched stems.
- RGB samples: 512×512×3, uint8; DSM samples: 512×512×1, float32; sampled TIFFs have UTM CRS and projected affine transforms with 0.5m pixel GSD.
- A matching sampled Brasilia RGB and DSM TIFF share the same affine transform and EPSG code. This must be checked for all 1,773 pairs.
- Sample DSMs contain mostly zeros, with selected positive maximum heights from 9.2m to 65.3m; the underlying range is heterogeneous. These are NOT representative city-level summary statistics.
- Outer `track2/val/` contains 579 RGB and 579 SAR TIFFs, but no height labels in the downloaded archive. **Do not treat original competition val as labeled evaluation.**

## 2. Training cities

| City | RGB + DSM images | Building polygons | Sensor filename prefixes |
|---|---:|---:|---|
| Berlin | 566 | 22,232 | SV 566 |
| Brasilia | 246 | 9,864 | GF2 47 / SV 199 |
| Copenhagen | 216 | 15,136 | SV 216 |
| Portsmouth | 151 | 19,360 | SV 151 |
| NewDelhi | 131 | 5,924 | GF2 15 / SV 116 |
| NewYork | 108 | 12,053 | SV 108 |
| SanDiego | 108 | 9,390 | SV 108 |
| Rio | 93 | 8,836 | SV 93 |
| Barcelona | 90 | 11,762 | SV 90 |
| Sydney | 34 | 951 | SV 34 |
| SaoLuis | 30 | 9,645 | SV 30 |
| **Total** | **1,773** | **125,153** | |

**Important:** The DFC2023 collection is described as 17 cities overall, but the released labeled Track 2 train archive has **11 filename-identified cities**. This is the actual eligible pool for supervised holdout experiments in the downloaded files.

## 3. Decision

**Conditional go — proceed to a complete quality/geographic audit, but not yet to a frozen split or GPU training.** Sufficient cities and exactly matched RGB/DSM/mask sources make the dataset a strong candidate for controlled cross-city studies. The sampled rasters include meaningful spatial metadata not present in original DFC2019 Track 1.

The remaining necessary tests are: decode/check all 1,773 RGB and DSM pairs; verify same size/CRS/affine transform; quantify zero and invalid height within rasterized *reference* building polygons, per city; analyze height tails (10/20/40m); and measure within-city image overlap to design independent source validation. DSM zeros in annotated buildings may indicate missing labels OR legitimate low-height/registration ambiguity; do not drop them automatically. We must report positive-building versus all-building metric conventions, and preserve an untampered final target-city test.

## 4. Provisional experimental direction (NOT FROZEN)

Start with a *single source city* having enough labeled images to train and geographically separate source validation (Berlin, 566 images, is a candidate). Use a separate development city for choosing adaptation methodology, and reserve at least two geographically distant **held-out final target cities** with zero target labels exposed to model development. Prefer same sensor family (`SV`) for the principal city-shift comparison; test GF2/SV mixed cities as a separately labeled sensor-shift condition. Sample labeled few-shot tiles from the target **adaptation partition** only, never from the final target test partition; spatial buffering/checks are required even within a held-out city.

No model, training or test-selection choices are approved by this provisional report.
