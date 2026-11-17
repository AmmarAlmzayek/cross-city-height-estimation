# DFC2023 per-city metadata check (step 1, desk research only)

Date: 2026-11-17. Nothing downloaded yet.

## Answer so far: probably no explicit per-city metadata

- Official baseline repo (AICyberTeam/DFC2023-baseline, track2) expects
  `DFC_Track_2/{train,val,test}/{rgb,sar,height}/P0001.tif` plus COCO jsons
  `buildings_only_{train,val,test}.json`. Filenames are sequential IDs. No
  city field is mentioned anywhere.
- IEEE DataPort page and GRSS contest page: say "17 cities, six continents",
  never name them, never mention per-tile location.
- Official val/test labels were never released. Every paper re-splits the
  public train set randomly (e.g. BuildMamba: 1417/178/178).

## Conflicting city counts

- Contest pages: 17 cities (likely Track 1 and 2 combined).
- arXiv 2308.02960: Track 2 has 11 cities, named: Berlin, Barcelona, Rio,
  Sydney, Brasilia, Copenhagen, New York, New Delhi, San Diego, Sao Luis,
  Portsmouth. Track 1 adds Tokyo, Addis Ababa, Jacksonville, Sao Paulo,
  Darwin, Suzhou (11 + 6 = 17). Does not say how cities were identified.
- arXiv 2510.27224: "1,773 images from 12 cities". Cites the challenge
  docs, no per-city breakdown.

## Still unknown, only answerable by downloading

1. Whether the GeoTIFFs keep a CRS / geotransform (would give city
   directly from coordinates).
2. Whether the COCO `images` entries carry any extra field beyond
   file_name, width, height, id.
3. Whether P-numbers are contiguous blocks per city.

## Fallbacks if all three fail

- Cluster tiles by appearance plus SAR/optical sensor stats, then label
  clusters by eye (11 cities is manageable). Error-prone, must be checked.
- Ask the organisers (GRSS IADF TC) for the tile to city mapping.

## How to get the data (manual, needs your IEEE account)

1. Log in at https://ieee-dataport.org and open the DFC2023 competition page:
   https://ieee-dataport.org/competitions/2023-ieee-grss-data-fusion-contest-large-scale-fine-grained-building-classification
2. Accept the contest terms, then download `track2.zip` (3.88 GB).
   The test zip is not needed: it has no labels.
3. Unzip into `data/raw/dfc2023/` (gitignored).
4. Run:
   `.venv/bin/python src/data/inspect_dfc2023.py data/raw/dfc2023`
   Output goes to the terminal and `results/dfc2023_inspect/tiles.csv`.

## Result after download (2026-11-17)

**Per-city metadata exists.** The desk research above was wrong on the key
point. Released Track 2 training tiles are named `SENSOR_City_lat_lon.tif`
(e.g. `GF2_Brasilia_-15.8652_-47.9337.tif`) and are georeferenced (UTM CRS).
Only the unlabelled validation tiles are anonymised (`P_0000.tif`, no CRS).
The baseline repo's `P0001.tif` naming was its own convention.

1773 labelled tiles (512 x 512), 11 cities. Height band shares are of
pixels >= 3 m. Full per-tile table: `results/dfc2023_inspect/tiles.csv`.

| City | Sensor | Tiles | >=3 m px | 3-10 | 10-30 | >30 | max m |
|---|---|---|---|---|---|---|---|
| Berlin | SV | 566 | 25.3% | 26.2% | 65.5% | 8.3% | 140.5 |
| Brasilia | GF2/SV | 246 | 15.0% | 85.5% | 14.5% | 0.0% | 29.0 |
| Copenhagen | SV | 216 | 40.3% | 19.2% | 79.5% | 1.2% | 76.1 |
| Portsmouth | SV | 151 | 29.6% | 64.6% | 34.0% | 1.4% | 72.5 |
| NewDelhi | GF2/SV | 131 | 18.9% | 18.5% | 72.3% | 9.2% | 183.2 |
| NewYork | SV | 108 | 43.1% | 7.4% | 55.9% | 36.7% | 144.9 |
| SanDiego | SV | 108 | 22.1% | 97.6% | 2.4% | 0.0% | 17.4 |
| Rio | SV | 93 | 32.9% | 33.6% | 41.8% | 24.6% | 148.5 |
| Barcelona | SV | 90 | 59.1% | 13.3% | 66.2% | 20.5% | 84.7 |
| Sydney | SV | 34 | 32.4% | 25.2% | 63.8% | 11.0% | 71.9 |
| SaoLuis | SV | 30 | 49.0% | 79.5% | 20.0% | 0.6% | 44.3 |

Over all pixels: 70.9% are 0-3 m, 3.0% above 30 m. SV = SuperView-1 (0.5 m),
GF2 = Gaofen-2 (0.8 m).

Things to check before training:
- Berlin is 32% of tiles; Sydney and Sao Luis have about 30 each.
- Brasilia and New Delhi mix two sensors (GSD shift inside one city).
- New Delhi max of 183 m looks high; check for stereo artefacts.
- Share of label pixels >= 3 m that fall outside the COCO building outlines:
  Barcelona 13%, Portsmouth 19%, NewYork 18%, Brasilia 20%, SaoLuis 24%,
  Rio 30%, SanDiego 30%, Berlin 33%, NewDelhi 35%, Copenhagen 41%,
  Sydney 42%. Trees, missing outlines or misalignment, not yet separated.
  Some tiles (e.g. Stuyvesant Town, New York) show trees at 0 m, so the
  label is not a consistent nDSM across cities.
