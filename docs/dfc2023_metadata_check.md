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
