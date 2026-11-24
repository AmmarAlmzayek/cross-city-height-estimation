# Candidate datasets

From the survey (Section IV, Table IV) plus a quick check of each release.
"City split" means: can we train on some cities and test on others inside
one dataset, so the label process stays fixed (survey Sections IV and IX-C).

| Dataset | Imagery | Height label | Cities | City in files? | Access | Use for us |
|---|---|---|---|---|---|---|
| DFC2023 Track 2 | SuperView-1 / Gaofen-2 optical (0.5 to 0.8 m) + Gaofen-3 SAR | Satellite stereo nDSM, ~2 m | 11 in Track 2 (17 incl. Track 1) | Probably not (tiles named P0001...) | IEEE DataPort login, contest T&C | Core leave-city-out set, if city can be recovered |
| DFC2019 / US3D | WorldView-3, 0.3 m, RGB + 8-band MSI | Airborne LiDAR AGL | 2 (Jacksonville, Omaha) | Yes, JAX_ / OMA_ prefix | IEEE DataPort, T&C | Second cross-city setting; survey names JAX to OMA |
| GeoNRW | Aerial, resampled to 1 m | LiDAR elevation ("DEM", check if DSM or nDSM) | Several NRW cities | Yes, per-city folders (per TorchGeo) | Open, CC-BY-4.0 | Cheapest first test of the pipeline |
| GAMUS | Aerial RGB, 1024 px tiles | LiDAR nDSM | 5 US cities | Unknown | Unknown | Possible extra target; used by DDRA |
| Potsdam / Vaihingen | Aerial, 5 / 9 cm | DSM by image matching | 1 each | n/a | ISPRS, free | Cross-dataset sanity check; reported gamma is 3.2 (Zhao et al.) or 1.72 (Amirkolaee and Arefi) |
| Enschede | Aerial, 25 cm | Dutch national nDSM | 1 | n/a | Via AHN + aerial | Unseen target only |
| DFC2018 | Airborne, Houston | Airborne survey | 1 | n/a | IEEE DataPort | Not useful for cross-city |
| GBH | Multi-city | Building-height products (noisy) | Many | Likely | Released with Chen et al. | Label noise confounds shift (G5) |
| SynRS3D / GTAH | Synthetic | Exact | 6 city styles (SynRS3D) | Yes | Public | T2 source for direction 2 (gap G2) |

## Caveats

- DFC2023: label GSD (~2 m) is coarser than the image (0.5 m), and HGDNet
  reports misalignment between image, nDSM and footprints.
- US3D: several images per tile from different dates and angles. Split by
  tile and city, never by image, or the same ground leaks across the split.
- Mixing datasets changes the label source with the city. Keep every
  city split inside one dataset.
