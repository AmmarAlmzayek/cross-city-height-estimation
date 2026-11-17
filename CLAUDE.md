# Project context

## Who and what

MSc Machine Learning student, American University of Sharjah.
This repo is the course project for Advanced Computer Vision (Fall 2026),
built on a survey paper written with two teammates.

Project deadline: Nov 29, 2026.

The survey PDF lives in `docs/` and should be read before doing anything
substantive. Everything below is a summary of it.

## The survey it builds on

Title: Cross-City Generalization and Transfer Learning for Building-Height
Estimation from Optical Remote-Sensing Imagery: A Survey

It reviews 56 papers on predicting building height from a single optical
satellite or aerial image, and asks what stops those models working in a
city they were not trained on.

Two-axis taxonomy, every paper gets one label on each axis:

Axis M, what the model outputs:
- M1 continuous dense regression, one height value per pixel (30 papers)
- M2 distribution-aware, pixels sorted into height bands or ordinal classes,
  built to stop the model underestimating rare tall buildings (14)
- M3 instance and offset, one height per building, or height derived from
  the roof-to-footprint displacement in an angled view (8)
- M4 geometric, height from a shadow or view-angle formula (4)

Axis T, where knowledge beyond in-domain labels comes from:
- T1 pretrained depth or foundation prior (5)
- T2 synthetic-to-real (4)
- T3 unsupervised domain adaptation, unlabelled target images (2)
- T4 unlabelled or unpaired data (3)
- T5 cheaper or fewer target labels (4)
- T0 none (38)

## Key findings the project follows from

- Only 11 of 56 papers test on a held-out city, dataset or resolution.
  10 of those 11 are papers whose method is itself a transfer method.
- The transfer gap is large where measured: Potsdam to Vaihingen triples
  RMSE, 2.032 m in-domain against 6.564 m transferred.
- Results cannot be pooled. Only two source-target settings appear in more
  than one paper, and three of those come from one research group.
- Reported numbers are not comparable even within one dataset. Four papers
  report relative error on Vaihingen from 0.185 to 0.314.
- Gap G2: no M2 paper has ever been combined with T2 or T3. The models built
  for the long tail have never met the methods built for transfer.
- Gap G3: no paper reports error by height band after a change of city.

Two metrics defined in the survey, to be reported in any experiment here:
- gamma = RMSE(source to target) / RMSE(target to target).
  How many times worse naive transfer is than training locally.
- rho = (RMSE(source to target) - RMSE(adapted))
        / (RMSE(source to target) - RMSE(target to target)).
  The fraction of the available gap an adaptation method closes.

## The project

Two candidate directions, not yet settled. The early experiments are meant
to decide between them on evidence.

Direction 1, leave-city-out benchmark. DFC2023 contains 17 cities labelled
by a single process (nDSMs from Gaofen-7 and WorldView stereo, about 2 m
GSD). Five papers in the corpus use it and none splits it by city. Train on
some cities, test on the held-out ones, report gamma and rho.

Direction 2, long-tail models under shift. Give an M2 (bin-based) model a
transfer strategy and report error by height band, before and after a change
of city. Addresses gaps G2 and G3.

Current plan is direction 1 as the core with a slice of direction 2 inside
it: split DFC2023 by city, run models across the split, report error by
height band.

## Next steps, in order

1. Download DFC2023 and check whether the public release carries per-city
   metadata. Everything rests on this. Also pull the height distribution per
   city, which decides what a meaningful split looks like.
2. Get one model with public code running in-domain on a few DFC2023 cities
   and roughly reproduce its published number. Candidates from the corpus:
   Depth2Elevation, HTC-DC Net.
3. First real experiment: train on some cities, test on held-out ones,
   compute gamma. If gamma is near 3 the effect is real; if near 1, transfer
   within DFC2023 is easy and the direction needs rethinking.
4. Bucket test pixels by true height (0-3, 3-10, 10-30, above 30 m) and
   report error per bucket, before and after the city change. Cheap once
   step 3 runs, and it probes direction 2.

Sequenced so the cheap checks can kill the plan before the expensive ones.

## Open questions

- Where training will run. Local GPU or the AUS cluster. Not yet decided,
  and it changes the setup.
- Whether DFC2023 per-city metadata is actually in the public release.
- Whether the repo is solo or shared with the two teammates.

## Terms used throughout

- nDSM: normalized digital surface model. Height above the ground beneath,
  per pixel. DSM minus DTM. Mostly zeros, since most of an image is ground,
  which is why depth-borrowed metrics (Rel, delta_k, RMSE_log) need ground
  pixels masked.
- GSD: ground sample distance. How much ground one pixel covers. The corpus
  spans 5 cm to 4.75 m.
- LoD-1: level of detail 1. A building as a footprint extruded to one
  height, a box. No roof shape.
- Off-nadir: the sensor looking at an angle rather than straight down. The
  roof appears displaced from the footprint, and the displacement carries
  height information.

## Working preferences

- No em dashes or en dashes in drafted text.
- Explain technical terms rather than assuming they land.
- Keep responses concise, avoid walls of text.
- Be critical. If an approach is weaker than it looks, say so directly.
