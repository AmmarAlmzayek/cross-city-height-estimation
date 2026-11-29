"""Build the E3 few-shot table and rho per target city.

Inputs (additive per-tile sums, src/eval/height_metrics.py):
- results/e3/[dav2_]e3_<City>_n<n>_d<d>/tiles.csv  E2 source model (seed 0) fine-tuned
  on n tiles of the target's local-train half, draw d
- results/e1e2/[dav2_]e2_source_s0/tiles.csv        the model E3 starts from
- results/e1e2/[dav2_]e1_<City>_s*/tiles.csv        in-domain reference, seed mean

rho = (RMSE(S to T) - RMSE(adapted)) / (RMSE(S to T) - RMSE(T to T)), with
RMSE(S to T) from the seed-0 source model that E3 fine-tunes, RMSE(T to T) the
E1 seed mean. rho = 1 means the few-shot model matches local training on the
full local-train half; rho < 0 means fine-tuning made it worse.

Usage: .venv/bin/python -m src.eval.e3_table
Writes results/e3/{cities.csv, summary.md}.
"""

from __future__ import annotations

import csv
import re
import statistics as st
from pathlib import Path

from src.data.dataset import read_split
from src.eval.e1e2_table import load
from src.eval.height_metrics import BANDS, summarise

TARGETS = ["NewYork", "Barcelona", "SanDiego"]
MODELS = {"UNET": "", "DAV2": "dav2_", "DA3": "da3_"}
E1E2, RES, SPLITS = Path("results/e1e2"), Path("results/e3"), Path("configs/splits")


def city_stats(path: Path, city: str) -> dict:
    test = set(read_split(SPLITS / f"{city}_test.txt"))
    rows = [r for r in load(path) if r["tile"] in test]
    assert len(rows) == len(test), (path, city, len(rows))
    return {(sb, b): summarise(rows, sb, b) for sb in ("px", "bldg") for b in BANDS}


def main() -> None:
    long_rows, md_rows, band_rows = [], [], []
    for model, pre in MODELS.items():
        for city in TARGETS:
            e2 = city_stats(E1E2 / f"{pre}e2_source_s0/tiles.csv", city)
            e1s = [city_stats(p, city) for p in sorted(E1E2.glob(f"{pre}e1_{city}_s*/tiles.csv"))]
            for n in (10, 25):
                draws = [city_stats(p, city) for p in sorted(RES.glob(f"{pre}e3_{city}_n{n}_d*/tiles.csv"))]
                if not draws:
                    continue
                for subset in ("px", "bldg"):
                    r2 = e2[(subset, "all")]["rmse"]
                    r1 = st.mean(e[(subset, "all")]["rmse"] for e in e1s)
                    r3 = [d[(subset, "all")]["rmse"] for d in draws]
                    rho = [(r2 - x) / (r2 - r1) for x in r3]
                    md_rows.append(f"| {city} | {model} | {n} | {subset} | {r1:.2f} | {r2:.2f} | "
                                   f"{st.mean(r3):.2f} ({min(r3):.2f}-{max(r3):.2f}) | "
                                   f"{st.mean(rho):.2f} ({min(rho):.2f}-{max(rho):.2f}) | {len(draws)} |")
                    for i, d in enumerate(draws):
                        for band in BANDS:
                            long_rows.append({"city": city, "model": model, "tiles": n, "draw": i, "subset": subset,
                                              "band": band, **{k: round(v, 6) for k, v in d[(subset, band)].items()}})
                    cells = []
                    for band in BANDS:
                        b1 = st.mean(e[(subset, band)]["bias"] for e in e1s)
                        b3 = st.mean(d[(subset, band)]["bias"] for d in draws)
                        cells.append(f"{b1:+.1f} / {e2[(subset, band)]['bias']:+.1f} / {b3:+.1f}")
                    band_rows.append(f"| {city} | {model} | {n} | {subset} | " + " | ".join(cells) + " |")
    with (RES / "cities.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(long_rows[0]))
        w.writeheader()
        w.writerows(long_rows)
    md = ["# E3 few-shot results, UNET and DAV2 on DFC2023 target test halves", "",
          "Protocol: the E2 source model (seed 0, six source cities) fine-tuned on n tiles drawn at",
          "random from the target's local-train half (configs/splits/fewshot/, 3 draws per n),",
          "tested on the target's test half (256 m buffer). Recipe fixed in advance, no target",
          "validation: 1000 steps, warmup 50, cosine, effective batch 8, L1 on raw metres, fp16,",
          "learning rate one third of the E1/E2 rate (UNET 1e-4, DAV2 1.7e-5 head, 0.1x backbone).",
          "Setting: adaptation WITH target labels (n labelled tiles), reported apart from direct",
          "transfer (E2). Tiles overlap about 2x, so n tiles cover less than n distinct tiles of ground.",
          "", "## RMSE and rho", "",
          "E1 = local training on the full local-train half (seed mean). E2 = the seed-0 source model",
          "E3 starts from. E3 and rho: mean over draws (min-max). rho = (E2 - E3) / (E2 - E1).", "",
          "| City | model | n | subset | E1 RMSE | E2 RMSE | E3 RMSE | rho | draws |",
          "|---|---|---|---|---|---|---|---|---|", *md_rows,
          "", "## Signed bias by true-height band, E1 / E2 / E3 (m)", "",
          "E3 is the mean over draws. Bands by TRUE height.", "",
          "| City | model | n | subset | " + " | ".join(BANDS) + " |", "|---|---|---|---|" + "---|" * len(BANDS),
          *band_rows]
    notes = RES / "notes.md"
    if notes.exists():
        md += ["", notes.read_text().rstrip()]
    (RES / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
