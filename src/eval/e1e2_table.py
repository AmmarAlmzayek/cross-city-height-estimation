"""Build the E1 / E2 results table and gamma per target city.

Inputs (all additive per-tile sums, see src/eval/height_metrics.py):
- results/e1e2/[<model>_]e1_<City>_s<seed>/tiles.csv  trained on the city's local-train half
- results/e1e2/[<model>_]e2_source_s<seed>/tiles.csv  trained on the six source cities
  (no prefix = UNET, dav2_ = DAV2)
- results/rs3dada_zero_shot/tiles.csv       RS3DAda zero-shot, all tiles; filtered here
                                            to the same test halves

Every number is pooled over the pixels of one target city's test half
(configs/splits/<City>_test.txt). gamma = RMSE(S to T) / RMSE(T to T), with
both RMSEs averaged over seeds first and from the same model; the range
over all seed pairs is given too. RS3D has no in-domain counterpart.

Usage: .venv/bin/python -m src.eval.e1e2_table
Writes results/e1e2/{cities.csv, summary.md}.
"""

from __future__ import annotations

import csv
import re
import statistics as st
from pathlib import Path

from src.data.dataset import read_split
from src.eval.height_metrics import BANDS, summarise

TARGETS = ["NewYork", "Barcelona", "Rio", "SanDiego", "Brasilia"]
RES = Path("results/e1e2")
RS3D = Path("results/rs3dada_zero_shot/tiles.csv")
SPLITS = Path("configs/splits")


def load(path: Path) -> list[dict]:
    with path.open() as f:
        return [{k: (v if k in ("tile", "city") else float(v)) for k, v in r.items()} for r in csv.DictReader(f)]


MODELS = ["UNET", "DAV2", "BINS", "DA3"]  # trained by us; run dirs e1_*/e2_* (UNET) or <model>_e1_* etc.


def main() -> None:
    # (setting, seed) -> rows, setting like "UNET E1", "DAV2 E2" or "RS3D"
    runs: dict[tuple[str, str], list[dict]] = {}
    for d in sorted(RES.glob("*/tiles.csv")):
        m = re.match(r"(?:([a-z0-9]+)_)?(e[12])_.*_s(\d+)$", d.parent.name)
        if m:
            runs.setdefault((f"{(m[1] or 'unet').upper()} {m[2].upper()}", m[3]), []).extend(load(d))
    rs3d = load(RS3D)
    models = [mo for mo in MODELS if any(k[0].startswith(mo + " ") for k in runs)]

    long_rows = []
    stats: dict[tuple[str, str, str, str, str], dict] = {}  # (city, setting, seed, subset, band)
    oor: dict[tuple[str, str, str, str], float] = {}  # (city, setting, seed, subset) -> share above top bin
    for city in TARGETS:
        test = set(read_split(SPLITS / f"{city}_test.txt"))
        groups = {k: [r for r in v if r["tile"] in test] for k, v in runs.items()}
        groups[("RS3D", "-")] = [r for r in rs3d if r["tile"] in test]
        for (setting, seed), rows in sorted(groups.items()):
            if not rows:
                continue
            assert len(rows) == len(test), (city, setting, seed, len(rows), len(test))
            if "px|oor" in rows[0]:
                for subset in ("px", "bldg"):
                    n_all = sum(r[f"{subset}|all|n"] for r in rows)
                    oor[(city, setting, seed, subset)] = sum(r[f"{subset}|oor"] for r in rows) / max(n_all, 1)
            for subset in ("px", "bldg"):
                for band in BANDS:
                    s = summarise(rows, subset, band)
                    stats[(city, setting, seed, subset, band)] = s
                    model, _, exp = setting.partition(" ")
                    long_rows.append({"city": city, "model": "RS3DAda" if model == "RS3D" else model,
                                      "setting": exp or "E2 (zero-shot)", "seed": seed, "test_tiles": len(rows),
                                      "subset": subset, "band": band,
                                      **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()}})
    with (RES / "cities.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(long_rows[0]))
        w.writeheader()
        w.writerows(long_rows)

    def vals(city, setting, subset, band, key="rmse"):
        return [v[key] for (c, s, _, sb, b), v in stats.items()
                if c == city and s == setting and sb == subset and b == band]

    def fmt(xs):
        if not xs:
            return "n/a"
        return f"{st.mean(xs):.2f}" + (f" ({min(xs):.2f}-{max(xs):.2f})" if len(xs) > 1 else "")

    seed_line = "; ".join(f"{k} seeds {sorted({sd for (s_, sd) in runs if s_ == k})}"
                          for k in sorted({s_ for (s_, _) in runs}))
    md = [f"# E1 / E2 results, {', '.join(models)} (and RS3DAda zero-shot) on DFC2023 target test halves", "",
          "Protocol: train and test cities in configs/splits/ (256 m footprint buffer between a",
          "target's local-train and test halves). E1 = model trained on the target's local-train",
          "half (target labels). E2 = model trained on the six source cities, no target data",
          "(direct transfer). UNET = U-Net, ImageNet ResNet-34 encoder (M1). DAV2 = Depth",
          "Anything V2 Base fine-tuned (T1). BINS = the UNET backbone with an AdaBins-style head",
          "(128 adaptive bins over 0-200 m, expected value, plus chamfer loss; M2). All: L1 on",
          "raw metres, 5000 steps of effective batch 8, fp16. RS3D = RS3DAda released weights, zero-shot (synthetic source plus",
          "UDA to other real datasets, no DFC2023 data). SuperView-1 / Gaofen-2 RGB at 0.5 m,",
          "reference nDSM from DFC2023. RMSE, MAE and bias in metres, pooled over pixels of the",
          "test half; bias = mean(pred - true). px = all pixels, bldg = inside COCO building",
          "outlines. Bands by TRUE height. Predictions clamped at 0, no TTA (RS3D used TTA).",
          f"Runs: {seed_line}. Values are seed means, (min-max) over seeds.",
          "", "## RMSE and gamma per target city", "",
          "gamma = RMSE(E2) / RMSE(E1) of the same model, seed means; range over all seed pairs in",
          "brackets. RS3D has no in-domain run; its zero-shot RMSE is listed under E2 without a gamma.", "",
          "| City | test tiles | subset | model | E1 RMSE | E2 RMSE | gamma |",
          "|---|---|---|---|---|---|---|"]
    for city in TARGETS:
        n = len(read_split(SPLITS / f"{city}_test.txt"))
        for subset in ("px", "bldg"):
            for model in models:
                e1, e2 = (vals(city, f"{model} {e}", subset, "all") for e in ("E1", "E2"))
                if e1 and e2:
                    pairs = [b / a for a in e1 for b in e2]
                    g = f"{st.mean(e2) / st.mean(e1):.2f}" + (f" ({min(pairs):.2f}-{max(pairs):.2f})" if len(pairs) > 1 else "")
                else:
                    g = "n/a"
                md.append(f"| {city} | {n} | {subset} | {model} | {fmt(e1)} | {fmt(e2)} | {g} |")
            md.append(f"| {city} | {n} | {subset} | RS3D | n/a | {fmt(vals(city, 'RS3D', subset, 'all'))} | n/a |")

    if oor:
        md += ["", "## BINS: share of target pixels above the tile's top bin centre", "",
               "Pixels whose true height exceeds the highest bin centre the model chose for that tile;",
               "a bin head cannot predict them. Seed means, in percent.", "",
               "| City | subset | " + " | ".join(sorted({k[1] for k in oor})) + " |",
               "|---|---|" + "---|" * len({k[1] for k in oor})]
        for city in TARGETS:
            for subset in ("px", "bldg"):
                cells = [st.mean([v for (c, s_, _, sb), v in oor.items() if c == city and s_ == setting and sb == subset] or [float("nan")])
                         for setting in sorted({k[1] for k in oor})]
                md.append(f"| {city} | {subset} | " + " | ".join(f"{100 * x:.3f}%" for x in cells) + " |")

    settings = [f"{m} {e}" for m in models for e in ("E1", "E2")] + ["RS3D"]
    for subset, label in (("px", "all pixels"), ("bldg", "building pixels")):
        md += ["", f"## RMSE / signed bias by true-height band, {label}", "",
               "Each cell: RMSE / bias (m), seed means. Share of the test half's pixels in the band in the header row per city.", "",
               "| City | setting | " + " | ".join(BANDS) + " |", "|---|---|" + "---|" * len(BANDS)]
        for city in TARGETS:
            tot = vals(city, "RS3D", subset, "all", "n")
            shares = [vals(city, "RS3D", subset, b, "n") for b in BANDS]
            if tot and tot[0]:
                md.append(f"| {city} | share | " + " | ".join(f"{100 * s[0] / tot[0]:.1f}%" for s in shares) + " |")
            for setting in settings:
                cells = []
                for band in BANDS:
                    r, b = vals(city, setting, subset, band), vals(city, setting, subset, band, "bias")
                    cells.append(f"{st.mean(r):.2f} / {st.mean(b):+.2f}" if r and r[0] == r[0] else "n/a")
                md.append(f"| {city} | {setting} | " + " | ".join(cells) + " |")
    notes = Path(RES / "notes.md")
    if notes.exists():
        md += ["", notes.read_text().rstrip()]
    (RES / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
