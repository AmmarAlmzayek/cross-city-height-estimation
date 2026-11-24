"""Zero-shot RS3DAda on every DFC2023 Track 2 training tile, scored per city.

RS3DAda was trained on synthetic SynRS3D with UDA towards DFC18, DFC19,
GeoNRW, OGC, Nagoya and Tokyo; DFC2023 was never seen, so this is a
zero-shot test on all 11 cities.

Usage:
  .venv/bin/python -m src.eval.zero_shot_rs3dada            # full run, TTA on
  .venv/bin/python -m src.eval.zero_shot_rs3dada --limit 3  # quick check

Writes results/rs3dada_zero_shot/{tiles.csv, cities.csv} and, with
--save-preds, float16 predictions to data/preds/rs3dada/ (gitignored).
Resumable: tiles already in tiles.csv are skipped.
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from src.data.dfc2023 import building_mask, list_tiles, load_ndsm, load_rgb
from src.eval.height_metrics import BANDS, summarise, tile_sums
from src.models.rs3dada.load import build_model, pick_device, predict

SUBSETS = ("px", "bldg")  # all pixels; pixels inside building outlines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, default=Path("data/weights/RS3DAda_vitl_DPT_height.pth"))
    ap.add_argument("--out", type=Path, default=Path("results/rs3dada_zero_shot"))
    ap.add_argument("--limit", type=int, default=0, help="tiles per city (0 = all)")
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--save-preds", action="store_true")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    tiles_csv = args.out / "tiles.csv"
    done: dict[str, dict] = {}
    if tiles_csv.exists():
        with tiles_csv.open() as f:
            for r in csv.DictReader(f):
                done[r["tile"]] = {k: (r[k] if k in ("tile", "city") else float(r[k])) for k in r}

    by_city = list_tiles()
    todo = [(c, n) for c, names in by_city.items()
            for n in (names[: args.limit] if args.limit else names) if n not in done]
    print(f"{len(done)} tiles already scored, {len(todo)} to go")

    if todo:
        dev = pick_device()
        model = build_model(args.weights, dev)
        pred_dir = Path("data/preds/rs3dada")
        if args.save_preds:
            pred_dir.mkdir(parents=True, exist_ok=True)
        new_file = not tiles_csv.exists()
        with tiles_csv.open("a", newline="") as f:
            writer = None
            t0 = time.time()
            for i, (city, name) in enumerate(todo, 1):
                rgb, true = load_rgb(name), load_ndsm(name)
                pred = predict(model, rgb, dev, tta=not args.no_tta)
                if args.save_preds:
                    np.save(pred_dir / name.replace(".tif", ".npy"), pred.astype(np.float16))
                masks = {"px": np.ones_like(true, bool), "bldg": building_mask(name, true.shape)}
                row = {"tile": name, "city": city, **tile_sums(pred, true, masks)}
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row))
                    if new_file:
                        writer.writeheader()
                writer.writerow(row)
                f.flush()
                done[name] = row
                if i % 25 == 0 or i == len(todo):
                    rate = (time.time() - t0) / i
                    print(f"{i}/{len(todo)}  {rate:.2f}s/tile  ~{rate * (len(todo) - i) / 60:.0f} min left",
                          flush=True)

    # Per-city summary (pooled over pixels, not averaged over tiles).
    rows = list(done.values())
    cities = sorted({r["city"] for r in rows}, key=lambda c: -sum(r["city"] == c for r in rows))
    out_rows = []
    for city in cities + ["ALL"]:
        rr = rows if city == "ALL" else [r for r in rows if r["city"] == city]
        for subset in SUBSETS:
            for band in BANDS:
                s = summarise(rr, subset, band)
                out_rows.append({"city": city, "tiles": len(rr), "subset": subset, "band": band,
                                 **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()}})
    with (args.out / "cities.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)

    print(f"\nRMSE in metres (bias = mean pred - true), all pixels / building pixels")
    hdr = f"{'city':<12}{'tiles':>6}" + "".join(f"{b:>9}" for b in BANDS) + f"{'bias':>8}{'bldg RMSE':>11}{'bldg bias':>11}"
    print(hdr)
    for city in cities + ["ALL"]:
        get = lambda s, b: next(r for r in out_rows if r["city"] == city and r["subset"] == s and r["band"] == b)
        line = f"{city:<12}{get('px', 'all')['tiles']:>6}"
        line += "".join(f"{get('px', b)['rmse']:>9.2f}" for b in BANDS)
        line += f"{get('px', 'all')['bias']:>8.2f}{get('bldg', 'all')['rmse']:>11.2f}{get('bldg', 'all')['bias']:>11.2f}"
        print(line)


if __name__ == "__main__":
    main()
