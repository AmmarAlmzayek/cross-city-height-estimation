"""Score a trained run on target test halves with the additive per-tile sums.

Usage (from the project root, on the GPU server):
  python -m src.eval.score_run --run runs/e2_source_s0 \
      --splits configs/splits/NewYork_test.txt configs/splits/Rio_test.txt

Writes results/e1e2/<run name>/tiles.csv (one row per tile: city plus the
n / sum err / sum |err| / sum err^2 per subset and height band, see
src/eval/height_metrics.py). Predictions are clamped at 0 m. No TTA.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from src.data.dataset import read_split, to_input
from src.data.dfc2023 import building_mask, city_of, load_ndsm, load_rgb
from src.eval.height_metrics import tile_sums
from src.train import build_model


@torch.no_grad()
def predict(model, rgb: np.ndarray, dev) -> np.ndarray:
    x = to_input(rgb)[None].to(dev)
    with torch.autocast("cuda", dtype=torch.float16):
        p = model(x)
    return p.float().clamp_min(0)[0, 0].cpu().numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--splits", nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=Path("results/e1e2"))
    args = ap.parse_args()

    dev = torch.device("cuda")
    ck = torch.load(args.run / "last.pt", map_location=dev, weights_only=False)  # own checkpoints
    model = build_model(ck["config"]["encoder"], pretrained=False, model=ck["config"].get("model", "unet")).to(dev).eval()
    model.load_state_dict(ck["model"])

    out = args.out / args.run.name
    out.mkdir(parents=True, exist_ok=True)
    names = read_split(*args.splits)
    rows = []
    for n in names:
        rgb, true = load_rgb(n), load_ndsm(n)
        pred = predict(model, rgb, dev)
        masks = {"px": np.ones_like(true, bool), "bldg": building_mask(n, true.shape)}
        rows.append({"tile": n, "city": city_of(n), **tile_sums(pred, true, masks)})
    with (out / "tiles.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{args.run.name}: scored {len(rows)} tiles -> {out / 'tiles.csv'}")


if __name__ == "__main__":
    main()
