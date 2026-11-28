"""Step 1: the non-LLM rows on the same 10 labelled tiles the LLM will see.

For each city and E3 draw d (configs/splits/fewshot/<City>_n10_d<d>.txt):
- affine: output scale and offset, least squares on the 10 tiles (2 numbers);
- head fit: conv3 (33 numbers) by L-BFGS on the 10 tiles, from the E2 weights;
then scored once on the city's test half. Setting: adaptation with target
labels (as E3).

Usage (GPU server): python -m src.llm_edit.baselines
Writes results/llm_edit/baselines.json (plus the fitted weights).
"""

from __future__ import annotations

import json

import numpy as np
import torch

from src.data.dataset import read_split
from src.llm_edit.ceiling import CITIES, OUT, brief
from src.llm_edit.head import Tiles, base_head, fit_affine, fit_head, score

DRAWS = [0, 1, 2]


def main() -> None:
    dev = torch.device("cuda")
    w0, b0, md = base_head()
    res = {}
    for c in CITIES:
        test = Tiles(read_split(f"configs/splits/{c}_test.txt"), dev)
        res[c] = {"E2": brief(score(test, w0, b0, md))}
        for d in DRAWS:
            shots = Tiles(read_split(f"configs/splits/fewshot/{c}_n10_d{d}.txt"), dev)
            a, off = fit_affine(shots, w0, b0, md)
            w, b = fit_head(shots, w0, b0, md)
            res[c][f"d{d}"] = {
                "affine": {"a": a, "c": off, **brief(score(test, w0, b0, md, affine=(a, off)))},
                "head_fit": {"weight": w.tolist(), "bias": b,
                             "weight_change_l2_rel": float(np.linalg.norm(w - w0) / np.linalg.norm(w0)),
                             **brief(score(test, w, b, md))},
            }
            r = res[c][f"d{d}"]
            print(c, d, "affine", r["affine"]["px|all"]["rmse"], "head", r["head_fit"]["px|all"]["rmse"], flush=True)
    (OUT / "baselines.json").write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
