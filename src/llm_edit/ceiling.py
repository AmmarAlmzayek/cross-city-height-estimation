"""Step 0: the best any edit of DAV2's last layer could do (diagnostic only).

Fits conv3 (33 numbers) and, separately, an output scale and offset (2
numbers) directly on each city's TEST half. This uses test labels, so it is
never a method; it is the ceiling for every row that changes only these
weights. If even this leaves most of the E2 to E1 gap, the output layer is not
the bottleneck (docs/llm_edit_plan.md).

Usage (GPU server): python -m src.llm_edit.ceiling
Writes results/llm_edit/ceiling.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from src.data.dataset import read_split
from src.llm_edit.head import Tiles, base_head, fit_affine, fit_head, score

CITIES = ["NewYork", "Barcelona"]
OUT = Path("results/llm_edit")


def brief(s: dict) -> dict:
    keys = ["px|all", "bldg|all", "px|0-3", "px|3-10", "px|10-30", "px|>30"]
    return {k: {m: round(s[k][m], 3) for m in ("rmse", "bias")} for k in keys}


def main() -> None:
    dev = torch.device("cuda")
    w0, b0, md = base_head()
    OUT.mkdir(parents=True, exist_ok=True)
    res = {}
    for c in CITIES:
        tiles = Tiles(read_split(f"configs/splits/{c}_test.txt"), dev)
        e2 = score(tiles, w0, b0, md)
        a, off = fit_affine(tiles, w0, b0, md)
        aff = score(tiles, w0, b0, md, affine=(a, off))
        w, b = fit_head(tiles, w0, b0, md)
        head = score(tiles, w, b, md)
        res[c] = {"E2": brief(e2), "ceiling_affine": {"a": a, "c": off, **brief(aff)},
                  "ceiling_head": {"weight_change_l2_rel": float(np.linalg.norm(w - w0) / np.linalg.norm(w0)),
                                   "bias": b, "bias0": b0, **brief(head)}}
        print(c, "E2", round(e2["px|all"]["rmse"], 3), "affine", round(aff["px|all"]["rmse"], 3),
              f"(a={a:.3f}, c={off:.3f})", "head", round(head["px|all"]["rmse"], 3), flush=True)
    (OUT / "ceiling.json").write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
