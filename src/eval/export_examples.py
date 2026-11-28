"""Save example predictions and parameter counts for notebooks/03.

For each target city, the test-half tile with the highest mean true height is
the example tile (tall buildings are where models differ most). For every
trained model (UNET, BINS, DAV2, DA3) it saves the seed-0 E1 and E2 predictions,
and for UNET, DAV2 and DA3 the E3 draw-0 predictions with 10 and 25 tiles, as
float16 .npy files in data/preds/overview/<run>/<tile>.npy (metres, clamped
at 0). Parameter counts are merged into results/model_params.json.

Usage (GPU server, from the project root): python -m src.eval.export_examples [UNET BINS DAV2 DA3]
(DA3 needs the height-da3 env.)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

from src.data.dataset import read_split
from src.data.dfc2023 import load_ndsm, load_rgb
from src.eval.score_run import predict
from src.train import build_model

TARGETS = ["NewYork", "Barcelona", "Rio", "SanDiego", "Brasilia"]
E3_CITIES = ["NewYork", "Barcelona", "SanDiego"]
OUT = Path("data/preds/overview")
PREFIX = {"UNET": "", "BINS": "bins_", "DAV2": "dav2_", "DA3": "da3_"}
PARAMS = Path("results/model_params.json")


def load_run(name: str, dev):
    ck = torch.load(Path("runs") / name / "last.pt", map_location=dev, weights_only=False)
    m = build_model(ck["config"]["encoder"], pretrained=False, model=ck["config"].get("model", "unet"))
    m.load_state_dict(ck["model"])
    return m.to(dev).eval()


def main() -> None:
    dev = torch.device("cuda")
    tiles = {c: max(read_split(f"configs/splits/{c}_test.txt"), key=lambda n: float(load_ndsm(n).mean()))
             for c in TARGETS}
    (OUT).mkdir(parents=True, exist_ok=True)
    (OUT / "tiles.json").write_text(json.dumps(tiles, indent=2))
    params = json.loads(PARAMS.read_text()) if PARAMS.exists() else {}
    for code in sys.argv[1:] or ["UNET", "BINS", "DAV2"]:
        pre = PREFIX[code]
        jobs = [(f"{pre}e2_source_s0", TARGETS)] + [(f"{pre}e1_{c}_s0", [c]) for c in TARGETS]
        if code != "BINS":
            jobs += [(f"{pre}e3_{c}_n{n}_d0", [c]) for c in E3_CITIES for n in (10, 25)]
        for run, cities in jobs:
            model = load_run(run, dev)
            params[code] = sum(p.numel() for p in model.parameters())
            (OUT / run).mkdir(exist_ok=True)
            for c in cities:
                pred, _ = predict(model, load_rgb(tiles[c]), dev)
                np.save(OUT / run / f"{tiles[c]}.npy", pred.astype(np.float16))
            print(run, "done", flush=True)
            del model
            torch.cuda.empty_cache()
    PARAMS.write_text(json.dumps(params, indent=2) + "\n")
    print(params)


if __name__ == "__main__":
    main()
