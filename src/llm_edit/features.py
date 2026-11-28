"""Cache the 32 signals that enter DAV2's last layer (head.conv3), per tile.

The E2 seed-0 DAV2 model is frozen; only conv3 (1x1 conv, 32 -> 1, plus bias,
then ReLU and x max_depth) is edited later. So for every tile we run the model
once and store conv3's input (32 x 518 x 518, float16) plus conv3's current
weights. src/llm_edit/head.py rebuilds the prediction from these exactly as
the model does: resize to 518, ..., conv3, ReLU, x max_depth, resize to 512.

Usage (GPU server, from the project root):
  python -m src.llm_edit.features            # NewYork and Barcelona, train and test halves
Writes data/llm_edit/feats/<tile>.npy and data/llm_edit/conv3.json.
Checks that the rebuilt prediction matches the model's own (max abs diff).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.data.dataset import read_split, to_input
from src.data.dfc2023 import load_rgb
from src.eval.export_examples import load_run

CITIES = ["NewYork", "Barcelona"]
RUN = "dav2_e2_source_s0"
OUT = Path("data/llm_edit")


@torch.no_grad()
def main() -> None:
    dev = torch.device("cuda")
    model = load_run(RUN, dev)
    head = model.net.head
    (OUT / "feats").mkdir(parents=True, exist_ok=True)
    w = head.conv3.weight.detach().float().cpu().numpy().reshape(-1).tolist()
    b = float(head.conv3.bias.detach().float().cpu())
    meta = {"run": RUN, "weight": w, "bias": b, "max_depth": float(head.max_depth)}
    (OUT / "conv3.json").write_text(json.dumps(meta, indent=2))

    cache = {}
    hook = head.conv3.register_forward_pre_hook(lambda m, a: cache.__setitem__("f", a[0]))
    worst = 0.0
    names = read_split(*[f"configs/splits/{c}_{h}.txt" for c in CITIES for h in ("train", "test")])
    for i, n in enumerate(names):
        x = to_input(load_rgb(n))[None].to(dev)
        with torch.autocast("cuda", dtype=torch.float16):
            p = model(x).float()
        f = cache["f"].float()
        np.save(OUT / "feats" / f"{n}.npy", f[0].cpu().numpy().astype(np.float16))
        # rebuild from the stored float16 features, as head.py will
        fr = torch.from_numpy(np.load(OUT / "feats" / f"{n}.npy")).float().to(dev)[None]
        q = torch.relu(F.conv2d(fr, head.conv3.weight.float(), head.conv3.bias.float())) * head.max_depth
        q = F.interpolate(q, size=p.shape[-2:], mode="bilinear", align_corners=False)
        worst = max(worst, float((q - p).abs().max()))
        if i % 20 == 0:
            print(i, len(names), f"max abs diff so far {worst:.4f} m", flush=True)
    hook.remove()
    print(f"cached {len(names)} tiles, max_depth {meta['max_depth']}, worst rebuild diff {worst:.4f} m")


if __name__ == "__main__":
    main()
