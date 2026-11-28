"""Score and fit DAV2's last layer (conv3: 32 weights + bias) on cached features.

Prediction, as in the model (src/llm_edit/features.py):
  h = resize_512( ReLU( sum_k w_k * s_k + b ) * max_depth ),  clamped at 0 m
where s_1..s_32 are the cached signals entering conv3.

- score(w, b, tiles): pooled pixel / building-pixel RMSE, MAE, bias per
  true-height band (same sums as src/eval/height_metrics.py).
- fit_head(tiles, w0, b0): L-BFGS on the mean squared error over all pixels
  of the given tiles (the gradient control, and the step-0 ceiling when the
  tiles are a test half).
- fit_affine(tiles, w0, b0): h' = max(0, a * h + c), least squares (2 numbers).
- band_stats(tiles, w, b): per-band pixel share, RMSE, bias, share of squared
  error, and mean of each signal per band (what the LLM is shown).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.data.dfc2023 import building_mask, load_ndsm
from src.eval.height_metrics import BANDS, summarise, tile_sums

ROOT = Path("data/llm_edit")
BAND_NAMES = ["0-3", "3-10", "10-30", ">30"]


def base_head() -> tuple[np.ndarray, float, float]:
    m = json.loads((ROOT / "conv3.json").read_text())
    return np.array(m["weight"], np.float64), float(m["bias"]), float(m["max_depth"])


class Tiles:
    """Cached features (on the GPU, float16) and labels for a list of tiles."""

    def __init__(self, names: list[str], dev: torch.device):
        self.names, self.dev = names, dev
        self.feats = [torch.from_numpy(np.load(ROOT / "feats" / f"{n}.npy")).to(dev) for n in names]
        self.true = [torch.from_numpy(load_ndsm(n).astype(np.float32)).to(dev) for n in names]

    def predict(self, i: int, w: torch.Tensor, b: torch.Tensor, md: float) -> torch.Tensor:
        f = self.feats[i].float()[None]
        q = torch.relu(F.conv2d(f, w.view(1, -1, 1, 1), b.view(1))) * md
        return F.interpolate(q, size=self.true[i].shape, mode="bilinear", align_corners=False)[0, 0]


def _t(x, dev):
    return torch.as_tensor(np.asarray(x, np.float32), device=dev)


@torch.no_grad()
def predictions(tiles: Tiles, w, b, md: float, affine: tuple[float, float] | None = None):
    wt, bt = _t(w, tiles.dev), _t([b], tiles.dev)[0]
    for i in range(len(tiles.names)):
        p = tiles.predict(i, wt, bt, md)
        if affine is not None:
            p = affine[0] * p + affine[1]
        yield p.clamp_min(0)


def score(tiles: Tiles, w, b, md: float, affine=None) -> dict:
    rows = []
    for n, p, t in zip(tiles.names, predictions(tiles, w, b, md, affine), tiles.true):
        true = t.cpu().numpy()
        masks = {"px": np.ones_like(true, bool), "bldg": building_mask(n, true.shape)}
        rows.append(tile_sums(p.cpu().numpy(), true, masks))
    return {f"{s}|{band}": summarise(rows, s, band) for s in ("px", "bldg") for band in BANDS}


def fit_head(tiles: Tiles, w0, b0, md: float, iters: int = 60) -> tuple[np.ndarray, float]:
    """Least squares over all pixels of `tiles` through the ReLU, from (w0, b0)."""
    w = _t(w0, tiles.dev).requires_grad_(True)
    b = _t([b0], tiles.dev).requires_grad_(True)
    n = sum(t.numel() for t in tiles.true)
    opt = torch.optim.LBFGS([w, b], lr=1, max_iter=iters, history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        total = 0.0
        for i, t in enumerate(tiles.true):
            loss = ((tiles.predict(i, w, b[0], md) - t) ** 2).sum() / n
            loss.backward()
            total += float(loss.detach())
        return torch.tensor(total)

    opt.step(closure)
    return w.detach().cpu().numpy().astype(np.float64), float(b.detach().cpu()[0])


@torch.no_grad()
def fit_affine(tiles: Tiles, w, b, md: float) -> tuple[float, float]:
    """a, c minimising sum (a * h + c - true)^2 over all pixels (closed form)."""
    s = np.zeros(5)  # n, sum h, sum h^2, sum y, sum h*y
    for p, t in zip(predictions(tiles, w, b, md), tiles.true):
        p, t = p.double(), t.double()
        s += [p.numel(), float(p.sum()), float((p * p).sum()), float(t.sum()), float((p * t).sum())]
    n, sh, shh, sy, shy = s
    a = (n * shy - sh * sy) / (n * shh - sh * sh)
    return float(a), float((sy - a * sh) / n)


@torch.no_grad()
def band_stats(tiles: Tiles, w, b, md: float) -> dict:
    """Per true-height band: pixel share, RMSE, bias, share of total squared
    error, mean true height, and the mean of each of the 32 signals (for the LLM
    prompt)."""
    k = len(w)
    acc = {band: {"n": 0, "se": 0.0, "sse": 0.0, "st": 0.0, "sig": np.zeros(k)} for band in BAND_NAMES}
    wt, bt = _t(w, tiles.dev), _t([b], tiles.dev)[0]
    for i, t in enumerate(tiles.true):
        p = tiles.predict(i, wt, bt, md).clamp_min(0)
        f = F.interpolate(tiles.feats[i].float()[None], size=t.shape, mode="bilinear", align_corners=False)[0]
        for band in BAND_NAMES:
            lo, hi = BANDS[band]
            sel = (t >= lo) & (t < hi)
            m = int(sel.sum())
            if not m:
                continue
            e = (p - t)[sel].double()
            a = acc[band]
            a["n"] += m; a["se"] += float(e.sum()); a["sse"] += float((e * e).sum())
            a["st"] += float(t[sel].double().sum())
            a["sig"] += f[:, sel].double().sum(1).cpu().numpy()
    n_all = sum(a["n"] for a in acc.values())
    sse_all = sum(a["sse"] for a in acc.values())
    out = {}
    for band, a in acc.items():
        if not a["n"]:
            continue
        out[band] = {"pixel_share": a["n"] / n_all, "rmse": (a["sse"] / a["n"]) ** 0.5,
                     "bias": a["se"] / a["n"], "sq_error_share": a["sse"] / sse_all, "true_mean": a["st"] / a["n"],
                     "signal_means": (a["sig"] / a["n"]).tolist()}
    out["all"] = {"rmse": (sse_all / n_all) ** 0.5, "bias": sum(a["se"] for a in acc.values()) / n_all, "n": n_all}
    return out
