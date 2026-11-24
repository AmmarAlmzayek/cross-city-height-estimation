"""Additive per-tile error sums, so tiles can be pooled per city exactly.

Bands follow CLAUDE.md / survey Section X-B and are assigned by the TRUE
height. For each band and pixel subset we keep n, sum(err), sum(|err|),
sum(err^2), with err = pred - true. RMSE, MAE and bias follow from pooled sums.
"""

from __future__ import annotations

import math

import numpy as np

BANDS = {"all": (-math.inf, math.inf), "0-3": (-math.inf, 3), "3-10": (3, 10),
         "10-30": (10, 30), ">30": (30, math.inf)}


def tile_sums(pred: np.ndarray, true: np.ndarray, masks: dict[str, np.ndarray]) -> dict:
    """masks: subset name -> boolean mask, e.g. {'px': all True, 'bldg': outlines}."""
    err = (pred - true).astype(np.float64)
    out = {}
    for subset, m in masks.items():
        for band, (lo, hi) in BANDS.items():
            sel = m & (true >= lo) & (true < hi)
            e = err[sel]
            k = f"{subset}|{band}"
            out[f"{k}|n"] = int(e.size)
            out[f"{k}|se"] = float(e.sum())
            out[f"{k}|sae"] = float(np.abs(e).sum())
            out[f"{k}|sse"] = float((e ** 2).sum())
    return out


def summarise(rows: list[dict], subset: str, band: str) -> dict:
    k = f"{subset}|{band}"
    n = sum(r[f"{k}|n"] for r in rows)
    if n == 0:
        return {"n": 0, "rmse": float("nan"), "mae": float("nan"), "bias": float("nan")}
    return {"n": n,
            "rmse": math.sqrt(sum(r[f"{k}|sse"] for r in rows) / n),
            "mae": sum(r[f"{k}|sae"] for r in rows) / n,
            "bias": sum(r[f"{k}|se"] for r in rows) / n}
