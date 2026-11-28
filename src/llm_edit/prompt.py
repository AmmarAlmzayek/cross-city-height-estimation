"""Prompts for the LLM edit of DAV2's last layer (docs/llm_edit_plan.md).

Two conditions, same task and same data except the error table:
- A: per-band signal means, mean true height and pixel share per band, AND the
  current prediction error per band (RMSE, bias, share of squared error).
- B: the same, but only the overall RMSE and bias of the current prediction.
The goal given is the same as E3: the lowest overall error on these tiles. No
failure (for example tall buildings) is named.
"""

from __future__ import annotations

import json

import numpy as np

BANDS = ["0-3", "3-10", "10-30", ">30"]

SYSTEM = """You are an expert in neural networks. You will edit the weights of one layer of a \
trained network by reasoning about them, without running gradient descent or any code. \
Reply with one JSON object only."""

TASK = """## The network

A network predicts building height in metres for every pixel of a satellite image. It was \
trained in other cities and is now used in a new city. Everything is frozen except its last \
layer, which maps 32 internal signals s_1..s_32 (computed per pixel by the frozen layers; all are \
outputs of a ReLU, so they are >= 0) to the height:

    height = max(0, w_1*s_1 + w_2*s_2 + ... + w_32*s_32 + b)

You may change the 32 weights w_k and the bias b (33 numbers). Nothing else can change.

## Current weights

{weights}

## Data from 10 labelled tiles of the new city ({npix} pixels)

Pixels are grouped by their TRUE height. For each group: its share of the pixels, the mean true \
height, and the mean of each signal over those pixels.

{bands}

## Current prediction error on these 10 tiles

{errors}

## Task

Choose new values for the 33 numbers so that the overall root mean squared error of the predicted \
height over ALL pixels of these tiles is as low as possible. The same edited layer will then be \
used on other images of this city, so prefer changes you can justify from the data over fitting \
noise. Reason approximately from the tables: exact least-squares arithmetic is not needed and you cannot run code, so keep your reasoning focused and give your best estimate.

Reply with exactly this JSON (32 weights in the order w_1..w_32):
{{"explanation": "<what you changed and why, under 200 words>", "weight": [w_1, ..., w_32], "bias": b}}"""

FEEDBACK = """Your edit gives this error on the same 10 tiles:

{errors}

You may revise the 33 numbers to lower the overall error further (or keep them if you think they \
are best). Reply with the same JSON format."""


def _fmt(x: float) -> str:
    return f"{x:.5g}"


def weights_text(w, b) -> str:
    rows = [f"w_{k + 1:<2} = {_fmt(v)}" for k, v in enumerate(w)]
    cols = [", ".join(rows[i:i + 8]) for i in range(0, 32, 8)]
    return "\n".join(cols) + f"\nb    = {_fmt(b)}"


def bands_text(stats: dict, true_means: dict) -> str:
    head = "| signal | " + " | ".join(f"{b} m" for b in BANDS) + " |"
    sep = "|---" * (len(BANDS) + 1) + "|"
    share = "| pixel share | " + " | ".join(f"{100 * stats[b]['pixel_share']:.1f}%" for b in BANDS) + " |"
    th = "| mean true height (m) | " + " | ".join(f"{true_means[b]:.2f}" for b in BANDS) + " |"
    sig = [f"| s_{k + 1} | " + " | ".join(_fmt(stats[b]["signal_means"][k]) for b in BANDS) + " |"
           for k in range(len(stats[BANDS[0]]["signal_means"]))]
    return "\n".join([head, sep, share, th] + sig)


def errors_text(stats: dict, with_bands: bool) -> str:
    a = stats["all"]
    overall = f"Overall: RMSE {a['rmse']:.3f} m, mean error (prediction minus truth) {a['bias']:+.3f} m."
    if not with_bands:
        return overall
    head = "| true height | RMSE (m) | mean error (m) | share of total squared error |"
    rows = [f"| {b} m | {stats[b]['rmse']:.3f} | {stats[b]['bias']:+.3f} | {100 * stats[b]['sq_error_share']:.1f}% |"
            for b in BANDS]
    return "\n".join([overall, "", head, "|---|---|---|---|"] + rows)


def first_message(w, b, stats: dict, true_means: dict, npix: int, with_bands: bool) -> str:
    return TASK.format(weights=weights_text(w, b), bands=bands_text(stats, true_means), npix=npix,
                       errors=errors_text(stats, with_bands))


def feedback_message(stats: dict, with_bands: bool) -> str:
    return FEEDBACK.format(errors=errors_text(stats, with_bands))


def parse_reply(text: str, k: int = 32) -> tuple[np.ndarray, float, str]:
    """-> (weight, bias, explanation); raises ValueError if malformed."""
    s = text.strip()
    if not s.startswith("{"):
        i, j = s.find("{"), s.rfind("}")
        if i < 0 or j <= i:
            raise ValueError("no JSON object in reply")
        s = s[i:j + 1]
    d = json.loads(s)
    w = np.asarray(d["weight"], np.float64)
    b = float(d["bias"])
    if w.shape != (k,) or not np.all(np.isfinite(w)) or not np.isfinite(b):
        raise ValueError(f"expected {k} finite weights and a finite bias, got shape {w.shape}")
    return w, b, str(d.get("explanation", ""))
