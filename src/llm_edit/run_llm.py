"""Step 2: LLM edits of DAV2's last layer on the 10-tile draws (docs/llm_edit_plan.md).

One run = one city, one draw of 10 labelled tiles, one condition (A: band error
table, B: overall error only), one independent try. Each run is a fresh
conversation of 3 edits: the first edit, then two revisions, each after seeing
the new error on the same 10 tiles. Test tiles are never loaded here; test
scoring is a separate step (src/llm_edit/score_llm.py, on the GPU server).

Runs on the Mac (the key stays local) with the 10-tile features copied from the
server to data/llm_edit/feats/. Resumable: finished runs are skipped.

Usage:
  .venv/bin/python -m src.llm_edit.run_llm --dry-run          # print one prompt, no call
  .venv/bin/python -m src.llm_edit.run_llm --cities NewYork --draws 0 --tries 0 --conds A   # one run
  .venv/bin/python -m src.llm_edit.run_llm                    # all 36 runs
Writes results/llm_edit/<model>/runs/<City>_d<d>_<cond>_t<t>.json.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from src.data.dataset import read_split
from src.llm_edit.head import Tiles, band_stats, base_head
from src.llm_edit.llm import DEFAULTS, EFFORT, chat
from src.llm_edit.prompt import SYSTEM, feedback_message, first_message, parse_reply

ROUNDS = 3
FORMAT_FIXES = 2  # extra asks per round if the reply is not valid JSON with 33 numbers


def brief_stats(st: dict) -> dict:
    out = {"all": st["all"]}
    for b, v in st.items():
        if b != "all":
            out[b] = {k: v[k] for k in ("pixel_share", "rmse", "bias", "sq_error_share", "true_mean")}
    return out


def one_run(backend, model, city, d, cond, t, out: Path, dev) -> None:
    w0, b0, md = base_head()
    assert md == 1.0, "prompt formula assumes max_depth 1"
    names = read_split(f"configs/splits/fewshot/{city}_n10_d{d}.txt")
    tiles = Tiles(names, dev)
    with_bands = cond == "A"
    st = band_stats(tiles, w0, b0, md)
    true_means = {b: st[b]["true_mean"] for b in st if b != "all"}
    msgs = [{"role": "user", "content": first_message(w0, b0, st, true_means, st["all"]["n"], with_bands)}]
    log = {"city": city, "draw": d, "condition": cond, "try": t, "backend": backend, "model": model,
           "effort": EFFORT, "tiles": names, "system": SYSTEM, "start": brief_stats(st),
           "start_weight": w0.tolist(), "start_bias": b0, "calls": [], "edits": []}
    for r in range(1, ROUNDS + 1):
        for fix in range(FORMAT_FIXES + 1):
            t0 = time.time()
            reply = chat(backend, model, SYSTEM, msgs)
            log["calls"].append({"round": r, "fix": fix, "seconds": round(time.time() - t0, 1),
                                 "request": msgs[-1]["content"], **reply})
            if reply.get("finish_reason") in ("length", "max_tokens") and not reply["text"].strip():
                continue  # ran out of budget while reasoning: retry the same request, history unchanged
            msgs.append({"role": "assistant", "content": reply["text"]})
            try:
                w, b, why = parse_reply(reply["text"])
                break
            except (ValueError, KeyError, json.JSONDecodeError) as e:
                msgs.append({"role": "user", "content": f"Your reply could not be used ({e}). Reply again "
                             "with only the JSON object: explanation, 32 weights, bias."})
        else:
            log["failed_round"] = r
            break
        st = band_stats(tiles, w, b, md)
        log["edits"].append({"round": r, "weight": w.tolist(), "bias": b, "explanation": why,
                             "train": brief_stats(st),
                             "weight_change_l2_rel": float(np.linalg.norm(w - w0) / np.linalg.norm(w0))})
        print(f"  round {r}: 10-tile RMSE {st['all']['rmse']:.3f} m", flush=True)
        if r < ROUNDS:
            msgs.append({"role": "user", "content": feedback_message(st, with_bands)})
    out.write_text(json.dumps(log, indent=1) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="zai", choices=["zai", "anthropic"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--cities", nargs="+", default=["NewYork", "Barcelona"])
    ap.add_argument("--draws", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--conds", nargs="+", default=["A", "B"])
    ap.add_argument("--tries", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--dry-run", action="store_true", help="print the first prompt of one run and exit")
    args = ap.parse_args()
    model = args.model or DEFAULTS[args.backend]
    dev = torch.device("cpu")

    if args.dry_run:
        w0, b0, md = base_head()
        c, d = args.cities[0], args.draws[0]
        tiles = Tiles(read_split(f"configs/splits/fewshot/{c}_n10_d{d}.txt"), dev)
        st = band_stats(tiles, w0, b0, md)
        tm = {b: st[b]["true_mean"] for b in st if b != "all"}
        for cond in args.conds:
            print(f"===== {c} d{d} condition {cond} =====\nSYSTEM: {SYSTEM}\n")
            print(first_message(w0, b0, st, tm, st["all"]["n"], cond == "A"), "\n")
        return

    root = Path("results/llm_edit") / model / "runs"
    root.mkdir(parents=True, exist_ok=True)
    for c in args.cities:
        for d in args.draws:
            for cond in args.conds:
                for t in args.tries:
                    out = root / f"{c}_d{d}_{cond}_t{t}.json"
                    if out.exists():
                        continue
                    print(f"{c} d{d} {cond} t{t}", flush=True)
                    one_run(args.backend, model, c, d, cond, t, out, dev)


if __name__ == "__main__":
    main()
