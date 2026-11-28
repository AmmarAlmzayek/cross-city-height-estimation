"""Manual LLM runs through a chat app (e.g. ChatGPT), same prompts as run_llm.py.

The app cannot see this project, so like an API call it sees only the pasted
text. The system message is put at the top of the first message (chat apps
have no separate system prompt). Use a temporary chat (no memory), and the
reply must not come from running code.

  .venv/bin/python -m src.llm_edit.manual start NewYork 0 A --model gpt-6-astra-chatgpt
      -> writes results/llm_edit/<model>/manual/NewYork_d0_A_t0_round1.txt (paste it)
  .venv/bin/python -m src.llm_edit.manual reply NewYork 0 A --model gpt-6-astra-chatgpt --file reply.txt
      -> parses the reply, scores it on the 10 tiles, writes the next round's
         feedback file; after round 3 writes runs/<City>_d<d>_<cond>_t<t>.json
         in the same format as run_llm.py, for score_llm.py.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.data.dataset import read_split
from src.llm_edit.head import Tiles, band_stats, base_head
from src.llm_edit.prompt import SYSTEM, feedback_message, first_message, parse_reply
from src.llm_edit.run_llm import ROUNDS, brief_stats


def paths(model, city, d, cond, t):
    root = Path("results/llm_edit") / model
    stem = f"{city}_d{d}_{cond}_t{t}"
    return root / "manual", root / "runs", stem


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["start", "reply"])
    ap.add_argument("city")
    ap.add_argument("draw", type=int)
    ap.add_argument("cond", choices=["A", "B"])
    ap.add_argument("--model", required=True, help="label, e.g. gpt-6-astra-chatgpt")
    ap.add_argument("--try", dest="t", type=int, default=0)
    ap.add_argument("--file", type=Path, help="file holding the pasted reply")
    a = ap.parse_args()

    man, runs, stem = paths(a.model, a.city, a.draw, a.cond, a.t)
    man.mkdir(parents=True, exist_ok=True)
    state_p = man / f"{stem}_state.json"
    w0, b0, md = base_head()
    names = read_split(f"configs/splits/fewshot/{a.city}_n10_d{a.draw}.txt")
    tiles = Tiles(names, torch.device("cpu"))
    with_bands = a.cond == "A"

    if a.action == "start":
        st = band_stats(tiles, w0, b0, md)
        tm = {b: st[b]["true_mean"] for b in st if b != "all"}
        text = SYSTEM + "\n\n" + first_message(w0, b0, st, tm, st["all"]["n"], with_bands)
        (man / f"{stem}_round1.txt").write_text(text + "\n")
        state = {"city": a.city, "draw": a.draw, "condition": a.cond, "try": a.t, "backend": "chat-app",
                 "model": a.model, "effort": "app default (record it)", "tiles": names, "system": SYSTEM,
                 "start": brief_stats(st), "start_weight": w0.tolist(), "start_bias": b0,
                 "calls": [{"round": 1, "fix": 0, "request": text}], "edits": []}
        state_p.write_text(json.dumps(state, indent=1) + "\n")
        print(f"paste {man / f'{stem}_round1.txt'}")
        return

    state = json.loads(state_p.read_text())
    r = len(state["edits"]) + 1
    reply = a.file.read_text()
    state["calls"][-1]["text"] = reply
    w, b, why = parse_reply(reply)
    st = band_stats(tiles, w, b, md)
    state["edits"].append({"round": r, "weight": w.tolist(), "bias": b, "explanation": why,
                           "train": brief_stats(st),
                           "weight_change_l2_rel": float(np.linalg.norm(w - w0) / np.linalg.norm(w0))})
    print(f"round {r}: 10-tile RMSE {st['all']['rmse']:.3f} m (start {state['start']['all']['rmse']:.3f})")
    if r < ROUNDS:
        fb = feedback_message(st, with_bands)
        (man / f"{stem}_round{r + 1}.txt").write_text(fb + "\n")
        state["calls"].append({"round": r + 1, "fix": 0, "request": fb})
        print(f"paste {man / f'{stem}_round{r + 1}.txt'} into the SAME chat")
    else:
        runs.mkdir(parents=True, exist_ok=True)
        (runs / f"{stem}.json").write_text(json.dumps(state, indent=1) + "\n")
        print(f"done -> {runs / f'{stem}.json'}")
    state_p.write_text(json.dumps(state, indent=1) + "\n")


if __name__ == "__main__":
    main()
