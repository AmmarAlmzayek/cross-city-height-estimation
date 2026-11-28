"""Step 3: score LLM edits once on the test halves (GPU server).

Reads results/llm_edit/<model>/runs/*.json (written by run_llm.py on the Mac),
scores every edit (round 1 = one-shot, round 3 = final, round 2 for the
learning curve only) on the city's test half, and writes
results/llm_edit/<model>/test_scores.json. The final edit is fixed in advance
as round 3; no edit is chosen by its test score.

Usage (GPU server): python -m src.llm_edit.score_llm --model glm-5.3
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.data.dataset import read_split
from src.llm_edit.ceiling import brief
from src.llm_edit.head import Tiles, base_head, score


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    args = ap.parse_args()
    root = Path("results/llm_edit") / args.model
    dev = torch.device("cuda")
    _, _, md = base_head()
    runs = sorted((root / "runs").glob("*.json"))
    tests: dict[str, Tiles] = {}
    out = {}
    for p in runs:
        log = json.loads(p.read_text())
        c = log["city"]
        if c not in tests:
            tests[c] = Tiles(read_split(f"configs/splits/{c}_test.txt"), dev)
        rec = {k: log[k] for k in ("city", "draw", "condition", "try")}
        rec["rounds_done"] = len(log["edits"])
        rec["failed_round"] = log.get("failed_round")
        rec["edits"] = []
        for e in log["edits"]:
            s = score(tests[c], np.array(e["weight"]), e["bias"], md)
            rec["edits"].append({"round": e["round"], "train_rmse": e["train"]["all"]["rmse"],
                                 "weight_change_l2_rel": e["weight_change_l2_rel"], **brief(s)})
        out[p.stem] = rec
        print(p.stem, [round(e["px|all"]["rmse"], 3) for e in rec["edits"]], flush=True)
    (root / "test_scores.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
