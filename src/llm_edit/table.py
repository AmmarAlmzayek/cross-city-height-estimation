"""Summary table of the LLM-edit experiment (docs/llm_edit_plan.md).

Reads results/llm_edit/{ceiling,baselines}.json, results/llm_edit/<model>/test_scores.json,
results/e1e2/cities.csv (DAV2 E1) and results/e3/cities.csv (DAV2 E3, 10 tiles).
Writes results/llm_edit/summary.md. All numbers: pixel RMSE (m) on the city's test half.

Usage: .venv/bin/python -m src.llm_edit.table
"""

from __future__ import annotations

import json
import statistics as st
from pathlib import Path

import pandas as pd

R = Path("results/llm_edit")
CITIES = ["NewYork", "Barcelona"]
MODELS = {"glm-5.3": "GLM 5.3 (API, low effort)", "claude-opus-5.5-chat": "Claude Opus 5.5 (claude.ai, thinking)"}


def e1(city):
    d = pd.read_csv("results/e1e2/cities.csv")
    x = d[(d.city == city) & (d.model == "DAV2") & (d.setting == "E1") & (d.subset == "px") & (d.band == "all")]
    return float(x.rmse.mean())


def e3(city):
    d = pd.read_csv("results/e3/cities.csv")
    x = d[(d.city == city) & (d.model == "DAV2") & (d.tiles == 10) & (d.subset == "px") & (d.band == "all")]
    return {int(r.draw): float(r.rmse) for r in x.itertuples()}


def fmt(v):
    return f"{v:.2f}"


def spread(xs):
    if not xs:
        return "n/a"
    if len(xs) == 1:
        return fmt(xs[0])
    return f"{fmt(st.mean(xs))} (median {fmt(st.median(xs))}, {fmt(min(xs))} to {fmt(max(xs))})"


def rhos(xs, rho) -> str:
    """rho of the mean and of the median RMSE (rho is linear in RMSE, so these equal mean and median rho)."""
    if len(xs) == 1:
        return fmt(rho(xs[0]))
    return f"mean {fmt(rho(st.mean(xs)))}, median {fmt(rho(st.median(xs)))}"


def main() -> None:
    ceil = json.loads((R / "ceiling.json").read_text())
    base = json.loads((R / "baselines.json").read_text())
    scores = {m: json.loads((R / m / "test_scores.json").read_text()) for m in MODELS if (R / m / "test_scores.json").exists()}
    md = ["# LLM edit of DAV2's last layer: results", "",
          "Pixel RMSE (m) on the target test half. All rows start from DAV2 E2 seed 0 and change only",
          "the last layer (33 numbers) except E3 (whole network). Information: the 10 labelled tiles of",
          "E3 draws d0 to d2. rho = (E2 - row) / (E2 - E1). LLM rows: final = edit 3 (fixed in advance),",
          "one-shot = edit 1. Setting: adaptation with target labels (reported with E3).", ""]
    for c in CITIES:
        E1, E2 = e1(c), ceil[c]["E2"]["px|all"]["rmse"]
        rho = lambda v: (E2 - v) / (E2 - E1)
        draws = ["d0", "d1", "d2"]
        aff = [base[c][d]["affine"]["px|all"]["rmse"] for d in draws]
        head = [base[c][d]["head_fit"]["px|all"]["rmse"] for d in draws]
        e3d = e3(c)
        md += [f"## {c}", "", "| Row | Test RMSE | rho |", "|---|---|---|",
               f"| E2, no edit | {fmt(E2)} | 0 |",
               f"| Scale and offset (2 numbers), 3 draws | {spread(aff)} | {rhos(aff, rho)} |",
               f"| Gradient fit (33 weights), 3 draws | {spread(head)} | {rhos(head, rho)} |"]
        for m, label in MODELS.items():
            if m not in scores:
                continue
            for cond in ("A", "B"):
                runs = [v for v in scores[m].values() if v["city"] == c and v["condition"] == cond and v["rounds_done"] == 3]
                if not runs:
                    continue
                fin = [v["edits"][-1]["px|all"]["rmse"] for v in runs]
                one = [v["edits"][0]["px|all"]["rmse"] for v in runs]
                md.append(f"| {label}, cond {cond}, final, {len(runs)} runs | {spread(fin)} | {rhos(fin, rho)}; {sum(x > E2 for x in fin)} of {len(fin)} worse than E2 |")
                md.append(f"| {label}, cond {cond}, one-shot, {len(runs)} runs | {spread(one)} | {rhos(one, rho)}; {sum(x > E2 for x in one)} of {len(one)} worse than E2 |")
        md += [f"| E3, whole network, 10 tiles, 3 draws | {spread(list(e3d.values()))} | {rhos(list(e3d.values()), rho)} |",
               f"| Ceiling (33 weights fitted on test; diagnostic) | {fmt(ceil[c]['ceiling_head']['px|all']['rmse'])} | "
               f"{fmt(rho(ceil[c]['ceiling_head']['px|all']['rmse']))} |",
               f"| E1, trained locally | {fmt(E1)} | 1 |", ""]

        # head to head on draw 0, condition A
        md += [f"### {c}, draw 0, condition A: same tiles, same prompt", "",
               "| Model, try | 10-tile RMSE edit 1 / 2 / 3 | Test RMSE edit 1 / 2 / 3 | Test bias >30 m (final) | Test bias 0-3 m (final) |",
               "|---|---|---|---|---|"]
        for m, label in MODELS.items():
            for k, v in sorted(scores.get(m, {}).items()):
                if v["city"] == c and v["draw"] == 0 and v["condition"] == "A":
                    tr = " / ".join(fmt(e["train_rmse"]) for e in v["edits"])
                    te = " / ".join(fmt(e["px|all"]["rmse"]) for e in v["edits"])
                    f = v["edits"][-1]
                    md.append(f"| {label}, t{v['try']} | {tr} | {te} | {f['px|>30']['bias']:+.1f} | {f['px|0-3']['bias']:+.1f} |")
        g = base[c]["d0"]
        md += [f"| Gradient fit | (10 tiles: see baselines) | {fmt(g['head_fit']['px|all']['rmse'])} | "
               f"{g['head_fit']['px|>30']['bias']:+.1f} | {g['head_fit']['px|0-3']['bias']:+.1f} |",
               f"| E3 draw 0 | | {fmt(e3d[0])} | | |", ""]

        if "glm-5.3" in scores:
            runs = [v for v in scores["glm-5.3"].values() if v["city"] == c]
            beat_e2 = sum(v["edits"][-1]["px|all"]["rmse"] < E2 for v in runs)
            beat_fit = sum(v["edits"][-1]["px|all"]["rmse"] < base[c][f"d{v['draw']}"]["head_fit"]["px|all"]["rmse"]
                           for v in runs)
            md += [f"GLM final edits in {c}: {beat_e2} of {len(runs)} beat E2; {beat_fit} of {len(runs)} beat the "
                   "gradient fit on the same draw.", ""]
    (R / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
