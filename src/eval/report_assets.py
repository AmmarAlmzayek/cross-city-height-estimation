"""Build the report's tables (LaTeX) and figures (PDF) from results/.

Inputs: results/e1e2/cities.csv and results/e3/cities.csv (written by
src.eval.e1e2_table and src.eval.e3_table), configs/splits/, results/model_params.json.
Outputs: report/tables/*.tex, report/figures/*.pdf. Nothing is typed by hand.

Usage: .venv/bin/python -m src.eval.report_assets
"""

from __future__ import annotations

import json
import statistics as st
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TARGETS = ["NewYork", "Barcelona", "Rio", "SanDiego", "Brasilia"]
E3_TARGETS = ["NewYork", "Barcelona", "SanDiego"]
NAMES = {"NewYork": "New York", "Barcelona": "Barcelona", "Rio": "Rio", "SanDiego": "San Diego",
         "Brasilia": "Brasilia"}
TRAINED = ["UNET", "BINS", "DAV2", "DA3"]
COLORS = {"UNET": "#2a78d6", "BINS": "#eb6834", "DAV2": "#1baf7a", "DA3": "#8a5cd6", "RS3DAda": "#eda100"}
BANDS = ["0-3", "3-10", "10-30", ">30"]
SPLITS = Path("configs/splits")
TAB, FIG = Path("report/tables"), Path("report/figures")

plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 8, "legend.fontsize": 7,
                     "legend.frameon": False, "figure.dpi": 150})
COL_W = 3.5  # IEEE column width, inches


def e12() -> pd.DataFrame:
    d = pd.read_csv("results/e1e2/cities.csv")
    d["setting"] = d["setting"].str.replace(" (zero-shot)", "", regex=False)
    return d


def seed_mean(d: pd.DataFrame, subset="px", band="all") -> pd.DataFrame:
    """Mean over seeds of rmse/bias per (city, model, setting)."""
    x = d[(d.subset == subset) & (d.band == band)]
    # statistics.mean, as in src/eval/e1e2_table.py, so rounding matches summary.md
    return x.groupby(["city", "model", "setting"], as_index=False)[["rmse", "mae", "bias"]].agg(
        lambda s: st.mean(s.tolist()))


def lookup(m: pd.DataFrame, city, model, setting, col="rmse"):
    v = m[(m.city == city) & (m.model == model) & (m.setting == setting)][col]
    return float(v.iloc[0]) if len(v) else np.nan


def f2(v):
    return "n/a" if np.isnan(v) else f"{v:.2f}"


# ---------------------------------------------------------------- tables

def table_split():
    lines = (SPLITS / "README.txt").read_text().splitlines()
    rows = [l.split() for l in lines if l.split() and l.split()[0] in TARGETS + ["Berlin", "Copenhagen", "Portsmouth", "NewDelhi", "Sydney", "SaoLuis"]]
    tiles = pd.read_csv("results/dfc2023_inspect/tiles.csv") if Path("results/dfc2023_inspect/tiles.csv").exists() else None
    out = [r"\begin{tabular}{llrrrr}", r"\toprule",
           r"City & Role & Tiles & Train & Test / val & Buffer \\", r"\midrule"]
    for r in rows:
        city, role, n, tr, te, dr = r[:6]
        name = NAMES.get(city, {"NewDelhi": "New Delhi", "SaoLuis": "Sao Luis"}.get(city, city))
        out.append(f"{name} & {role} & {n} & {tr} & {te} & {dr} \\\\")
        if city == "Brasilia":
            out.append(r"\midrule")
    out += [r"\midrule", r"Source total & & & 955 & 86 & \\", r"\bottomrule", r"\end{tabular}"]
    (TAB / "split.tex").write_text("\n".join(out) + "\n")


def table_models():
    p = json.loads(Path("results/model_params.json").read_text())
    rows = [
        ("UNET", "M1, T0", "U-Net, ResNet-34", "ImageNet", p["UNET"]),
        ("BINS", "M2, T0", "UNET + 128 bins", "ImageNet", p["BINS"]),
        ("DAV2", "M1, T1", "ViT-B + DPT", "rel. depth", p["DAV2"]),
        ("DA3", "M1, T1", "ViT-B + DualDPT", "any-view depth", p["DA3"]),
        ("RS3DAda", "M1, T2+T3", "ViT-L + DPT", "synthetic, UDA", p["RS3DAda"]),
    ]
    out = [r"\begin{tabular}{lllll}", r"\toprule",
           r"Model & Class & Architecture & Pretraining & Params \\", r"\midrule"]
    for name, cls, arch, pre, n in rows:
        ps = f"{n / 1e6:.1f}M"
        out.append(f"{name} & {cls} & {arch} & {pre} & {ps} \\\\")
    out += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "models.tex").write_text("\n".join(out) + "\n")


def table_gamma(subset="px", name="gamma"):
    m = seed_mean(e12(), subset)
    models = [mo for mo in TRAINED if (m.model == mo).any()]
    head = " & ".join([r"\multicolumn{3}{c}{" + mo + "}" for mo in models])
    cm = " ".join([rf"\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(models))])
    sub = " & ".join(["E1 & E2 & $\\gamma$"] * len(models))
    out = [r"\begin{tabular}{l" + "rrr" * len(models) + "r}", r"\toprule",
           f"& {head} & RS3DAda \\\\", cm, f"City & {sub} & E2 \\\\", r"\midrule"]
    for c in TARGETS:
        cells = []
        e2s = [lookup(m, c, mo, "E2") for mo in models]
        best = np.nanmin(e2s)
        for mo in models:
            e1, e2 = lookup(m, c, mo, "E1"), lookup(m, c, mo, "E2")
            e2s_ = f"\\textbf{{{e2:.2f}}}" if e2 == best else f"{e2:.2f}"
            cells += [f2(e1), e2s_, f2(e2 / e1)]
        cells.append(f2(lookup(m, c, "RS3DAda", "E2")))
        out.append(f"{NAMES[c]} & " + " & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    (TAB / f"{name}.tex").write_text("\n".join(out) + "\n")


def table_gamma_t(subset="bldg", name="gamma_bldg"):
    """Same numbers as table_gamma, transposed (models as rows, cities as columns) to fit one column."""
    m = seed_mean(e12(), subset)
    models = [mo for mo in TRAINED if (m.model == mo).any()]
    best = {c: np.nanmin([lookup(m, c, mo, "E2") for mo in models]) for c in TARGETS}
    out = [r"\begin{tabular}{@{}ll" + "r" * len(TARGETS) + "@{}}", r"\toprule",
           "Model & & " + " & ".join(NAMES[c] for c in TARGETS) + r" \\", r"\midrule"]
    for i, mo in enumerate(models):
        if i:
            out.append(r"\addlinespace")
        e1 = [lookup(m, c, mo, "E1") for c in TARGETS]
        e2 = [lookup(m, c, mo, "E2") for c in TARGETS]
        out.append(f"{mo} & E1 & " + " & ".join(f2(v) for v in e1) + r" \\")
        out.append(" & E2 & " + " & ".join(f"\\textbf{{{v:.2f}}}" if v == best[c] else f"{v:.2f}"
                                          for v, c in zip(e2, TARGETS)) + r" \\")
        out.append(r" & $\gamma$ & " + " & ".join(f2(b / a) for a, b in zip(e1, e2)) + r" \\")
    out += [r"\addlinespace", "RS3DAda & E2 & " + " & ".join(f2(lookup(m, c, "RS3DAda", "E2")) for c in TARGETS) + r" \\",
            r"\bottomrule", r"\end{tabular}"]
    (TAB / f"{name}.tex").write_text("\n".join(out) + "\n")


def table_bands_full():
    """Appendix: pixel RMSE and signed bias per true-height band, every model, city and setting (seed means)."""
    d = e12()
    models = [(mo, se) for mo in TRAINED for se in ("E1", "E2")] + [("RS3DAda", "E2")]
    out = [r"\begin{tabular}{@{}lll" + "rr" * len(BANDS) + "@{}}", r"\toprule",
           " & & & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{b.replace('>', '$>$').replace('-', ' to ')} m}}" for b in BANDS) + r" \\",
           " ".join(rf"\cmidrule(lr){{{4 + 2 * i}-{5 + 2 * i}}}" for i in range(len(BANDS))),
           "City & Model & Set. & " + " & ".join(["RMSE & bias"] * len(BANDS)) + r" \\", r"\midrule"]
    ms = {b: seed_mean(d, "px", b) for b in BANDS}
    for i, c in enumerate(TARGETS):
        if i:
            out.append(r"\addlinespace")
        for j, (mo, se) in enumerate(models):
            cells = []
            for b in BANDS:
                r, bi = lookup(ms[b], c, mo, se), lookup(ms[b], c, mo, se, "bias")
                if np.isnan(r):  # no true heights in this band (San Diego, Brasilia above 30 m)
                    cells += ["n/a", "n/a"]
                else:
                    cells += [f"{r:.1f}", "0.0" if abs(bi) < 0.05 else f"{bi:+.1f}".replace("-", "$-$")]
            out.append(f"{NAMES[c] if j == 0 else ''} & {mo} & {se} & " + " & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "bands_full.tex").write_text("\n".join(out) + "\n")

def table_training():
    """Appendix: training settings per model. Values as passed by scripts/run_e1e2.sh and scripts/run_e3.sh
    to src/train.py (defaults from src/train.py where a script passes nothing)."""
    rows = [
        ("Initial weights", "ImageNet", "ImageNet", "DAV2", "DA3"),
        ("Output", "linear", "128 bins", "ReLU", r"lin.\,$\times$10"),
        ("Extra loss", "none", "chamfer", "none", "none"),
        ("LR, E1 and E2", "3e-4", "3e-4", "5e-5", "5e-5"),
        ("Backbone LR", "same", "same", "5e-6", "5e-6"),
        ("LR, E3", "1e-4", "n/a", "1.7e-5", "1.7e-5"),
        ("Batch", "8", "8", r"4$\times$2", r"4$\times$2"),
        ("Steps, E1 and E2", "5000", "5000", "5000", "5000"),
        ("Steps, E3", "1000", "n/a", "1000", "1000"),
        ("Warm-up, E1 and E2 / E3", "200/50", "200", "200/50", "200/50"),
        ("Input size (px)", "512", "512", "518", "518"),
    ]
    out = [r"\begin{tabular}{@{}lllll@{}}", r"\toprule", r" & UNET & BINS & DAV2 & DA3 \\", r"\midrule"]
    out += [" & ".join(r) + r" \\" for r in rows]
    out += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "training.tex").write_text("\n".join(out) + "\n")


def e3_frame():
    d = pd.read_csv("results/e3/cities.csv")
    d = d[(d.subset == "px") & (d.band == "all")]
    return d


def table_rho():
    d = e3_frame()
    m = seed_mean(e12())
    models = [mo for mo in ["UNET", "DAV2", "DA3"] if (d.model == mo).any()]
    out = [r"\begin{tabular}{ll" + "rrr" * 1 + "rr}", r"\toprule",
           r"City & Model & E1 & E2 & $n$ & E3 & $\rho$ \\", r"\midrule"]
    for c in E3_TARGETS:
        for mo in models:
            e1 = lookup(m, c, mo, "E1")
            e2 = e2_s0(c, mo)  # E3 starts from the seed-0 source model
            for i, n in enumerate([10, 25]):
                x = d[(d.city == c) & (d.model == mo) & (d.tiles == n)]["rmse"]
                if not len(x):
                    continue
                rho = (e2 - x) / (e2 - e1)
                lead = f"{NAMES[c]} & {mo} & {e1:.2f} & {e2:.2f}" if i == 0 else "& & &"
                out.append(f"{lead} & {n} & {st.mean(x.tolist()):.2f} & {st.mean(rho.tolist()):.2f} ({rho.min():.2f} to {rho.max():.2f}) \\\\")
        if c != E3_TARGETS[-1]:
            out.append(r"\midrule")
    out += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "rho.tex").write_text("\n".join(out) + "\n")


def e2_s0(city, model):
    d = pd.read_csv("results/e1e2/cities.csv", dtype={"seed": str})
    x = d[(d.city == city) & (d.model == model) & (d.setting == "E2") & (d.seed == "0")
          & (d.subset == "px") & (d.band == "all")]["rmse"]
    return float(x.iloc[0])


# ---------------------------------------------------------------- figures

def fig_split():
    fig, axes = plt.subplots(1, 5, figsize=(2 * COL_W, 1.55))
    for ax, c in zip(axes, TARGETS):
        tr = set((SPLITS / f"{c}_train.txt").read_text().split())
        te = set((SPLITS / f"{c}_test.txt").read_text().split())
        allt = [p.name for p in Path("data/raw/dfc2023/track2/rgb").glob(f"*_{c}_*.tif")]
        for t in allt:
            lat, lon = map(float, t[:-4].split("_")[-2:])
            col = "#2a78d6" if t in tr else ("#eb6834" if t in te else "#b0b0b0")
            ax.scatter(lon, lat, s=5, c=col, linewidths=0)
        ax.set_title(NAMES[c])
        ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal", adjustable="datalim")
        for s in ax.spines.values():
            s.set_visible(False)
    h = [plt.Line2D([], [], ls="", marker="o", ms=3, c=col) for col in ["#2a78d6", "#b0b0b0", "#eb6834"]]
    fig.legend(h, ["local-train half (E1, E3)", "buffer (dropped)", "test half (all scores)"],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(FIG / "split.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_gamma():
    m = seed_mean(e12())
    models = [mo for mo in TRAINED if (m.model == mo).any()]
    fig, ax = plt.subplots(figsize=(COL_W, 1.8))
    w = 0.8 / len(models)
    x = np.arange(len(TARGETS))
    for i, mo in enumerate(models):
        g = [lookup(m, c, mo, "E2") / lookup(m, c, mo, "E1") for c in TARGETS]
        ax.bar(x + (i - (len(models) - 1) / 2) * w, g, w * 0.92, color=COLORS[mo], label=mo)
    ax.axhline(1, color="#444", lw=0.6, ls="--")
    ax.set_xticks(x, [NAMES[c] for c in TARGETS], fontsize=7)
    ax.set_ylabel(r"$\gamma$ = RMSE(E2) / RMSE(E1)")
    ax.legend(ncol=len(models), loc="upper center", bbox_to_anchor=(0.5, 1.18))
    fig.tight_layout()
    fig.savefig(FIG / "gamma.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_fewshot():
    d = e3_frame()
    m = seed_mean(e12())
    models = [mo for mo in ["UNET", "DAV2", "DA3"] if (d.model == mo).any()]
    fig, axes = plt.subplots(1, 3, figsize=(2 * COL_W, 1.7))
    for ax, c in zip(axes, E3_TARGETS):
        for mo in models:
            xs, ys, lo, hi = [0], [e2_s0(c, mo)], [0], [0]
            for n in [10, 25]:
                v = d[(d.city == c) & (d.model == mo) & (d.tiles == n)]["rmse"]
                if len(v):
                    xs.append(n); ys.append(v.mean()); lo.append(v.mean() - v.min()); hi.append(v.max() - v.mean())
            ax.errorbar(xs, ys, yerr=[lo, hi], color=COLORS[mo], marker="o", ms=3, lw=1, capsize=2, label=mo)
            ax.axhline(lookup(m, c, mo, "E1"), color=COLORS[mo], lw=0.8, ls=":")
        ax.set_title(NAMES[c]); ax.set_xticks([0, 10, 25]); ax.set_xlabel("labelled target tiles")
    axes[0].set_ylabel("pixel RMSE (m)")
    axes[0].legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "fewshot.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_bands():
    d = e12()
    x = d[(d.subset == "px")].groupby(["city", "model", "setting", "band"], as_index=False)["bias"].mean()
    e3 = pd.read_csv("results/e3/cities.csv")
    e3 = e3[(e3.subset == "px") & (e3.tiles == 25)].groupby(["city", "model", "band"], as_index=False)["bias"].mean()
    models = ["UNET", "DAV2"] + (["DA3"] if (x.model == "DA3").any() else [])
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.9), sharey=True)
    for ax, c in zip(axes, ["NewYork", "Barcelona"]):
        for mo in models:
            for setting, ls in [("E1", "-"), ("E2", "--")]:
                y = [x[(x.city == c) & (x.model == mo) & (x.setting == setting) & (x.band == b)]["bias"].mean() for b in BANDS]
                ax.plot(range(4), y, ls=ls, marker="o", ms=2.5, lw=1, color=COLORS[mo])
            y = [e3[(e3.city == c) & (e3.model == mo) & (e3.band == b)]["bias"].mean() for b in BANDS]
            if not np.all(np.isnan(y)):
                ax.plot(range(4), y, ls=":", marker="s", ms=2.5, lw=1, color=COLORS[mo])
        ax.axhline(0, color="#444", lw=0.5)
        ax.set_xticks(range(4), ["0-3", "3-10", "10-30", ">30"]); ax.set_xlabel("true height (m)")
        ax.set_title(NAMES[c])
    axes[0].set_ylabel("signed bias (m)")
    h = [plt.Line2D([], [], color=COLORS[mo]) for mo in models] + \
        [plt.Line2D([], [], color="#444", ls=ls) for ls in ["-", "--", ":"]]
    fig.legend(h, models + ["E1", "E2", "E3 (n=25)"], ncol=3 + len(models) // 3, loc="lower center",
               bbox_to_anchor=(0.5, -0.1), fontsize=6.5)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(FIG / "bands.pdf", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- new assets (2026-11-29)

def numbers():
    """Single numbers quoted in the text, as LaTeX macros (report/tables/numbers.tex)."""
    d = e12()
    out = ["% Generated by src/eval/report_assets.py. Do not edit."]
    # share of New York test pixels above 30 m, and their share of DAV2 E2's squared error
    x = d[(d.city == "NewYork") & (d.model == "DAV2") & (d.setting == "E2") & (d.subset == "px")]
    px, sq = [], []
    for seed, g in x.groupby("seed"):
        a, t = g[g.band == "all"].iloc[0], g[g.band == ">30"].iloc[0]
        px.append(t.n / a.n)
        sq.append(t.n * t.rmse ** 2 / (a.n * a.rmse ** 2))
    out.append(rf"\newcommand{{\nyTallPx}}{{{100 * st.mean(px):.1f}}}")
    out.append(rf"\newcommand{{\nyTallSq}}{{{100 * st.mean(sq):.0f}}}")
    (TAB / "numbers.tex").write_text("\n".join(out) + "\n")


def table_settings():
    rows = [
        (r"\multicolumn{6}{l}{\emph{Direct transfer (no target data)}}", None),
        ("L", "E2", "6 sources", "none", "none", "none"),
        ("S", "zero-shot", "Berlin", "none", "none", "Berlin val."),
        (r"\multicolumn{6}{l}{\emph{Zero-shot reference (not ranked)}}", None),
        ("L", "RS3DAda", "synthetic + UDA", "none", "none", "none"),
        (r"\multicolumn{6}{l}{\emph{In-domain reference}}", None),
        ("L", "E1", "local half", "local half", "local half", "none"),
        (r"\multicolumn{6}{l}{\emph{Adaptation with target labels}}", None),
        ("L", "E3", "E2 model", "10 or 25 tiles", "same", "none"),
        ("L", "output layer", "E2 model", "10 tiles", "same", "none"),
        ("L", "LLM edit", "E2 model", "10 tiles", "same", "none"),
        ("S", "few-shot", "Berlin model", "1 to 25 images", "same", "Copenhagen"),
        ("S", "calibration", "Berlin model", "10 images", "same", "Copenhagen"),
        (r"\multicolumn{6}{l}{\emph{Diagnostic only}}", None),
        ("L", "ceiling", "E2 model", "test half", "test half", "none"),
    ]
    out = [r"\begin{tabular}{@{}llL{1.35cm}L{1.3cm}L{0.85cm}L{1.65cm}@{}}", r"\toprule",
           r"P. & Setting & Trains on & Target labels & Target images & Selection data \\", r"\midrule"]
    for i, r in enumerate(rows):
        if r[1] is None:  # group heading: space above (except the first), bold
            if i:
                out.append(r"\addlinespace")
            out.append(r[0].replace(r"\emph{", r"\textbf{") + r" \\")
        else:
            out.append(" & ".join(r) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "settings.tex").write_text("\n".join(out) + "\n")


def table_protocols():
    # Protocol S entries come from the Experiment Atlas (TODO: read from results/protocol_s/).
    rows = [
        ("Source cities", "Berlin", "6 cities"),
        ("Target cities", "New York, San Diego", "5 cities"),
        ("Target test", "sealed, scored once", "fixed test half"),
        ("Gap adapt / test", r"$\ge$535 m", "256 m"),
        ("Main model", "ResNet-34 U-Net, 2 heads", "4 models"),
        ("Few-shot update", "17-parameter head", "whole network"),
        ("Few-shot steps", "200", "1000"),
        ("Repeats", "5 seeds", "3 draws, 2 seeds"),
        ("Metric", "building MAE", "pixel RMSE"),
        ("In-domain model", "no", "yes"),
        (r"$\gamma$, $\rho$", "no", "yes"),
    ]
    out = [r"\begin{tabular}{@{}L{2.2cm}L{2.9cm}L{2.4cm}@{}}", r"\toprule",
           r" & Protocol S & Protocol L \\", r"\midrule"]
    out += [" & ".join(r) + r" \\" for r in rows]
    out += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "protocols.tex").write_text("\n".join(out) + "\n")


def table_output():
    R = Path("results/llm_edit")
    base = json.loads((R / "baselines.json").read_text())
    ceil = json.loads((R / "ceiling.json").read_text())
    glm = json.loads((R / "glm-5.3" / "test_scores.json").read_text())
    m = seed_mean(e12())
    e3 = e3_frame()
    cities = ["NewYork", "Barcelona"]
    out = [r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
           r" & \multicolumn{2}{c}{New York} & \multicolumn{2}{c}{Barcelona} \\",
           r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
           r"Row & RMSE & $\rho$ & RMSE & $\rho$ \\", r"\midrule"]

    def cells(vals, c):
        E2, E1 = ceil[c]["E2"]["px|all"]["rmse"], lookup(m, c, "DAV2", "E1")
        rho = [(E2 - v) / (E2 - E1) for v in vals]
        if len(vals) == 1:
            return [f"{vals[0]:.2f}", f"{rho[0]:.2f}"]
        return [f"{st.mean(vals):.2f}", f"{st.mean(rho):.2f}"]

    def glm_vals(c, cond, k):
        return [v["edits"][k]["px|all"]["rmse"] for v in glm.values()
                if v["city"] == c and v["condition"] == cond and v["rounds_done"] == 3]

    def row(label, f):
        out.append(label + " & " + " & ".join(sum((f(c) for c in cities), [])) + r" \\")

    row("E2, no change", lambda c: [f"{ceil[c]['E2']['px|all']['rmse']:.2f}", "0"])
    row("Scale and offset", lambda c: cells([base[c][d]["affine"]["px|all"]["rmse"] for d in ("d0", "d1", "d2")], c))
    row("Gradient fit", lambda c: cells([base[c][d]["head_fit"]["px|all"]["rmse"] for d in ("d0", "d1", "d2")], c))
    for cond in ("A", "B"):
        row(f"WSP (GLM) {cond}, mean", lambda c, cond=cond: cells(glm_vals(c, cond, -1), c))
        row(f"WSP (GLM) {cond}, median", lambda c, cond=cond: cells([st.median(glm_vals(c, cond, -1))], c))
    row("E3, whole network", lambda c: cells(e3[(e3.city == c) & (e3.model == "DAV2") & (e3.tiles == 10)]["rmse"].tolist(), c))
    out.append(r"\midrule")
    row("Ceiling (diagnostic)", lambda c: cells([ceil[c]["ceiling_head"]["px|all"]["rmse"]], c))
    row("E1, local training", lambda c: [f"{lookup(m, c, 'DAV2', 'E1'):.2f}", "1"])
    out += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "output.tex").write_text("\n".join(out) + "\n")


def fig_bandshare():
    t = pd.read_csv("results/dfc2023_inspect/tiles.csv")
    cols = ["px_0-3", "px_3-10", "px_10-30", "px_>30"]
    g = t.groupby("city")[cols].sum()
    g = g.div(g.sum(axis=1), axis=0) * 100
    sources = ["Berlin", "Copenhagen", "Portsmouth", "NewDelhi", "Sydney", "SaoLuis"]
    order = TARGETS + sources
    names = {**NAMES, "NewDelhi": "New Delhi", "SaoLuis": "Sao Luis"}
    fig, ax = plt.subplots(figsize=(COL_W, 2.3))
    y = np.arange(len(order))[::-1]
    left = np.zeros(len(order))
    shades = ["#d9d9d9", "#9ecae1", "#3182bd", "#08306b"]
    for col, sh, lab in zip(cols, shades, ["0 to 3 m", "3 to 10 m", "10 to 30 m", "above 30 m"]):
        v = g.loc[order, col].to_numpy()
        ax.barh(y, v, left=left, color=sh, height=0.75, label=lab)
        left += v
    ax.set_yticks(y, [names.get(c, c) + (" (T)" if c in TARGETS else "") for c in order])
    ax.set_xlim(0, 100); ax.set_xlabel("share of label pixels (%)")
    ax.axhline(y[len(TARGETS) - 1] - 0.5, color="#444", lw=0.5)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.45, 1.13), fontsize=6.5)
    fig.tight_layout()
    fig.savefig(FIG / "bandshare.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_grid():
    """RGB, truth, E1, E2, E3 (DAV2, seed 0, n=10 draw 0) on the saved example tile:
    the test-half tile with the highest mean true height (src/eval/export_examples.py)."""
    from src.data.dfc2023 import load_ndsm, load_rgb
    P = Path("data/preds/overview")
    tiles = json.loads((P / "tiles.json").read_text())
    runs = [("E1", "dav2_e1_{c}_s0"), ("E2", "dav2_e2_source_s0"), ("E3, 10 tiles", "dav2_e3_{c}_n10_d0")]
    cities = ["NewYork", "Barcelona"]
    fig, axes = plt.subplots(len(cities), 5, figsize=(2 * COL_W, 2.9))
    for r, c in enumerate(cities):
        t = tiles[c]
        h = load_ndsm(t)
        vmax = float(np.percentile(h, 99.5))
        axes[r, 0].imshow(load_rgb(t))
        axes[r, 1].imshow(h, cmap="viridis", vmin=0, vmax=vmax)
        for j, (lab, run) in enumerate(runs):
            pr = np.load(P / run.format(c=c) / f"{t}.npy").astype(np.float32)
            im = axes[r, 2 + j].imshow(pr, cmap="viridis", vmin=0, vmax=vmax)
            rm = float(np.sqrt(np.mean((pr - h) ** 2)))
            axes[r, 2 + j].set_xlabel(f"RMSE {rm:.1f} m", labelpad=1)
        axes[r, 0].set_ylabel(NAMES[c])
        cb = fig.colorbar(im, ax=axes[r, :].tolist(), fraction=0.015, pad=0.01)
        cb.set_label("m", labelpad=1)
    for j, lab in enumerate(["RGB", "truth"] + [l for l, _ in runs]):
        axes[0, j].set_title(lab)
    for a in axes.flat:
        a.set_xticks([]); a.set_yticks([])
    fig.savefig(FIG / "grid.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_wsp():
    """WSP test error over the three edits: median and interquartile range of the nine runs."""
    R = Path("results/llm_edit")
    base = json.loads((R / "baselines.json").read_text())
    ceil = json.loads((R / "ceiling.json").read_text())
    glm = json.loads((R / "glm-5.3" / "test_scores.json").read_text())
    col = {"A": "#1baf7a", "B": "#8a5cd6"}
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.8))
    for ax, c in zip(axes, ["NewYork", "Barcelona"]):
        for cond in ("A", "B"):
            runs = np.array([[e["px|all"]["rmse"] for e in v["edits"]] for v in glm.values()
                             if v["city"] == c and v["condition"] == cond and v["rounds_done"] == 3])
            q1, med, q3 = np.percentile(runs, [25, 50, 75], axis=0)
            x = [1, 2, 3]
            ax.plot(x, med, color=col[cond], marker="o", ms=3, lw=1, label=f"WSP {cond}")
            ax.fill_between(x, q1, q3, color=col[cond], alpha=0.2, lw=0)
        fit = st.mean(base[c][d]["head_fit"]["px|all"]["rmse"] for d in ("d0", "d1", "d2"))
        ax.axhline(ceil[c]["E2"]["px|all"]["rmse"], color="0.3", lw=0.8, ls="--", label="E2")
        ax.axhline(fit, color="0.3", lw=0.8, ls=":", label="gradient fit")
        ax.axhline(ceil[c]["ceiling_head"]["px|all"]["rmse"], color="0.3", lw=0.8, ls="-.", label="ceiling")
        ax.set_title(NAMES[c]); ax.set_xticks([1, 2, 3]); ax.set_xlabel("edit")
    axes[0].set_ylabel("pixel RMSE (m)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, fontsize=6, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(FIG / "wsp.pdf")
    plt.close(fig)


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    table_split(); table_models(); table_gamma("px", "gamma"); table_gamma_t("bldg", "gamma_bldg"); table_rho()
    fig_split(); fig_gamma(); fig_fewshot(); fig_bands()
    numbers(); table_settings(); table_protocols(); table_output(); fig_bandshare(); fig_grid(); fig_wsp(); table_bands_full(); table_training()
    print("wrote", sorted(p.name for p in TAB.iterdir()), sorted(p.name for p in FIG.iterdir()))


if __name__ == "__main__":
    main()
