"""Build the report's tables (LaTeX) and figures (PDF) from results/.

Inputs: results/e1e2/cities.csv and results/e3/cities.csv (written by
src.eval.e1e2_table and src.eval.e3_table), configs/splits/, results/model_params.json.
Outputs: report/tables/*.tex, report/figures/*.pdf. Nothing is typed by hand.

Usage: .venv/bin/python -m src.eval.report_assets
"""

from __future__ import annotations

import json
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
    return x.groupby(["city", "model", "setting"], as_index=False)[["rmse", "mae", "bias"]].mean()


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
                out.append(f"{lead} & {n} & {x.mean():.2f} & {rho.mean():.2f} ({rho.min():.2f} to {rho.max():.2f}) \\\\")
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
    ax.set_xticks(x, [NAMES[c] for c in TARGETS])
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


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    table_split(); table_models(); table_gamma("px", "gamma"); table_gamma("bldg", "gamma_bldg"); table_rho()
    fig_split(); fig_gamma(); fig_fewshot(); fig_bands()
    print("wrote", sorted(p.name for p in TAB.iterdir()), sorted(p.name for p in FIG.iterdir()))


if __name__ == "__main__":
    main()
