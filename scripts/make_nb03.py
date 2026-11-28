"""Generate notebooks/03_experiments_overview.ipynb."""
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# Experiments overview: models, training and results (E1 to E4)

This notebook walks through everything trained so far for the leave-city-out benchmark on DFC2023, from the data split to the final numbers. It **does not train or run any model**: it reads files already produced on the GPU server.

- `configs/splits/`: which tiles each experiment trains and tests on
- `results/train_logs/<run>/`: `config.json` and `log.txt` of all 102 training runs
- `results/e1e2/`, `results/e3/`: per-tile error sums for every run, and the summary tables
- `results/model_params.json`: parameter counts
- `results/llm_edit/`: the LLM weight-editing experiment (section 8; plan in `docs/llm_edit_plan.md`)
- `data/preds/overview/`: saved predictions for one example tile per target city (made by `src/eval/export_examples.py`)

**The question.** A model trained in some cities is used in a city it has never seen. How much worse does it get, which model suffers least, and how much do a few labelled tiles from the new city help? Two numbers from the survey answer that:

- **gamma** = RMSE(trained on source cities, tested on target) / RMSE(trained on the target itself). How many times worse naive transfer is than training locally. 1 means no loss.
- **rho** = (RMSE(transfer) - RMSE(adapted)) / (RMSE(transfer) - RMSE(local)). The share of that gap an adaptation step closes. 1 means it fully catches up with local training.

RMSE (root mean squared error) is in metres of height, pooled over all pixels of a city's test half.
""")

code(r"""
import json, re, sys
from pathlib import Path

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
import os; os.chdir(ROOT)  # data paths in src/ are relative to the repo root

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Markdown, display

from src.data.dataset import read_split
from src.data.dfc2023 import city_of, load_ndsm, load_rgb

S = ROOT / "configs/splits"
TARGETS = ["NewYork", "Barcelona", "Rio", "SanDiego", "Brasilia"]
SOURCES = ["Berlin", "Copenhagen", "Portsmouth", "NewDelhi", "Sydney", "SaoLuis"]
MODELS = ["UNET", "BINS", "DAV2", "DA3"]
PRE = {"UNET": "", "BINS": "bins_", "DAV2": "dav2_", "DA3": "da3_"}
E3M = ["UNET", "DAV2", "DA3"]  # models with E3 runs
# fixed categorical colours (validated for colour-vision deficiency), one per model, never reassigned
COL = {"UNET": "#2a78d6", "BINS": "#eb6834", "DAV2": "#1baf7a", "DA3": "#8a5cd6", "RS3DAda": "#eda100"}
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e3", "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "font.size": 9})
pd.set_option("display.precision", 2)
""")

md(r"""
## 1. Data and the city split

DFC2023 Track 2: 512 x 512 px RGB satellite tiles at 0.5 m per pixel (so 256 m on a side), each with an **nDSM** label, the height above ground of every pixel in metres. 11 cities, one labelling process for all of them.

The cities are split into two groups:

- **6 source cities**, used only for training.
- **5 target cities**, each cut along its longer axis into a **train half** and a **test half**. Tiles within 128 m of the cut line on either side are dropped, so the halves are at least 256 m apart and no test tile overlaps a training tile. Every score in this notebook comes from a test half.

A small validation set (86 tiles) is held back from three source cities. It is only logged during training and never used to choose a model.
""")

code(r"""
rows = []
for c in TARGETS:
    rows.append({"city": c, "role": "target", "train half": len(read_split(S / f"{c}_train.txt")),
                 "test half": len(read_split(S / f"{c}_test.txt"))})
src_train, src_val = read_split(S / "source_train.txt"), read_split(S / "source_val.txt")
for c in SOURCES:
    rows.append({"city": c, "role": "source", "train half": sum(city_of(n) == c for n in src_train),
                 "test half": 0, "source-val": sum(city_of(n) == c for n in src_val)})
split = pd.DataFrame(rows).fillna(0).astype({"source-val": int})
display(split)
print(f"source training tiles: {len(src_train)}, source-val tiles: {len(src_val)}")
""")

md(r"""
### One example test tile per target city

The test tile with the highest mean height in each city. These same tiles are used for the prediction examples further down. Heights differ enormously between cities, which is the first reason transfer is hard: New York's tallest buildings are far above anything in most source cities.
""")

code(r"""
EX = json.loads((ROOT / "data/preds/overview/tiles.json").read_text())
fig, ax = plt.subplots(2, 5, figsize=(13, 5.4))
for j, c in enumerate(TARGETS):
    rgb, h = load_rgb(EX[c]), load_ndsm(EX[c])
    ax[0, j].imshow(rgb); ax[0, j].set_title(c)
    im = ax[1, j].imshow(h, cmap="viridis", vmin=0, vmax=np.percentile(h, 99.5))
    fig.colorbar(im, ax=ax[1, j], fraction=0.046, label="height (m)")
    ax[1, j].set_xlabel(f"max {h.max():.0f} m, mean {h.mean():.1f} m")
for a in ax.flat:
    a.set_xticks([]); a.set_yticks([]); a.grid(False)
ax[0, 0].set_ylabel("RGB input"); ax[1, 0].set_ylabel("true nDSM")
plt.tight_layout(); plt.show()
""")

md(r"""
## 2. What each experiment trains on and tests on

Example target: New York. The same is done for every target city.

| | Train on | Test on | Question |
|---|---|---|---|
| **E1** in-domain | New York train half only (42 tiles) | New York test half | How good is a model trained in the city itself? |
| **E2** direct transfer | The 6 source cities only (955 tiles), no New York data | New York test half | How good is it in a city it has never seen? |
| **E3** few-shot | The E2 model, then fine-tuned on 10 or 25 tiles of the New York train half | New York test half | Do a few labelled local tiles fix the drop? |
| **E4** height bands | nothing new | E1, E2 and E3 predictions | Which building heights fail? |

One E2 model per architecture and seed serves all five targets. E1 needs one model per city. E3 was run for UNET, DAV2 and DA3 on New York, Barcelona and San Diego, with 3 random draws of tiles per size.
""")

md(r"""
## 3. The models

All four trained models take the RGB tile and output a height in metres for every pixel.

- **UNET** (survey type M1, continuous regression): a U-Net from `segmentation_models_pytorch`. The encoder is a ResNet-34 with ImageNet classification weights; the decoder and the one-channel output layer start random. Built in `src/train.py` (`build_model`).
- **BINS** (type M2, distribution-aware): the same U-Net, but each pixel gets a probability over 128 height bins in 0 to 200 m and its height is the probability-weighted average of the bin centres. A small MLP on the encoder's deepest feature sets the bin widths per image (AdaBins style), and a chamfer loss pulls the bin centres onto the heights present. Our own head, `src/models/bins.py`.
- **DAV2** (type T1, pretrained depth prior): Depth Anything V2 Base, a DINOv2 ViT-B/14 backbone with a DPT neck and head, pretrained on millions of photos to predict relative depth. All of it (backbone, neck and head) starts from the released weights and is fine-tuned to output metres; no head was added. Tiles are resized 512 to 518 px for the ViT and back. `src/models/dav2.py`.
- **DA3** (type T1, added later): Depth Anything 3 Base, the newer model of the same family (DINOv2-style ViT-B backbone, DualDPT head), from the official `depth-anything-3` package. Its camera parts are dropped. Same recipe as DAV2 except the output: DA3's pretrained output is a log-depth that barely correlates with height on these tiles, and with a ReLU or softplus output its predictions fell to exactly 0 m within 80 steps and never recovered (most labels are 0 m, and the flat part of the activation passes no gradient). So height = 10 m x the head's linear output, clamped at 0 m only when scoring. `src/models/da3.py`.
- **RS3DAda** (reference): released weights from SynRS3D, trained on synthetic cities and other real datasets, never on DFC2023. Not trained here, only tested zero-shot, so it counts as direct transfer (E2).

Nothing is frozen in any model.
""")

code(r"""
params = json.loads((ROOT / "results/model_params.json").read_text())
LOGS = ROOT / "results/train_logs"
cfg = {m: json.loads((LOGS / f"{p}e2_source_s0/config.json").read_text())
       for m, p in PRE.items()}
pre = {"UNET": "ResNet-34 encoder (ImageNet)", "BINS": "ResNet-34 encoder (ImageNet)",
       "DAV2": "whole network (Depth Anything V2)", "DA3": "backbone and head (Depth Anything 3)"}
head = {"UNET": "1 channel, height in m", "BINS": "128 adaptive bins, expected value",
        "DAV2": "DPT head, retrained to metres", "DA3": "DualDPT head, linear x 10 m"}
tab = pd.DataFrame({m: {"parameters (M)": params[m] / 1e6, "pretrained part": pre[m], "output head": head[m],
                        "learning rate": f'{cfg[m]["lr"]:.0e}',
                        "backbone lr": f'{cfg[m]["lr"] * (cfg[m]["backbone_lr_factor"] if m in ("DAV2", "DA3") else 1):.0e}',
                        "batch x accum": f"{cfg[m]['bs']} x {cfg[m].get('accum', 1)}"} for m in MODELS}).T
display(tab)
""")

md(r"""
**Training recipe (same for all four in E1 and E2).** L1 loss (mean absolute error) on raw metres, AdamW optimiser, 200 warmup steps then cosine decay, exactly 5000 steps at an effective batch of 8 tiles, random flips and 90 degree rotations, fp16 mixed precision. No early stopping: the last checkpoint is the one scored, so no target data is used to pick a model. BINS adds its chamfer loss (weight 0.1).

**E3 recipe**, fixed in advance: start from the seed-0 E2 model, 1000 steps, 50 warmup, learning rate one third of the E1/E2 rate.

**Caveat on fairness:** DAV2 has 4x UNET's parameters and its whole network starts from a depth model, while UNET's decoder starts random. So DAV2 differs in size and in pretraining at once, and the runs here cannot separate the two. DA3 has the same size as DAV2 but is worse (section 5), so size alone does not explain DAV2's lead.
""")

md(r"""
## 4. Training

102 runs in total: E1 40 (4 models x 5 cities x 2 seeds), E2 8 (4 models x 2 seeds), E3 54 (3 models x 3 cities x 2 sizes x 3 draws). DA3's 30 runs were added after the first 72.

This section shows **training only**: what each model saw while its weights were being learned. No target test tile appears here. In particular the E2 models are trained on source cities alone; the target cities do not exist for them yet. Testing comes in sections 5 and 6.
""")

code(r"""
def parse(run):
    txt = (LOGS / run / "log.txt").read_text()
    tr = [(int(s), float(l)) for s, l in re.findall(r"step (\d+)/\d+\s+L1 ([\d.]+)", txt)]
    va = [(int(s), float(r)) for s, r in re.findall(r"step (\d+)\s+source-val MAE [\d.]+\s+RMSE ([\d.]+)", txt)]
    done = re.search(r"done in ([\d.]+) min", txt)
    return tr, va, float(done[1]) if done else np.nan

runs = sorted(p.name for p in LOGS.iterdir())
def kind(r):
    m = re.match(r"(?:(bins|dav2|da3)_)?(e[123])_", r)
    return (m[1] or "unet").upper(), m[2].upper()
count = pd.Series([kind(r) for r in runs]).value_counts().rename("runs")
count.index = pd.MultiIndex.from_tuples(count.index, names=["model", "experiment"])
mins = pd.Series({kind(r): parse(r)[2] for r in runs}).groupby(level=[0, 1]).mean().rename("minutes per run")
display(pd.concat([count, mins], axis=1).sort_index())
""")

md(r"""
### E2 training curves (the source-city models)

Left: training L1 loss. Right: RMSE on the source-val tiles (source cities only), logged every 1000 steps for monitoring. Solid line seed 0, dashed seed 1.
""")

code(r"""
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
for m, p in PRE.items():
    for s, ls in ((0, "-"), (1, "--")):
        tr, va, _ = parse(f"{p}e2_source_s{s}")
        ax[0].plot(*zip(*tr), ls, color=COL[m], lw=2, label=f"{m} seed {s}")
        ax[1].plot(*zip(*va), ls, color=COL[m], lw=2, marker="o", ms=5)
ax[0].set(xlabel="step", ylabel="train L1 (m)", ylim=(0, 6), title="training loss")
ax[1].set(xlabel="step", ylabel="RMSE (m)", title="source-val RMSE (monitoring only)")
ax[0].legend(ncol=4, fontsize=7.5, frameon=False)
plt.tight_layout(); plt.show()
""")

md(r"""
### E1 and E3 training curves for New York

E1 (left) trains from the pretrained starting weights on New York's 42 train tiles. E3 (right) starts from the E2 model and sees only 10 or 25 New York tiles. E3 starts lower because the model already knows height from the source cities. The UNET E3 curve starts high because the E2 UNET predicts about 0 m on New York imagery (section 5).
""")

code(r"""
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
for m, p in PRE.items():
    tr, _, _ = parse(f"{p}e1_NewYork_s0")
    ax[0].plot(*zip(*tr), color=COL[m], lw=2, label=m)
for m in E3M:
    p = PRE[m]
    for n, ls in ((10, "-"), (25, "--")):
        tr, _, _ = parse(f"{p}e3_NewYork_n{n}_d0")
        ax[1].plot(*zip(*tr), ls, color=COL[m], lw=2, label=f"{m}, {n} tiles")
ax[0].set(xlabel="step", ylabel="train L1 (m)", title="E1 New York (seed 0)")
ax[1].set(xlabel="step", ylabel="train L1 (m)", title="E3 New York (draw 0)")
for a in ax: a.legend(frameon=False, fontsize=8)
plt.tight_layout(); plt.show()
""")

md(r"""
## 5. E1 and E2 results: the transfer gap

**How testing works.** After training, each model is frozen (no more weight changes) and run once on every tile of a target city's **test half**. Its predicted heights are compared with the true nDSM, and the errors are pooled over all pixels of that half.

- **E1**: each city's own E1 model is tested on that city's test half.
- **E2**: the one source-trained model is tested on all five test halves. This is the first time it meets the target cities: nothing about them (images, labels or image statistics) was used before this point. That is what *direct transfer* means.
- Both are scored on the **same test tiles**, so gamma compares like with like. The target train halves are not used by E2 at all; they serve only E1 (and E3 in section 6).
- No adaptation to target images without labels (unsupervised domain adaptation, survey type T3) is done anywhere here.

RMSE per target test half, all pixels, mean over 2 seeds. RS3DAda has only the zero-shot (E2) column.
""")

code(r"""
e12 = pd.read_csv(ROOT / "results/e1e2/cities.csv")
e12["setting"] = e12["setting"].replace({"E2 (zero-shot)": "E2"})
def table(subset="px", band="all", key="rmse"):
    d = e12[(e12.subset == subset) & (e12.band == band)]
    return d.groupby(["city", "model", "setting"])[key].mean().unstack(["model", "setting"]).reindex(TARGETS)
rm = table()
res = pd.DataFrame(index=TARGETS)
for m in MODELS:
    res[f"{m} E1"], res[f"{m} E2"] = rm[(m, "E1")], rm[(m, "E2")]
    res[f"{m} gamma"] = rm[(m, "E2")] / rm[(m, "E1")]
res["RS3DAda E2"] = rm[("RS3DAda", "E2")]
display(res.style.format("{:.2f}").set_caption("pixel RMSE (m) and gamma = E2 / E1"))
""")

code(r"""
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw={"width_ratios": [3, 2]})
x, w = np.arange(len(TARGETS)), 0.095
for i, m in enumerate(MODELS):
    ax[0].bar(x + (2 * i - 4) * w, res[f"{m} E1"], w * 0.92, color=COL[m], alpha=0.45, label=f"{m} E1")
    ax[0].bar(x + (2 * i - 3) * w, res[f"{m} E2"], w * 0.92, color=COL[m], label=f"{m} E2")
ax[0].bar(x + 4 * w, res["RS3DAda E2"], w * 0.92, color=COL["RS3DAda"], label="RS3DAda zero-shot")
ax[0].set_xticks(x, TARGETS); ax[0].set_ylabel("pixel RMSE (m)")
ax[0].set_title("E1 (light, trained locally) vs E2 (solid, transferred)")
ax[0].legend(ncol=3, fontsize=7, frameon=False)
for i, m in enumerate(MODELS):
    ax[1].bar(x + (i - 1.5) * 0.2, res[f"{m} gamma"], 0.18, color=COL[m], label=m)
ax[1].axhline(1, color="#555", lw=1)
ax[1].set_xticks(x, TARGETS, rotation=20); ax[1].set_ylabel("gamma")
ax[1].set_title("gamma = E2 / E1 (1 = no loss from transfer)")
ax[1].legend(frameon=False, fontsize=8)
plt.tight_layout(); plt.show()
""")

md(r"""
**Reading it**

- Transfer clearly hurts in 4 of 5 cities (gamma above 1). Rio is the exception: its two halves differ and the 36 local tiles are few, so its E1 is weak.
- **DAV2 is best everywhere**, in-domain and transferred, and has the smallest gamma in 2 of 5 cities (New York, Brasilia). In Brasilia UNET and BINS degrade 2.5x and 3.4x, DAV2 only 1.3x.
- **DA3 is worse than DAV2 in all 10 cells** (0.2 to 4.3 m), about level with UNET. Its gamma is the smallest in Barcelona (1.06) and San Diego (1.06), but only because its in-domain (E1) model is also weak; its E2 error is higher than DAV2's there. A smaller gamma is only good news when the errors are low too.
- **BINS is no better than UNET.** The bin head does not help under city change.
- **The city matters more than the model.** Errors run from about 2 m (San Diego, Brasilia, low-rise) to 13 to 23 m (New York), a far bigger spread than between models in one city.
- **New York collapse:** the E2 UNET and BINS models predict about 0 m almost everywhere on New York (RMSE 22.99 m equals the error of predicting all zeros). New York's imagery is low-contrast; this is a failure of the model, not a bug. **DA3 nearly collapses too**: its mean New York prediction is 0.5 m against a true mean of 12.1 m (RMSE 22.42 m). Only DAV2 and RS3DAda keep real heights there.
""")

md(r"""
### Example predictions (direct transfer)

Same tiles as in section 1. Columns: input, truth, DAV2 trained locally (E1), the four transferred E2 models (seed 0), and the error map of DAV2 E2 (prediction minus truth; blue = too low, red = too high). Each row shares one height colour scale. RMSE under each panel is for this one tile only.
""")

code(r"""
P = ROOT / "data/preds/overview"
def pred(run, tile): return np.load(P / run / f"{tile}.npy").astype(np.float32)
cols = [("DAV2 E1", lambda c, t: pred(f"dav2_e1_{c}_s0", t)),
        ("UNET E2", lambda c, t: pred("e2_source_s0", t)),
        ("BINS E2", lambda c, t: pred("bins_e2_source_s0", t)),
        ("DAV2 E2", lambda c, t: pred("dav2_e2_source_s0", t)),
        ("DA3 E2", lambda c, t: pred("da3_e2_source_s0", t))]
fig, ax = plt.subplots(5, 8, figsize=(17, 11))
for i, c in enumerate(TARGETS):
    t = EX[c]; rgb, h = load_rgb(t), load_ndsm(t)
    vmax = np.percentile(h, 99.5)
    ax[i, 0].imshow(rgb); ax[i, 0].set_ylabel(c)
    ax[i, 1].imshow(h, cmap="viridis", vmin=0, vmax=vmax)
    for j, (name, f) in enumerate(cols):
        p = f(c, t)
        ax[i, 2 + j].imshow(p, cmap="viridis", vmin=0, vmax=vmax)
        ax[i, 2 + j].set_xlabel(f"RMSE {np.sqrt(((p - h) ** 2).mean()):.1f} m")
    err = dict(cols)["DAV2 E2"](c, t) - h
    lim = np.percentile(np.abs(err), 99)
    im = ax[i, 7].imshow(err, cmap="RdBu_r", vmin=-lim, vmax=lim)
    fig.colorbar(im, ax=ax[i, 7], fraction=0.046, label="m")
for j, name in enumerate(["RGB", "truth"] + [n for n, _ in cols] + ["DAV2 E2 error"]):
    ax[0, j].set_title(name)
for a in ax.flat:
    a.set_xticks([]); a.set_yticks([]); a.grid(False)
plt.tight_layout(); plt.show()
""")

md(r"""
The pattern to look for: the models find the buildings in every city, but in tall cities the transferred models **compress heights**, so tall towers come out much too low (blue in the error map). In New York the UNET, BINS and DA3 columns are nearly flat at 0 m.

**BINS: is the bin range the limit?** A bin head cannot predict above its highest bin centre. The share of target test pixels whose true height lies above the tile's top centre:
""")

code(r"""
oor = {}
for setting, pat in (("E1", "bins_e1_{c}_s*"), ("E2", "bins_e2_source_s*")):
    for c in TARGETS:
        test = set(read_split(S / f"{c}_test.txt"))
        tot = n = 0
        for d in (ROOT / "results/e1e2").glob(pat.format(c=c)):
            t = pd.read_csv(d / "tiles.csv"); t = t[t.tile.isin(test)]
            n += t["px|oor"].sum(); tot += t["px|all|n"].sum()
        oor[(c, setting)] = 100 * n / tot
display(pd.Series(oor).unstack().style.format("{:.3f}%").set_caption("pixels above the top bin centre"))
""")

md(r"""
At most a few hundredths of a percent, so the range is not what stops BINS. The underestimate comes from how probability is spread over the bins: the head averages toward common, low heights.
""")

md(r"""
## 6. E3 results: how much do a few local tiles recover?

The E2 model (seed 0) fine-tuned on 10 or 25 labelled tiles of the target's train half, 3 random draws each, then frozen and tested on the same test half as E1 and E2. This is adaptation **with target labels**, so it is reported apart from direct transfer. UNET, DAV2 and DA3. Plotted: test RMSE against the number of target tiles used. 0 tiles = E2, the dashed line = E1 (the full train half, 36 to 42 tiles, from scratch). Bars on E3 points show the range over the 3 draws.
""")

code(r"""
e3 = pd.read_csv(ROOT / "results/e3/cities.csv")
e3 = e3[(e3.subset == "px") & (e3.band == "all")]
E3C = ["NewYork", "Barcelona", "SanDiego"]
seed0 = e12[(e12.subset == "px") & (e12.band == "all") & (e12.setting == "E2") & (e12.seed.astype(str) == "0")]
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
rho_rows = []
for k, c in enumerate(E3C):
    for m in E3M:
        e2v = seed0[(seed0.city == c) & (seed0.model == m)].rmse.item()
        e1v = rm.loc[c, (m, "E1")]
        g = e3[(e3.city == c) & (e3.model == m)].groupby("tiles").rmse
        mean, lo, hi = g.mean(), g.min(), g.max()
        xs = [0, 10, 25]; ys = [e2v, mean[10], mean[25]]
        ax[k].plot(xs, ys, "-o", color=COL[m], lw=2, ms=6, label=m)
        ax[k].vlines([10, 25], [lo[10], lo[25]], [hi[10], hi[25]], color=COL[m], lw=3, alpha=0.5)
        ax[k].axhline(e1v, color=COL[m], ls="--", lw=1.2, label=f"{m} E1 (full train half)")
        for n in (10, 25):
            r = (e2v - g.get_group(n)) / (e2v - e1v)
            rho_rows.append({"city": c, "model": m, "tiles": n, "E1": e1v, "E2": e2v, "E3 mean": mean[n],
                             "rho mean": r.mean(), "rho min": r.min(), "rho max": r.max()})
    ax[k].set(title=c, xlabel="target tiles used (0 = E2)", xticks=[0, 10, 25])
ax[0].set_ylabel("pixel RMSE (m)"); ax[0].legend(frameon=False, fontsize=7.5)
plt.tight_layout(); plt.show()
rho = pd.DataFrame(rho_rows).set_index(["city", "model", "tiles"])
display(rho.style.format("{:.2f}").set_caption("rho = (E2 - E3) / (E2 - E1); min-max over 3 draws"))
""")

md(r"""
**Reading it**

- **10 tiles close most of the gap**: rho about 0.8 to 1.0 in most settings. UNET in Barcelona is the exception (0.42 with 10 tiles, 0.61 with 25).
- **DAV2 recovers faster and with less spread** between draws than UNET.
- **10 tiles undo the New York UNET collapse** (22.99 m to about 15.6 m). The source model's features still carried height; what failed was the mapping for that imagery.
- **rho above 1** (DAV2 with 25 tiles) means source training plus a few local tiles beats local training alone. But 25 tiles is most of a train half, so this is not much less target data than E1.
- **San Diego's gap is tiny** (0.16 m for DAV2), so its rho swings between 0.9 and 1.25 by chance. Do not read it as a method difference.
- **DA3's rho looks the best but is not.** Barcelona rho 2.5 (10 tiles) and 2.9 (25 tiles) means E3 beats DA3's own E1 by far, because that E1 is weak and the gap is only 0.65 m. In absolute terms DA3 E3 stays worse than DAV2 E3 in every city and size (Barcelona 7.33 against 6.63 m with 25 tiles). In San Diego one DA3 draw with 10 tiles ended worse than E2 (2.98 against 2.26 m), so its mean rho is negative: 1000 untuned steps are not always stable.

The New York UNET case, as a picture: E2 predicts almost nothing, E3 with 10 tiles finds the heights again.
""")

code(r"""
t = EX["NewYork"]; h = load_ndsm(t); vmax = np.percentile(h, 99.5)
panels = [("truth", h), ("UNET E2", pred("e2_source_s0", t)), ("UNET E3, 10 tiles", pred("e3_NewYork_n10_d0", t)),
          ("UNET E3, 25 tiles", pred("e3_NewYork_n25_d0", t)), ("UNET E1", pred("e1_NewYork_s0", t))]
fig, ax = plt.subplots(1, 5, figsize=(15, 3.4))
for a, (name, im) in zip(ax, panels):
    a.imshow(im, cmap="viridis", vmin=0, vmax=vmax); a.set_title(name)
    a.set_xticks([]); a.set_yticks([]); a.grid(False)
    if name != "truth": a.set_xlabel(f"RMSE {np.sqrt(((im - h) ** 2).mean()):.1f} m")
plt.tight_layout(); plt.show()
""")

md(r"""
## 7. E4: errors by true building height

The survey's gap G3: errors by height band on unseen cities are almost never reported. Here every pixel is grouped by its **true** height (0-3, 3-10, 10-30, above 30 m) and the **signed bias** (mean of prediction minus truth) is shown per band, building pixels only. Negative = too low. Light bars E1, solid bars E2, for the two cities with many tall buildings.
""")

code(r"""
BANDS = ["0-3", "3-10", "10-30", ">30"]
bias = e12[e12.subset == "bldg"].groupby(["city", "model", "setting", "band"]).bias.mean()
share = e12[(e12.subset == "bldg") & (e12.model == "RS3DAda")].groupby(["city", "band"]).n.mean()
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
for k, c in enumerate(["NewYork", "Barcelona"]):
    x = np.arange(len(BANDS))
    w = 0.095
    for i, m in enumerate(MODELS):
        ax[k].bar(x + (2 * i - 4) * w, [bias[(c, m, "E1", b)] for b in BANDS], w * 0.92, color=COL[m], alpha=0.45, label=f"{m} E1")
        ax[k].bar(x + (2 * i - 3) * w, [bias[(c, m, "E2", b)] for b in BANDS], w * 0.92, color=COL[m], label=f"{m} E2")
    ax[k].bar(x + 4 * w, [bias[(c, "RS3DAda", "E2", b)] for b in BANDS], w * 0.92, color=COL["RS3DAda"], label="RS3DAda")
    ax[k].axhline(0, color="#555", lw=1)
    lab = [f"{b} m\n({100 * share[(c, b)] / share[(c, 'all')]:.0f}% of bldg px)" for b in BANDS]
    ax[k].set_xticks(x, lab); ax[k].set_title(c)
ax[0].set_ylabel("signed bias, building pixels (m)")
ax[1].legend(ncol=3, fontsize=7, frameon=False)
plt.tight_layout(); plt.show()
tb = bias.unstack("band")[BANDS].loc[["NewYork", "Barcelona"]]
display(tb.style.format("{:+.1f}").set_caption("signed bias (m), building pixels"))
""")

md(r"""
And for E3: does fine-tuning fix tall buildings? Bias above 30 m, building pixels, New York and Barcelona:
""")

code(r"""
e3b = pd.read_csv(ROOT / "results/e3/cities.csv")
e3b = e3b[(e3b.subset == "bldg") & (e3b.band == ">30")].groupby(["city", "model", "tiles"]).bias.mean()
rows = []
for c in ["NewYork", "Barcelona"]:
    for m in E3M:
        e2b = e12[(e12.subset == "bldg") & (e12.band == ">30") & (e12.city == c) & (e12.model == m)
                  & (e12.setting == "E2") & (e12.seed.astype(str) == "0")].bias.item()
        rows.append({"city": c, "model": m, "E1": bias[(c, m, "E1", ">30")], "E2 (seed 0)": e2b,
                     "E3 10 tiles": e3b[(c, m, 10)], "E3 25 tiles": e3b[(c, m, 25)]})
display(pd.DataFrame(rows).set_index(["city", "model"]).style.format("{:+.1f}").set_caption("bias above 30 m (m)"))
""")

md(r"""
**Reading it**

- Low pixels (0-3 m) are slightly overestimated and tall ones underestimated: the classic **regression to the mean**, the model hedges toward common heights.
- **Above 30 m, every model underestimates even when trained locally** (about -20 m in New York for E1). Transfer roughly doubles that (UNET and BINS about -48 m, DA3 -46 m, DAV2 -36 m in New York).
- **Few-shot brings tall-building bias back to the in-domain level, not to zero.** Part of the problem is the city change; part is there even with local labels. That second part is what a long-tail method (M2) would have to fix, and the BINS head did not.

""")

md(r"""
## 8. Stretch: an LLM edits the last layer (weight-space editing)

Inspired by the "weight-space programming" blog (an LLM reads a failing network's weights and rewrites them, no gradients). Here the network is the **DAV2 E2 model** (seed 0, trained on source cities only), and only its **last layer** may change: 32 weights and a bias that combine 32 internal signals into a height. Everything else is frozen.

- **Information:** the same 10 labelled tiles as E3 (draws 0 to 2), so this counts as adaptation **with target labels**, like E3.
- **How one run works:** the LLM gets the 33 numbers, the mean of each signal per true-height band on the 10 tiles, and the current error. It replies with 33 new numbers. We score them on the 10 tiles and send the new error back; it revises; 3 edits in one chat. **The 3rd edit is the result**, scored once on the test half. Edit 1 is the "one-shot" result.
- **Two conditions:** **A** shows the error per height band, **B** only the overall error.
- **Repeats:** 2 cities x 3 draws x 2 conditions x 3 tries (fresh chats with the same prompt) = **36 GLM runs** (z.ai `glm-5.3`, API, low reasoning effort; higher effort never answered). Claude Opus 5.5 was run by hand in claude.ai for 2 of these cells, as a side check.
- **Comparisons**, all from the same E2 model and the same 10 tiles: a 2-number output fix (scale and offset), a **gradient fit of the same 33 weights**, and E3 (whole network). The **ceiling** fits the 33 weights on the test half itself: a cheat, shown only as the best any such edit could do.
""")

code(r"""
LE = ROOT / "results/llm_edit"
ceil = json.loads((LE / "ceiling.json").read_text())
basel = json.loads((LE / "baselines.json").read_text())
glm = json.loads((LE / "glm-5.3/test_scores.json").read_text())
cla = json.loads((LE / "claude-opus-5.5-chat/test_scores.json").read_text())
e3all = pd.read_csv(ROOT / "results/e3/cities.csv")
LC = ["NewYork", "Barcelona"]
GCOL = {"A": "#7b3fbf", "B": "#c99ae0"}; CCOL = "#d1662b"

def ref_rows(c):
    e3v = e3all[(e3all.city == c) & (e3all.model == "DAV2") & (e3all.tiles == 10) & (e3all.subset == "px") & (e3all.band == "all")].rmse
    return {"E2 (no edit)": ceil[c]["E2"]["px|all"]["rmse"],
            "scale+offset": np.mean([basel[c][d]["affine"]["px|all"]["rmse"] for d in ("d0", "d1", "d2")]),
            "gradient fit": np.mean([basel[c][d]["head_fit"]["px|all"]["rmse"] for d in ("d0", "d1", "d2")]),
            "ceiling (cheat)": ceil[c]["ceiling_head"]["px|all"]["rmse"],
            "E3 (whole net)": e3v.mean(), "E1 (local)": rm.loc[c, ("DAV2", "E1")]}

fig, ax = plt.subplots(1, 2, figsize=(14, 4.8))
rng = np.random.default_rng(0)
for k, c in enumerate(LC):
    refs = ref_rows(c)
    for i, cond in enumerate(("A", "B")):
        v = [r["edits"][-1]["px|all"]["rmse"] for r in glm.values() if r["city"] == c and r["condition"] == cond]
        x = i + rng.uniform(-0.12, 0.12, len(v))
        ax[k].scatter(x, np.clip(v, None, refs["E2 (no edit)"] * 1.6), s=36, color=GCOL[cond], edgecolor="white", zorder=3,
                      label=f"GLM cond {cond} (final edit, one dot per chat)")
        ax[k].hlines(np.median(v), i - 0.25, i + 0.25, color=GCOL[cond], lw=3, zorder=4)
    cv = [r["edits"][-1]["px|all"]["rmse"] for r in cla.values() if r["city"] == c]
    ax[k].scatter([0.35] * len(cv), cv, marker="*", s=180, color=CCOL, zorder=5, label="Claude Opus 5.5 (1 chat)")
    styles = {"E2 (no edit)": ("#555", "-"), "scale+offset": ("#999", ":"), "gradient fit": ("#2a78d6", "--"),
              "ceiling (cheat)": ("#999", "-."), "E3 (whole net)": ("#1baf7a", "--"), "E1 (local)": ("#1baf7a", ":")}
    for name, val in refs.items():
        col, ls = styles[name]
        ax[k].axhline(val, color=col, ls=ls, lw=1.3, label=f"{name}: {val:.2f}")
    ax[k].set_xlim(-0.5, 1.5); ax[k].set_xticks([0, 1], ["A: band errors", "B: overall only"])
    ax[k].set_title(f"{c}: final LLM edits vs the other fixes (thick bar = median)")
    ax[k].set_ylabel("test pixel RMSE (m)")
    h, l = ax[k].get_legend_handles_labels()
    keep = [i for i, t in enumerate(l) if not t.startswith(("GLM", "Claude"))]
    ax[k].legend([h[i] for i in keep], [l[i] for i in keep], fontsize=7.5, frameon=False,
                 loc="upper left", bbox_to_anchor=(1.0, 1.0))
h, l = ax[0].get_legend_handles_labels()
pts = [i for i, t in enumerate(l) if t.startswith(("GLM", "Claude"))]
fig.legend([h[i] for i in pts], [l[i] for i in pts], ncol=3, fontsize=8, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.02))
plt.tight_layout(rect=(0, 0.06, 1, 1)); plt.show()
print("Points above 1.6 x E2 are drawn at that line (New York has one GLM edit at 149 m).")
""")

code(r"""
rows = []
for c in LC:
    refs = ref_rows(c); E2v, E1v = refs["E2 (no edit)"], refs["E1 (local)"]
    for cond in ("A", "B"):
        rs = [r for r in glm.values() if r["city"] == c and r["condition"] == cond]
        fin = [r["edits"][-1]["px|all"]["rmse"] for r in rs]
        one = [r["edits"][0]["px|all"]["rmse"] for r in rs]
        fit = [basel[c][f"d{r['draw']}"]["head_fit"]["px|all"]["rmse"] for r in rs]
        rows.append({"city": c, "row": f"GLM cond {cond}", "median final": np.median(fin), "rho (median)": (E2v - np.median(fin)) / (E2v - E1v),
                     "median one-shot": np.median(one), "beat E2": f"{sum(f < E2v for f in fin)}/{len(fin)}",
                     "beat gradient fit (same draw)": f"{sum(f < g for f, g in zip(fin, fit))}/{len(fin)}"})
    rows.append({"city": c, "row": "gradient fit", "median final": refs["gradient fit"], "rho (median)": (E2v - refs["gradient fit"]) / (E2v - E1v)})
display(pd.DataFrame(rows).set_index(["city", "row"]).style.format(precision=2, na_rep=""))
""")

md(r"""
Does feedback help? Median test RMSE after each of the 3 edits in a chat (all GLM chats), and what the final edits do per height band.
""")

code(r"""
fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
for k, c in enumerate(LC):
    for cond in ("A", "B"):
        rs = [r for r in glm.values() if r["city"] == c and r["condition"] == cond]
        med = [np.median([r["edits"][i]["px|all"]["rmse"] for r in rs]) for i in range(3)]
        ax[k].plot([1, 2, 3], med, "-o", color=GCOL[cond], lw=2, label=f"GLM cond {cond}")
    for r in cla.values():
        if r["city"] == c:
            ax[k].plot([1, 2, 3], [e["px|all"]["rmse"] for e in r["edits"]], "-*", color=CCOL, ms=10, lw=1.5, label="Claude (1 chat)")
    refs = ref_rows(c)
    ax[k].axhline(refs["E2 (no edit)"], color="#555", lw=1.2, label="E2 (no edit)")
    ax[k].axhline(refs["gradient fit"], color="#2a78d6", ls="--", lw=1.2, label="gradient fit")
    ax[k].set(title=c, xticks=[1, 2, 3], xlabel="edit number within the chat", ylabel="test pixel RMSE (m)")
ax[0].legend(frameon=False, fontsize=7.5)
plt.tight_layout(); plt.show()

bb = []
for c in LC:
    E2s = ceil[c]["E2"]
    fit = basel[c]["d0"]["head_fit"]
    fa = [r["edits"][-1] for r in glm.values() if r["city"] == c and r["condition"] == "A"]
    for name, src in (("E2 (no edit)", [E2s]), ("gradient fit, draw 0", [fit]), ("GLM cond A, median of 9", fa)):
        bb.append({"city": c, "row": name, **{f"bias {b} m": np.median([s[f"px|{b}"]["bias"] for s in src]) for b in ("0-3", "10-30", ">30")}})
display(pd.DataFrame(bb).set_index(["city", "row"]).style.format("{:+.1f}").set_caption("signed bias on the test half (m)"))
""")

md(r"""
**Reading it**

- **GLM can find useful edits, but it is unreliable.** The same prompt gives a good edit in one chat and a failure in another: New York final edits range from 14.5 m to 149 m.
- **New York:** the median GLM edit (14.75 m, rho 0.68) beats the gradient fit (15.45 m, rho 0.53). Caution: the 10 tiles hold fewer tall buildings than the test half (7.7% vs 17.7% of pixels), so edits that lift heights *more* than those tiles justify happen to suit the rest of the city. The gradient fit matches the 10 tiles best and transfers worst.
- **Barcelona**, where the 10 tiles are representative, is the fairer test: the median GLM edit barely helps (rho 0.09) and **no GLM chat beats the gradient fit** (0 of 18).
- **Feedback matters:** one-shot edits are mostly worse than no edit; the 2nd and 3rd edits recover. Seeing the band errors (A) helps a little over B.
- **Claude** (2 hand-run chats) was steadier and its predictions of its own errors were closer: best of all LLM chats in Barcelona (7.92 m), between GLM's good tries in New York (14.98 m). Two chats are not enough to rank the models.
- **No 33-weight edit gets close to E3**: the ceiling is rho about 0.8, and the 32 signals barely separate tall from mid-rise buildings, so tall buildings stay underestimated after every edit. Editing can re-weight what the network already computes, not add what it lacks.

## 9. Summary

| Finding | Evidence |
|---|---|
| Transfer to a new city costs accuracy | gamma 1.1 to 3.4 in 4 of 5 cities |
| The target city matters more than the model | 2 m (San Diego) to 23 m (New York) vs at most a few metres between models |
| A pretrained depth model transfers best | DAV2 best everywhere in E1, E2 and E3, no New York collapse |
| A newer depth model is not automatically better | DA3 (same size as DAV2) worse than DAV2 in all 10 E1/E2 cells, about UNET level, and nearly collapses on New York, under the same recipe |
| A bin head alone does not fix the long tail | BINS matches UNET, same tall-building bias, bin range not the limit |
| A few local labels recover most of the gap | rho about 0.8 to 1.0 with 10 tiles (UNET Barcelona 0.42) |
| Tall buildings stay underestimated | about -20 m above 30 m even in-domain, about double under transfer |
| An LLM can edit the last layer, but not reliably | GLM 5.3: median rho 0.68 in New York (beats the 33-weight gradient fit), 0.09 in Barcelona (never beats it); same prompt can fail badly; feedback rounds needed; ceiling for any last-layer edit rho about 0.8, E3 0.9 to 1 |

**Caveats**

- 2 seeds for E1/E2 and 3 draws for E3: spreads are rough.
- DAV2 differs from UNET in size (4x) and pretraining at once.
- DA3 needed a different output layer (linear x 10 m) and runs its multi-view Base checkpoint with DAV2's untuned learning rate; its result is about DA3 under this recipe, not DA3 in general.
- The fixed recipes (5000 steps; E3 1000 steps at one third of the learning rate) were set in advance and not tuned.
- Rio and San Diego gammas and rhos rest on small or uneven halves and small gaps.
- Tiles overlap about 2x, so tile counts overstate the ground covered.
- LLM edits: GLM 5.3 at its lowest reasoning effort (higher effort never answered); Claude only 2 hand-run chats in claude.ai; New York's LLM gain is partly because its 10 tiles under-represent tall buildings; only DAV2's last layer and 2 cities.
""")

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "cross-city-height", "display_name": "Python (cross-city-height)", "language": "python"}
nbf.write(nb, "/Users/ammar/Projects/cross-city-height-estimation/notebooks/03_experiments_overview.ipynb")
print("written", len(cells), "cells")
