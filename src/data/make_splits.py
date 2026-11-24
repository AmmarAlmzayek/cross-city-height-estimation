"""Write the fixed DFC2023 leave-city-out split files to configs/splits/.

Target cities are cut by area into a local-train part and a test part along
their longer axis (UTM metres from each tile's georeference). Tiles whose
footprint comes within BUFFER metres of the cut line on the other side are
dropped, so the gap between any train footprint and any test footprint is at
least BUFFER (one tile, 256 m). Tiles overlap heavily in DFC2023 (about 2x),
so footprints, not centres, decide which tiles are dropped.

Source cities go to source training except a small spatial block in each
of the three largest source cities (about VAL_FRAC of its tiles, at one end
of its longer axis, same buffer) kept as a source validation set for
monitoring. NewDelhi, Sydney and SaoLuis go to training whole. No target tile is used for
model selection.

Usage: .venv/bin/python -m src.data.make_splits
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio

from src.data.dfc2023 import T2_DEFAULT, list_tiles

TARGETS = ["NewYork", "Barcelona", "Rio", "SanDiego", "Brasilia"]
SOURCES = ["Berlin", "Copenhagen", "Portsmouth", "NewDelhi", "Sydney", "SaoLuis"]
VAL_CITIES = ["Berlin", "Copenhagen", "Portsmouth"]  # small or sparse cities stay whole
BUFFER = 256.0  # metres, one 512 px tile at 0.5 m
VAL_FRAC = 0.1
OUT = Path("configs/splits")


def footprints(names: list[str], root: Path = T2_DEFAULT) -> np.ndarray:
    """(N, 4) array of left, bottom, right, top in the tile's UTM CRS."""
    out = []
    for n in names:
        with rasterio.open(root / "rgb" / n) as ds:
            b = ds.bounds
            out.append((b.left, b.bottom, b.right, b.top))
    return np.array(out)


def cut(fp: np.ndarray, frac: float) -> tuple[np.ndarray, np.ndarray, int, float]:
    """Split along the longer axis so that the 'low' side holds about `frac`
    of the kept tiles. Returns (low mask, high mask, axis, cut coordinate)."""
    ext = fp[:, 2:] .max(0) - fp[:, :2].min(0)
    ax = int(np.argmax(ext))  # 0 = x (east), 1 = y (north)
    lo, hi = fp[:, ax], fp[:, ax + 2]
    best = None
    for c in np.linspace(lo.min(), hi.max(), 2000):
        low = hi <= c - BUFFER / 2
        high = lo >= c + BUFFER / 2
        nl, nh = low.sum(), high.sum()
        if nl == 0 or nh == 0:
            continue
        score = abs(nl / (nl + nh) - frac) - 1e-4 * (nl + nh)  # balance, then keep more tiles
        if best is None or score < best[0]:
            best = (score, low, high, c)
    _, low, high, c = best
    return low, high, ax, float(c)


def write(name: str, tiles: list[str]) -> None:
    (OUT / f"{name}.txt").write_text("".join(t + "\n" for t in sorted(tiles)))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    by_city = list_tiles()
    lines = [f"{'city':<12}{'role':<8}{'tiles':>6}{'train':>7}{'test/val':>9}{'dropped':>8}  cut"]

    for city in TARGETS:
        names = by_city[city]
        fp = footprints(names)
        low, high, ax, c = cut(fp, 0.5)
        train = [n for n, m in zip(names, low) if m]
        test = [n for n, m in zip(names, high) if m]
        write(f"{city}_train", train)
        write(f"{city}_test", test)
        drop = len(names) - len(train) - len(test)
        lines.append(f"{city:<12}{'target':<8}{len(names):>6}{len(train):>7}{len(test):>9}{drop:>8}"
                     f"  {'xy'[ax]} = {c:.0f} m")

    src_train, src_val = [], []
    for city in SOURCES:
        names = by_city[city]
        if city not in VAL_CITIES:
            src_train += names
            lines.append(f"{city:<12}{'source':<8}{len(names):>6}{len(names):>7}{0:>9}{0:>8}  whole")
            continue
        fp = footprints(names)
        low, high, ax, c = cut(fp, VAL_FRAC)
        val = [n for n, m in zip(names, low) if m]
        train = [n for n, m in zip(names, high) if m]
        src_train += train
        src_val += val
        drop = len(names) - len(train) - len(val)
        lines.append(f"{city:<12}{'source':<8}{len(names):>6}{len(train):>7}{len(val):>9}{drop:>8}"
                     f"  {'xy'[ax]} = {c:.0f} m")
    write("source_train", src_train)
    write("source_val", src_val)
    lines.append(f"{'SOURCE':<12}{'all':<8}{'':>6}{len(src_train):>7}{len(src_val):>9}")

    summary = "\n".join(lines)
    (OUT / "README.txt").write_text(
        "DFC2023 Track 2 leave-city-out split, written by src/data/make_splits.py.\n"
        f"Buffer between parts: footprints at least {BUFFER:.0f} m apart (one tile).\n"
        "Cut along each city's longer UTM axis; 'train' is the low side (west or south).\n"
        "Targets: <City>_train.txt (local-train half, E1) and <City>_test.txt (all scoring).\n"
        "Sources: source_train.txt (E2 training), source_val.txt (monitoring only).\n\n"
        + summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()
