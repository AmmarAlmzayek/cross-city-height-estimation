"""Inspect an extracted DFC2023 Track 2 release for per-city information.

Answers three questions (see docs/dfc2023_metadata_check.md):
  1. Do the GeoTIFFs keep a CRS / geotransform? If yes, tiles are clustered
     by location, which gives the city directly.
  2. Do the COCO JSON image entries carry fields beyond the standard ones?
  3. What does the height distribution look like per tile (and per cluster)?

Usage:
  .venv/bin/python src/data/inspect_dfc2023.py data/raw/dfc2023 \
      --out results/dfc2023_inspect

Read-only: it never modifies the data folder.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import rasterio
from rasterio.errors import NotGeoreferencedWarning
from rasterio.warp import transform as warp_transform
import warnings

warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)

# Height bands from CLAUDE.md / survey Section X-B (gap G3), in metres.
BANDS = [(0, 3), (3, 10), (10, 30), (30, math.inf)]
BAND_NAMES = ["0-3", "3-10", "10-30", ">30"]
COCO_IMAGE_KEYS = {"id", "file_name", "width", "height", "license",
                   "flickr_url", "coco_url", "date_captured"}
CLUSTER_RADIUS_KM = 50.0


def find_role(path: Path) -> str:
    """Guess what a tif is from its parent folder names."""
    parts = [p.lower() for p in path.parts]
    for role in ("height", "dsm", "rgb", "sar", "merge"):
        if role in parts:
            return "height" if role == "dsm" else role
    return "other"


# Released training tiles are named SENSOR_City_lat_lon.tif,
# e.g. GF2_Brasilia_-15.8652_-47.9337.tif. Validation tiles are P_0000.tif.
NAME_RE = re.compile(r"^(?P<sensor>[A-Za-z0-9]+)_(?P<city>.+)_(?P<lat>-?\d+\.\d+)_(?P<lon>-?\d+\.\d+)$")


def parse_name(path: Path) -> dict:
    m = NAME_RE.match(path.stem)
    if not m:
        return {"sensor": "", "city": "", "name_lat": "", "name_lon": ""}
    return {"sensor": m["sensor"], "city": m["city"],
            "name_lat": float(m["lat"]), "name_lon": float(m["lon"])}


def find_split(path: Path) -> str:
    parts = [p.lower() for p in path.parts]
    for split in ("train", "val", "test"):
        if split in parts:
            return split
    return "?"


def tile_id(path: Path) -> int | None:
    m = re.fullmatch(r"P_?(\d+)", path.stem)
    return int(m.group(1)) if m else None


def haversine_km(a, b) -> float:
    lat1, lon1, lat2, lon2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = (math.sin((lat2 - lat1) / 2) ** 2
         + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2)
    return 2 * 6371.0 * math.asin(math.sqrt(h))


def read_tif(path: Path, with_heights: bool) -> dict:
    row = {"path": str(path), "role": find_role(path), "split": find_split(path),
           "tile_id": tile_id(path), **parse_name(path)}
    with rasterio.open(path) as ds:
        tags = {k: v for k, v in ds.tags().items() if k != "AREA_OR_POINT"}
        row.update(width=ds.width, height=ds.height, count=ds.count,
                   dtype=ds.dtypes[0], crs=str(ds.crs) if ds.crs else "",
                   transform=" ".join(f"{v:.6g}" for v in tuple(ds.transform)[:6]),
                   tags=json.dumps(tags) if tags else "")
        row["lat"] = row["lon"] = ""
        if ds.crs:
            cx, cy = ds.xy(ds.height // 2, ds.width // 2)
            lon, lat = warp_transform(ds.crs, "EPSG:4326", [cx], [cy])
            row["lat"], row["lon"] = round(lat[0], 5), round(lon[0], 5)
        if with_heights:
            h = ds.read(1).astype(np.float64)
            if ds.nodata is not None:
                h = h[h != ds.nodata]
            h = h[np.isfinite(h)]
            row.update(h_min=float(h.min()), h_max=float(h.max()),
                       h_mean=float(h.mean()), n_px=int(h.size))
            for name, (lo, hi) in zip(BAND_NAMES, BANDS):
                row[f"px_{name}"] = int(((h >= lo) & (h < hi)).sum())
    return row


def cluster(rows: list[dict]) -> dict[int, int]:
    """Greedy single-link clustering of georeferenced tiles by distance."""
    centres: list[tuple[float, float]] = []
    members: dict[int, int] = {}
    for i, r in enumerate(rows):
        if r["lat"] == "":
            continue
        p = (r["lat"], r["lon"])
        for c, centre in enumerate(centres):
            if haversine_km(p, centre) < CLUSTER_RADIUS_KM:
                members[i] = c
                break
        else:
            centres.append(p)
            members[i] = len(centres) - 1
    return members


def inspect_json(paths: list[Path]) -> None:
    print("\n== COCO JSON files ==")
    for p in paths:
        try:
            data = json.loads(p.read_text())
        except Exception as e:  # noqa: BLE001
            print(f"{p}: could not parse ({e})")
            continue
        if not isinstance(data, dict):
            print(f"{p}: top level is {type(data).__name__}, not a COCO dict")
            continue
        print(f"{p}: top-level keys {sorted(data)}")
        images = data.get("images", [])
        keys = Counter(k for im in images for k in im)
        extra = sorted(set(keys) - COCO_IMAGE_KEYS)
        print(f"  {len(images)} images; image keys {dict(keys)}")
        print(f"  NON-STANDARD image keys: {extra or 'none'}")
        if images:
            print(f"  first image entry: {images[0]}")
        for k in ("info", "licenses", "categories"):
            if k in data:
                print(f"  {k}: {json.dumps(data[k])[:300]}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path, help="extracted DFC2023 track 2 folder")
    ap.add_argument("--out", type=Path, default=Path("results/dfc2023_inspect"))
    args = ap.parse_args()

    tifs = sorted(args.root.rglob("*.tif")) + sorted(args.root.rglob("*.tiff"))
    jsons = sorted(args.root.rglob("*.json"))
    if not tifs:
        raise SystemExit(f"No .tif files under {args.root}")

    print("== Layout ==")
    by_folder = Counter(str(p.parent.relative_to(args.root)) for p in tifs)
    for folder, n in sorted(by_folder.items()):
        ids = [tile_id(p) for p in tifs if str(p.parent.relative_to(args.root)) == folder]
        ids = [i for i in ids if i is not None]
        rng = f"ids {min(ids)}..{max(ids)}" if ids else ""
        print(f"  {folder}: {n} tifs {rng}  e.g. {next(p.name for p in tifs if str(p.parent.relative_to(args.root)) == folder)}")

    rows = [read_tif(p, with_heights=find_role(p) == "height") for p in tifs]

    print("\n== Georeferencing ==")
    for role in sorted({r["role"] for r in rows}):
        rr = [r for r in rows if r["role"] == role]
        n_crs = sum(1 for r in rr if r["crs"])
        crs_kinds = Counter(r["crs"] for r in rr if r["crs"])
        ident = sum(1 for r in rr if r["transform"].startswith("1 0 0 0 1 0"))
        tagged = sum(1 for r in rr if r["tags"])
        print(f"  {role}: {n_crs}/{len(rr)} with CRS {dict(crs_kinds.most_common(3))}; "
              f"{ident} identity transforms; {tagged} with GDAL tags")
    sample_tags = next((r["tags"] for r in rows if r["tags"]), "")
    if sample_tags:
        print(f"  example tags: {sample_tags[:300]}")

    members = cluster(rows)
    for i, c in members.items():
        rows[i]["cluster"] = c
    if members:
        print(f"\n== Location clusters (radius {CLUSTER_RADIUS_KM:.0f} km) ==")
        groups = defaultdict(list)
        for i, c in members.items():
            groups[c].append(rows[i])
        for c, rr in sorted(groups.items()):
            lat = np.mean([r["lat"] for r in rr]); lon = np.mean([r["lon"] for r in rr])
            ids = sorted({r["tile_id"] for r in rr if r["tile_id"] is not None})
            splits = Counter(r["split"] for r in rr)
            print(f"  cluster {c}: {len(rr)} tifs at ({lat:.3f}, {lon:.3f}) "
                  f"splits {dict(splits)} ids {ids[:3]}..{ids[-3:]}")
    else:
        print("\nNo georeferenced tiles: city must come from another source.")

    hrows = [r for r in rows if r["role"] == "height"]
    if hrows:
        print("\n== Height distribution (all height tiles, pixels) ==")
        tot = sum(r["n_px"] for r in hrows)
        for name in BAND_NAMES:
            n = sum(r[f"px_{name}"] for r in hrows)
            print(f"  {name:>6} m: {n / tot:7.3%}")
        print(f"  max height over all tiles: {max(r['h_max'] for r in hrows):.1f} m; "
              f"min {min(r['h_min'] for r in hrows):.1f} m")

    named = [r for r in hrows if r["city"]]
    if named:
        print("\n== Per city, from filenames (height tiles; band shares are of pixels >= 3 m) ==")
        print(f"  {'city':<16}{'sensor':<10}{'tiles':>6}{'>=3m px':>9}"
              + "".join(f"{b:>9}" for b in BAND_NAMES[1:]) + f"{'max m':>8}")
        by_city = defaultdict(list)
        for r in named:
            by_city[r["city"]].append(r)
        for city, rr in sorted(by_city.items(), key=lambda kv: -len(kv[1])):
            sensors = "/".join(sorted({r["sensor"] for r in rr}))
            tot = sum(r["n_px"] for r in rr)
            above = sum(r["n_px"] - r["px_0-3"] for r in rr)
            # share of non-ground pixels (>= 3 m) in each upper band
            pos = sum(r["px_3-10"] + r["px_10-30"] + r["px_>30"] for r in rr) or 1
            shares = "".join(f"{sum(r[f'px_{b}'] for r in rr) / pos:>9.1%}" for b in BAND_NAMES[1:])
            print(f"  {city:<16}{sensors:<10}{len(rr):>6}{above / tot:>9.1%}{shares}"
                  f"{max(r['h_max'] for r in rr):>8.1f}")

    inspect_json(jsons)

    args.out.mkdir(parents=True, exist_ok=True)
    fields = sorted({k for r in rows for k in r}, key=lambda k: (k != "path", k))
    out_csv = args.out / "tiles.csv"
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"\nPer-tile table written to {out_csv}")


if __name__ == "__main__":
    main()
