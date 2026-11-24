"""DFC2023 Track 2 access: tile listing by city, loading, building masks."""

from __future__ import annotations

import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import rasterio
from rasterio.features import rasterize

T2_DEFAULT = Path("data/raw/dfc2023/track2")


def city_of(name: str) -> str:
    """'SV_NewYork_40.7332_-73.9784.tif' -> 'NewYork'."""
    return name.split("_")[1]


def list_tiles(root: Path = T2_DEFAULT) -> dict[str, list[str]]:
    """Labelled training tiles grouped by city, names sorted."""
    by_city: dict[str, list[str]] = defaultdict(list)
    for p in sorted((root / "rgb").glob("*.tif")):
        by_city[city_of(p.name)].append(p.name)
    return dict(by_city)


def load_rgb(name: str, root: Path = T2_DEFAULT) -> np.ndarray:
    with rasterio.open(root / "rgb" / name) as ds:
        return ds.read().transpose(1, 2, 0)  # (H, W, 3) uint8


def load_ndsm(name: str, root: Path = T2_DEFAULT) -> np.ndarray:
    with rasterio.open(root / "dsm" / name) as ds:
        return ds.read(1).astype(np.float32)  # (H, W) metres


@lru_cache(maxsize=1)
def _polygons(root: Path) -> dict[str, list[np.ndarray]]:
    coco = json.loads((root / "buildings_only_train.json").read_text())
    names = {im["id"]: im["file_name"] for im in coco["images"]}
    polys: dict[str, list[np.ndarray]] = defaultdict(list)
    for a in coco["annotations"]:
        seg = a["segmentation"]
        if isinstance(seg, list):  # skip the ~0.4% stored as RLE
            polys[names[a["image_id"]]] += [np.array(s).reshape(-1, 2) for s in seg if len(s) >= 6]
    return dict(polys)


def building_mask(name: str, shape=(512, 512), root: Path = T2_DEFAULT) -> np.ndarray:
    """Boolean mask of pixels inside the COCO building outlines of a tile."""
    shapes = [({"type": "Polygon", "coordinates": [p.tolist()]}, 1)
              for p in _polygons(root).get(name, [])]
    if not shapes:
        return np.zeros(shape, bool)
    return rasterize(shapes, out_shape=shape, fill=0).astype(bool)
