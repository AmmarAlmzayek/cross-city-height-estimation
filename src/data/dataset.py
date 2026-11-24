"""PyTorch dataset over DFC2023 Track 2 tiles listed in split files."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.dfc2023 import T2_DEFAULT, load_ndsm, load_rgb

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


def read_split(*paths: str | Path) -> list[str]:
    names: list[str] = []
    for p in paths:
        names += [l.strip() for l in Path(p).read_text().splitlines() if l.strip()]
    return names


def to_input(rgb: np.ndarray) -> torch.Tensor:
    """(H, W, 3) uint8 -> (3, H, W) float32, ImageNet-normalised."""
    x = (rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))


class TileDataset(Dataset):
    """RGB in, nDSM (metres) out. `augment` applies a random dihedral
    transform (flips and 90 degree rotations), which keeps nadir geometry."""

    def __init__(self, names: list[str], augment: bool = False, root: Path = T2_DEFAULT):
        self.names, self.augment, self.root = names, augment, root

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, i: int):
        n = self.names[i]
        rgb, h = load_rgb(n, self.root), load_ndsm(n, self.root)
        if self.augment:
            k = np.random.randint(4)
            rgb, h = np.rot90(rgb, k), np.rot90(h, k)
            if np.random.rand() < 0.5:
                rgb, h = rgb[:, ::-1], h[:, ::-1]
        return to_input(rgb), torch.from_numpy(np.ascontiguousarray(h))[None]
