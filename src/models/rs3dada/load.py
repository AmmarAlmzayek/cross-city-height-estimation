"""Build RS3DAda and run it on 512 x 512 DFC2023 tiles.

Preprocessing follows SynRS3D/infer_height.py (commit ab5a485):
raw 0-255 RGB, normalised with ImageNet mean/std on the 0-255 scale,
optional 4-way flip test-time augmentation (TTA). Input sides must be
multiples of 14 (ViT patch size), so 512 tiles are reflect-padded to 518
and the prediction is cropped back.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .dpt import DPT_DINOv2

MEAN = torch.tensor([123.675, 116.28, 103.53]).view(1, 3, 1, 1)
STD = torch.tensor([58.395, 57.12, 57.375]).view(1, 3, 1, 1)
PATCH = 14


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_model(weights: Path, device: torch.device) -> DPT_DINOv2:
    # Same heads as infer_height.py; the checkpoint holds both.
    head_configs = [{"name": "regression", "nclass": 1},
                    {"name": "segmentation", "nclass": 8}]
    # Downloads DINOv2 *code* (not weights) from facebookresearch/dinov2 via torch.hub.
    model = DPT_DINOv2(encoder="vitl", head_configs=head_configs, pretrained=False)
    state = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)  # raises on any name/shape mismatch
    del state
    # Height only: drop the segmentation head to save compute.
    del model.heads["segmentation"]
    return model.eval().to(device)


@torch.no_grad()
def predict(model: DPT_DINOv2, rgb: np.ndarray, device: torch.device, tta: bool = True) -> np.ndarray:
    """rgb: (H, W, 3) uint8. Returns (H, W) float32 height in metres."""
    h, w = rgb.shape[:2]
    x = torch.from_numpy(rgb.astype(np.float32)).permute(2, 0, 1).unsqueeze(0)
    x = (x - MEAN) / STD
    ph, pw = (-h) % PATCH, (-w) % PATCH
    x = F.pad(x, (0, pw, 0, ph), mode="reflect")
    if tta:
        x = torch.cat([x, x.flip(-1), x.flip(-2), x.flip(-1, -2)], dim=0)
    out = model(x.to(device))["regression"].float().cpu()
    if tta:
        out = (out[0] + out[1].flip(-1) + out[2].flip(-2) + out[3].flip(-1, -2)) / 4
    else:
        out = out[0]
    return out[0, :h, :w].numpy()
