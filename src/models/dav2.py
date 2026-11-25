"""DAV2: Depth Anything V2 Base (relative-depth checkpoint) fine-tuned to
regress nDSM height in metres (T1, pretrained depth prior).

Uses the Hugging Face port (depth-anything/Depth-Anything-V2-Base-hf): a
DINOv2 ViT-B/14 backbone with a DPT neck and head whose last layer is a ReLU,
so outputs are non-negative. The ViT needs sides that are multiples of 14,
so 512 px tiles are resized to 518 on the way in and the prediction is
resized back to 512. Input normalisation is ImageNet mean/std, the same as
for UNET (src/data/dataset.py).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

HF_ID = "depth-anything/Depth-Anything-V2-Base-hf"


class DAV2(nn.Module):
    def __init__(self, pretrained: bool = True, side: int = 518):
        super().__init__()
        from transformers import AutoConfig, AutoModelForDepthEstimation

        self.side = side
        self.net = (AutoModelForDepthEstimation.from_pretrained(HF_ID) if pretrained
                    else AutoModelForDepthEstimation.from_config(AutoConfig.from_pretrained(HF_ID)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        x = F.interpolate(x, size=(self.side, self.side), mode="bilinear", align_corners=False)
        d = self.net(pixel_values=x).predicted_depth[:, None]
        return F.interpolate(d, size=(h, w), mode="bilinear", align_corners=False)

    def param_groups(self, lr: float, backbone_factor: float) -> list[dict]:
        bb = [p for n, p in self.named_parameters() if n.startswith("net.backbone.")]
        rest = [p for n, p in self.named_parameters() if not n.startswith("net.backbone.")]
        return [{"params": bb, "lr": lr * backbone_factor}, {"params": rest, "lr": lr}]
