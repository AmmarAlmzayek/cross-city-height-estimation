"""BINS: the UNET backbone with an AdaBins-style height head (M2).

Our own head, not HTC-DC Net and not HeightCLIP (no CLIP, no mViT):
- The U-Net decoder outputs K logits per pixel; a softmax over them gives
  each pixel a probability over K height bins.
- Bin widths are adaptive per image: an MLP on the globally pooled deepest
  encoder feature predicts K widths (softmax, plus a small floor) that split
  the fixed range [0, H_MAX] m. Bin centres are the midpoints.
- Height = sum over bins of probability x centre (expected value), so the
  output is continuous but cannot exceed the image's top bin centre.
- Training loss (src/train.py) = L1 on that height + CHAMFER_W x a
  bidirectional chamfer loss between the image's bin centres and its true
  heights, as in AdaBins, which pulls centres onto the heights present.

H_MAX = 200 m covers every DFC2023 label (max 183 m, New Delhi). The share
of target pixels whose true height lies above the image's top centre is
scored separately (src/eval/score_run.py), as the survey checklist asks.
"""

from __future__ import annotations

import segmentation_models_pytorch as smp
import torch
from torch import nn

H_MAX = 200.0
CHAMFER_W = 0.1


class BINS(nn.Module):
    def __init__(self, encoder: str = "resnet34", pretrained: bool = True, k: int = 128,
                 h_max: float = H_MAX):
        super().__init__()
        self.k, self.h_max = k, h_max
        self.unet = smp.Unet(encoder, encoder_weights="imagenet" if pretrained else None,
                             in_channels=3, classes=k)
        c = self.unet.encoder.out_channels[-1]
        self.width_mlp = nn.Sequential(nn.Linear(c, 256), nn.ReLU(inplace=True), nn.Linear(256, k))
        self.last_centres: torch.Tensor | None = None
        # Start near the label prior (mostly ground): logit bias falls with bin
        # index, so the initial expected height is a few metres, not h_max / 2.
        head = [m for m in self.unet.segmentation_head.modules() if isinstance(m, nn.Conv2d)][-1]
        with torch.no_grad():
            head.bias.copy_(-0.2 * torch.arange(k, dtype=head.bias.dtype))

    def centres(self, deepest: torch.Tensor) -> torch.Tensor:
        w = torch.softmax(self.width_mlp(deepest.float().mean((2, 3))), dim=1)
        w = (w + 1e-3) / (1 + 1e-3 * self.k)  # floor keeps every bin open
        edges = torch.cumsum(w, dim=1) * self.h_max
        edges = torch.cat([torch.zeros_like(edges[:, :1]), edges], dim=1)
        return 0.5 * (edges[:, :-1] + edges[:, 1:])  # (B, K) metres

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.unet.encoder(x)
        logits = self.unet.segmentation_head(self.unet.decoder(feats))
        c = self.centres(feats[-1])
        self.last_centres = c
        p = torch.softmax(logits.float(), dim=1)
        return (p * c[:, :, None, None]).sum(1, keepdim=True)

    def aux_loss(self, y: torch.Tensor, n_samples: int = 4096) -> torch.Tensor:
        """Bidirectional chamfer distance between bin centres and true heights
        (random pixel sample per image), weighted by CHAMFER_W."""
        c = self.last_centres
        b = y.shape[0]
        flat = y.reshape(b, -1)
        idx = torch.randint(0, flat.shape[1], (b, n_samples), device=y.device)
        t = torch.gather(flat, 1, idx)  # (B, S)
        d = (c[:, :, None] - t[:, None, :]).abs()  # (B, K, S)
        return CHAMFER_W * (d.min(1).values.mean() + d.min(2).values.mean())
