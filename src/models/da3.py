"""DA3: Depth Anything 3 Base fine-tuned to regress nDSM height in metres
(T1, pretrained depth prior; the newer counterpart of DAV2).

Uses the official `depth-anything-3` package (ByteDance Seed, code Apache
2.0; DA3-BASE weights Apache 2.0 on Hugging Face). Installed with --no-deps
into a separate env (height-da3) because its full dependency list (xformers,
open3d, moviepy, ...) would replace the server's PyTorch; only einops,
omegaconf and addict are added. The high-level API is not used (it imports
video and 3D export code); the network is built from its config.

Kept: the DINOv2-style ViT-B backbone and the DualDPT depth head, the same
two parts DAV2 uses. Dropped: the camera encoder and decoder (pose
estimation). The head's ray branch still runs but gets no loss.

Output: the depth head normally applies exp() to predict log-depth from the
camera. Probing DFC2023 tiles showed its log-depth is positive everywhere
(about 0.3 to 0.5) and barely correlated with nDSM height (-0.2 to 0.1,
sign varying by city), so no sign is imposed. Height = OUT_SCALE x the
head's linear output, OUT_SCALE = 10 m, with no activation; predictions are
clamped at 0 m only when scoring (src/eval/score_run.py), as for all models.

Why, from three failed E2 starts (all stuck at the all-zero L1 of about
4.6 m while DAV2 reached 2.0 m by step 400):
- ReLU (as in DAV2's head) and softplus both saturate. Tracing training
  showed predictions fall from about 7 m to exactly 0 m by step 60 to 80
  (most labels are 0 m, so the first updates push everything down) and the
  head then sits where the activation's slope is 0, so it never recovers.
- Without a scale the pretrained output (about 0.4) would need its last
  weights to grow about 75x to reach tens of metres, too slow at lr 5e-5.
A linear output never loses its gradient. OUT_SCALE was fixed before any
target data was seen. This differs from DAV2 (ReLU head, no scale): state it
when comparing the two.

Input: ImageNet mean/std (as DA3's own preprocessing), 512 px tiles resized
to 518 (patch size 14) and the prediction resized back to 512, as for DAV2.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

HF_ID = "depth-anything/DA3-BASE"
OUT_SCALE = 10.0  # metres per unit of head output; see docstring


class DA3(nn.Module):
    def __init__(self, pretrained: bool = True, side: int = 518):
        super().__init__()
        from depth_anything_3.cfg import create_object, load_config
        from depth_anything_3.registry import MODEL_REGISTRY

        self.side = side
        net = create_object(load_config(MODEL_REGISTRY["da3-base"]))
        net.cam_enc, net.cam_dec = None, None
        if pretrained:
            from huggingface_hub import hf_hub_download
            from safetensors.torch import load_file

            sd = load_file(hf_hub_download(HF_ID, "model.safetensors"))
            sd = {k[len("model."):]: v for k, v in sd.items() if not k.startswith(("model.cam_enc", "model.cam_dec"))}
            missing, unexpected = net.load_state_dict(sd, strict=False)
            assert not unexpected and all("output_conv2_aux" in k for k in missing), (missing, unexpected)
        net.head.activation = "linear"
        self.backbone, self.head = net.backbone, net.head

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        x = F.interpolate(x, size=(self.side, self.side), mode="bilinear", align_corners=False)
        feats, _ = self.backbone(x[:, None], cam_token=None, export_feat_layers=[],
                                 ref_view_strategy="saddle_balanced")
        d = self.head(feats, self.side, self.side, patch_start_idx=0)["depth"]
        d = OUT_SCALE * d.reshape(-1, 1, self.side, self.side)  # linear; clamped at 0 m only when scoring
        return F.interpolate(d, size=(h, w), mode="bilinear", align_corners=False)

    def param_groups(self, lr: float, backbone_factor: float) -> list[dict]:
        bb = [p for n, p in self.named_parameters() if n.startswith("backbone.")]
        rest = [p for n, p in self.named_parameters() if not n.startswith("backbone.")]
        return [{"params": bb, "lr": lr * backbone_factor}, {"params": rest, "lr": lr}]
