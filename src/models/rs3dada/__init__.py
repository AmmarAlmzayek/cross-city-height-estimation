"""RS3DAda height model (ViT-L DINOv2 encoder + DPT head).

dpt.py and blocks.py are copied unchanged in logic from
https://github.com/JTRNEO/SynRS3D (commit ab5a485, MIT licence, see LICENSE),
from Song et al., "SynRS3D", NeurIPS 2024. Edits: relative import of blocks,
removed two unused imports.
"""
from .dpt import DPT_DINOv2

__all__ = ["DPT_DINOv2"]
