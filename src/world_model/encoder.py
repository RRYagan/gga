"""LeWM encoder (placeholder, ~15M params, <2.5 GB VRAM target).

Planned behaviour
-----------------
- Vision backbone (small timm ViT or CNN) -> [CLS] token -> MLP projector ->
  BatchNorm1d.
- The final BatchNorm1d is deliberate: keep an isotropic Gaussian latent space
  for SIGReg; a final LayerNorm would distort it onto a hypersphere.
- Input: normalized frame batch (B, C, H, W); output: latent z (B, D) with D
  from config (local_12gb may use a smaller width than kaggle_96gb).
- Training uses the frozen/lightly tuned backbone path; inference runs under
  torch.no_grad() and fp16/bf16 where the config allows.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import timm


class LeWMEncoder(nn.Module):
    """Encodes (B, H, W, C) uint8/float frames into compact latent vectors.

    Uses a final BatchNorm1d (no trailing LayerNorm) so latent distributions
    can match an isotropic Gaussian under SIGReg without hypersphere collapse.
    """

    def __init__(
        self,
        latent_dim: int = 256,
        hidden_dim: int = 512,
        backbone_name: str = "resnet18",
        pretrained: bool = False,
        in_chans: int = 3,
    ) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            in_chans=in_chans,
            num_classes=0,
        )
        feat_dim = int(self.backbone.num_features)

        self.projector = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, self.latent_dim, bias=False),
            nn.BatchNorm1d(self.latent_dim),
        )

    def _preprocess_frames(self, frames: torch.Tensor) -> torch.Tensor:
        """Accept (B, H, W, C) or (B, C, H, W) uint8/float and return (B, C, H, W) float."""
        if frames.ndim != 4:
            raise ValueError(f"Expected 4D frame tensor, got shape {tuple(frames.shape)}")
        # Detect NHWC vs NCHW
        if frames.shape[-1] in (1, 3, 4) and frames.shape[1] not in (1, 3, 4):
            x = frames.permute(0, 3, 1, 2)
        else:
            x = frames
        x = x.to(dtype=torch.float32)
        if x.max() > 1.5:
            x = x / 255.0
        mean = x.new_tensor([0.485, 0.456, 0.406])[: x.shape[1]].view(1, -1, 1, 1)
        std = x.new_tensor([0.229, 0.224, 0.225])[: x.shape[1]].view(1, -1, 1, 1)
        return (x - mean) / std

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        x = self._preprocess_frames(frames)
        single_sample = x.shape[0] == 1 and self.training
        if single_sample:
            self.eval()
        try:
            feats = self.backbone(x)
            if feats.ndim > 2:
                feats = feats.flatten(1)
            return self.projector(feats)
        finally:
            if single_sample:
                self.train()