"""LeWM losses: latent prediction + SIGReg (placeholder).

Planned behaviour
-----------------
- L_pred: latent prediction error between rolled-out predictions and target
  encoded latents (cosine or MSE as chosen by config).
- SIGReg: sliced isotropic Gaussian regularization over 1-D random projections;
  prevents representation collapse and keeps the latent geometry usable by CEM.
- total = L_pred + lambda * SIGReg, with lambda and projection count from config.
- Return total loss plus per-term metrics (pred, sigreg, latent variance) for
  the training log; no in-place ops that break autograd.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class LeWMLossOutput:
    total: torch.Tensor
    pred_loss: torch.Tensor
    sigreg_loss: torch.Tensor


class SIGRegLoss(nn.Module):
    """1D projection Gaussian regularization to encourage an isotropic Gaussian latent space."""

    def __init__(self, num_slices: int = 64, eps: float = 1e-6) -> None:
        super().__init__()
        self.num_slices = int(num_slices)
        self.eps = float(eps)

    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        """Compute isotropic Gaussian projection penalty over latents of shape (N, D)."""
        if latents.ndim != 2 or latents.shape[0] < 2:
            return latents.new_tensor(0.0)

        n_samples, dim = latents.shape
        x = latents.to(dtype=torch.float32)
        x = x - x.mean(dim=0, keepdim=True)
        std = x.std(dim=0, keepdim=True, unbiased=False).clamp_min(self.eps)
        x_norm = x / std

        # Random unit projection directions: (D, K)
        dirs = torch.randn(dim, self.num_slices, device=x.device, dtype=x.dtype)
        dirs = F.normalize(dirs, dim=0, eps=self.eps)

        # Project samples onto 1D directions: (N, K)
        proj = x_norm @ dirs
        proj_sorted, _ = torch.sort(proj, dim=0)

        # Empirical CDF vs standard normal CDF Phi(z)
        ranks = (torch.arange(n_samples, device=x.device, dtype=x.dtype) + 0.5) / n_samples
        ranks = ranks.unsqueeze(1).expand(-1, self.num_slices)
        normal_cdf = 0.5 * (1.0 + torch.erf(proj_sorted / math.sqrt(2.0)))

        # Cramér-von Mises style distance between empirical and N(0, 1) CDFs
        cvm = torch.mean((normal_cdf - ranks) ** 2)
        # Also match marginal variance (~1.0) and kurtosis (~3.0) per 1D slice
        var_pen = torch.mean((proj.var(dim=0, unbiased=False) - 1.0) ** 2)
        kurt_pen = torch.mean((proj.pow(4).mean(dim=0) - 3.0) ** 2)
        return cvm + 0.1 * var_pen + 0.01 * kurt_pen


class LeWMTotalLoss(nn.Module):
    """Combines multi-step latent prediction loss with SIGReg."""

    def __init__(
        self,
        sigreg_lambda: float = 0.05,
        num_slices: int = 64,
        pred_type: str = "mse",
    ) -> None:
        super().__init__()
        self.sigreg_lambda = float(sigreg_lambda)
        self.pred_type = pred_type
        self.sigreg = SIGRegLoss(num_slices=num_slices)

    def forward(
        self,
        pred_z_seq: torch.Tensor,
        target_z_seq: torch.Tensor,
        all_latents: torch.Tensor,
    ) -> LeWMLossOutput:
        """pred_z_seq & target_z_seq: (B, H, D); all_latents: (N, D)."""
        if self.pred_type == "smooth_l1":
            pred_loss = F.smooth_l1_loss(pred_z_seq, target_z_seq)
        else:
            pred_loss = F.mse_loss(pred_z_seq, target_z_seq)

        sigreg_loss = self.sigreg(all_latents)
        total = pred_loss + self.sigreg_lambda * sigreg_loss
        return LeWMLossOutput(total=total, pred_loss=pred_loss, sigreg_loss=sigreg_loss)