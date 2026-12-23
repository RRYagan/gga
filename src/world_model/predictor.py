"""Causal action-conditioned latent dynamics predictor (placeholder).

Planned behaviour
-----------------
- Embed discrete/continuous actions, combine with latent z_t, and apply a
  causal block stack conditioned by AdaLN-Zero.
- One-step API: z_{t+1} = f(z_t, a_t).
- Multi-step API: roll out a horizon for CEM, batched over candidate sequences
  under torch.no_grad() at inference.
- Training-time path returns predicted latents aligned with target encoder
  outputs for L_pred.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class AdaLNZeroBlock(nn.Module):
    """Residual latent block modulated by action conditioning via AdaLN-Zero."""

    def __init__(self, d_model: int, cond_dim: int, mlp_ratio: float = 2.0) -> None:
        super().__init__()
        hidden = int(d_model * mlp_ratio)
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.fc1 = nn.Linear(d_model, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, d_model)

        # Produces [shift1, scale1, gate1, scale2, gate2]
        self.ada_proj = nn.Linear(cond_dim, d_model * 5)
        nn.init.zeros_(self.ada_proj.weight)
        nn.init.zeros_(self.ada_proj.bias)

    def forward(self, h: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        shift1, scale1, gate1, scale2, gate2 = self.ada_proj(cond).chunk(5, dim=-1)
        h_mod = self.norm1(h) * (1.0 + scale1) + shift1
        out = self.fc2(self.act(self.fc1(h_mod)))
        h = h + gate1 * out
        h = h + gate2 * (scale2 * h)
        return h


class CausalLatentPredictor(nn.Module):
    """Causal action-conditioned predictor rolling out z_{t+1:t+H} from z_t and a_{t:t+H-1}."""

    def __init__(
        self,
        latent_dim: int = 256,
        act_dim: int = 32,
        hidden_dim: int = 256,
        num_layers: int = 4,
        max_horizon: int = 32,
        num_games: int = 100,
    ) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.act_dim = int(act_dim)
        self.hidden_dim = int(hidden_dim)
        self.max_horizon = int(max_horizon)
        self.num_games = int(num_games)

        self.state_in = nn.Linear(self.latent_dim, self.hidden_dim)
        self.act_in = nn.Sequential(
            nn.Linear(self.act_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.step_pos_emb = nn.Embedding(self.max_horizon, self.hidden_dim)
        self.game_emb = nn.Embedding(self.num_games, self.hidden_dim)

        self.blocks = nn.ModuleList(
            [AdaLNZeroBlock(self.hidden_dim, self.hidden_dim) for _ in range(num_layers)]
        )
        self.out_proj = nn.Sequential(
            nn.LayerNorm(self.hidden_dim),
            nn.Linear(self.hidden_dim, self.latent_dim),
        )

    def step(self, z_curr: torch.Tensor, act_curr: torch.Tensor, step_idx: int, game_id: int | None = None) -> torch.Tensor:
        """Predict next latent z_{t+k+1} given current latent z_{t+k}, action a_{t+k}, and game_id."""
        if step_idx >= self.max_horizon:
            raise ValueError(f"step_idx {step_idx} exceeds max_horizon {self.max_horizon}")
        h = self.state_in(z_curr)
        pos = self.step_pos_emb.weight[step_idx].unsqueeze(0).expand(z_curr.shape[0], -1)
        cond = self.act_in(act_curr) + pos
        if game_id is not None:
            g_emb = self.game_emb.weight[game_id % self.num_games].unsqueeze(0).expand(z_curr.shape[0], -1)
            cond = cond + g_emb
        for block in self.blocks:
            h = block(h, cond)
        return z_curr + self.out_proj(h)

    def forward(self, z_t: torch.Tensor, actions: torch.Tensor, game_id: int | None = None) -> torch.Tensor:
        """Roll out autoregressively over actions of shape (B, H, A) -> (B, H, D), conditioned on game_id."""
        if actions.ndim != 3:
            raise ValueError(f"Expected actions (B, H, A), got {tuple(actions.shape)}")
        _, horizon, _ = actions.shape
        if horizon > self.max_horizon:
            raise ValueError(f"Horizon {horizon} exceeds max_horizon {self.max_horizon}")

        z_curr = z_t
        preds: list[torch.Tensor] = []
        for k in range(horizon):
            z_curr = self.step(z_curr, actions[:, k, :], step_idx=k, game_id=game_id)
            preds.append(z_curr)
        return torch.stack(preds, dim=1)


class SurvivalValueHead(nn.Module):
    """MLP predicting game-agnostic survival/progress logits from a latent z."""

    def __init__(self, latent_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z).squeeze(-1)