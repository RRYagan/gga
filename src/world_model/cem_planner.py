"""Batched cross-entropy-method planner over latent rollouts."""
from __future__ import annotations

from dataclasses import dataclass
import torch
import torch.nn.functional as F

from .predictor import CausalLatentPredictor


@dataclass
class CEMPlanResult:
    """Output of a batched Cross-Entropy Method rollout in latent space."""

    best_action_indices: torch.Tensor   # (H,) int64 indices in [0, num_actions)
    best_actions: torch.Tensor          # (H, act_dim) float32 one-hot/encoded actions
    best_score: float
    action_probs: torch.Tensor          # (H, num_actions) float32 refined distribution
    predicted_latents: torch.Tensor     # (H, latent_dim) float32 best rollout path


class LatentCEMPlanner:
    """Batched CEM planner over CausalLatentPredictor under torch.no_grad()."""

    def __init__(
        self,
        num_actions: int = 8,
        act_dim: int | None = None,
        horizon: int = 6,
        num_candidates: int = 128,
        num_elites: int = 16,
        num_iters: int = 3,
        temperature: float = 0.5,
        goal_weight: float = 1.0,
        novelty_weight: float = 0.25,
        step_novelty_weight: float = 0.1,
        momentum: float = 0.3,
        repeat_penalty: float = 0.15,
        skew_penalty: float = 0.2,
        survival_weight: float = 0.0,
        survival_head: torch.nn.Module | None = None,
    ) -> None:
        if num_actions < 1:
            raise ValueError("num_actions must be >= 1")
        self.num_actions = int(num_actions)
        self.act_dim = int(act_dim) if act_dim is not None else int(num_actions)
        if self.act_dim < self.num_actions:
            raise ValueError("act_dim must be >= num_actions for one-hot action encoding")

        self.horizon = max(1, int(horizon))
        self.num_candidates = max(1, int(num_candidates))
        self.num_elites = max(1, min(int(num_elites), self.num_candidates))
        self.num_iters = max(1, int(num_iters))
        self.temperature = max(1e-3, float(temperature))
        self.goal_weight = float(goal_weight)
        self.novelty_weight = float(novelty_weight)
        self.step_novelty_weight = float(step_novelty_weight)
        self.momentum = min(max(float(momentum), 0.0), 0.99)
        self.repeat_penalty = max(0.0, float(repeat_penalty))
        self.skew_penalty = max(0.0, float(skew_penalty))
        self.survival_weight = float(survival_weight)
        self.survival_head = survival_head

    def _indices_to_actions(self, indices: torch.Tensor, device: torch.device, num_classes: int | None = None) -> torch.Tensor:
        """Convert candidate action indices (M, H) into action vectors (M, H, act_dim)."""
        # num_classes overrides self.num_actions when the caller passes a dynamic
        # control-surface width (learned/allowed keys); keeps one-hot shapes consistent.
        width = num_classes if num_classes is not None else self.num_actions
        m_cand, hor = indices.shape
        out = torch.zeros((m_cand, hor, self.act_dim), device=device, dtype=torch.float32)
        one_hot = F.one_hot(indices, num_classes=width).to(dtype=torch.float32)
        out[:, :, : min(width, self.act_dim)] = one_hot
        return out

    def _score_rollouts(
        self,
        z_start: torch.Tensor,
        rollout_latents: torch.Tensor,
        z_goal: torch.Tensor | None = None,
        allowed_mask: torch.Tensor | None = None,
        action_indices: torch.Tensor | None = None,
        recent_action_counts: torch.Tensor | None = None,
        action_side_risk: torch.Tensor | None = None,
        survival_logits: torch.Tensor | None = None,
        num_classes: int | None = None,
        done_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Score candidate trajectories of shape (M, H, D) from z_start of shape (1, D), with done masking."""
        width = num_classes if num_classes is not None else self.num_actions
        disp = rollout_latents - z_start.unsqueeze(1)
        step_dists = torch.linalg.norm(disp, dim=-1)  # (M, H)
        terminal_novelty = step_dists[:, -1]
        mean_step_novelty = step_dists.mean(dim=-1)

        score = self.novelty_weight * terminal_novelty + self.step_novelty_weight * mean_step_novelty

        if z_goal is not None:
            goal_vec = z_goal.view(1, 1, -1)
            dist_to_goal = torch.linalg.norm(rollout_latents - goal_vec, dim=-1)  # (M, H)
            min_goal_dist = dist_to_goal.min(dim=-1).values
            final_goal_dist = dist_to_goal[:, -1]
            score = score - self.goal_weight * (0.7 * final_goal_dist + 0.3 * min_goal_dist)

        if action_indices is not None and action_indices.shape[1] > 1 and self.repeat_penalty > 0.0:
            same_as_prev = (action_indices[:, 1:] == action_indices[:, :-1]).to(dtype=score.dtype)
            repeat_ratio = same_as_prev.mean(dim=-1)
            score = score - self.repeat_penalty * repeat_ratio

        if action_indices is not None and self.skew_penalty > 0.0:
            oh = F.one_hot(action_indices, num_classes=width).to(dtype=score.dtype)  # (M, H, A)
            cand_counts = oh.sum(dim=1)  # (M, A)
            if recent_action_counts is not None:
                hist = recent_action_counts.to(device=cand_counts.device, dtype=cand_counts.dtype).unsqueeze(0)
                total_counts = cand_counts + 0.5 * hist
            else:
                total_counts = cand_counts
            max_share = total_counts.max(dim=-1).values / total_counts.sum(dim=-1).clamp_min(1.0)
            excess_skew = (max_share - (1.0 / max(1, width))).clamp_min(0.0)
            score = score - self.skew_penalty * excess_skew

        # Penalize erratic latent jumps at the final step while rewarding non-zero displacement
        if rollout_latents.shape[1] > 1:
            step_deltas = torch.linalg.norm(
                rollout_latents[:, 1:] - rollout_latents[:, :-1], dim=-1
            )  # (M, H-1)
            smoothness_cost = step_deltas.std(dim=-1)
            score = score - 0.1 * smoothness_cost

        if action_side_risk is not None and action_indices is not None:
            risk_vec = action_side_risk.to(device=action_indices.device, dtype=score.dtype)
            step_risk = risk_vec[action_indices]  # (M, H)
            score = score - 1.5 * step_risk.mean(dim=-1)

        if allowed_mask is not None and action_indices is not None:
            mask = allowed_mask.to(device=action_indices.device, dtype=torch.bool)
            if mask.any():
                valid_step = mask[action_indices]  # (M, H)
                disallowed_count = (~valid_step).sum(dim=-1).to(dtype=score.dtype)
                score = score - 1e4 * disallowed_count

        if survival_logits is not None and self.survival_weight != 0.0:
            surv_probs = torch.sigmoid(survival_logits.to(device=score.device, dtype=score.dtype))
            if surv_probs.ndim == 3:
                surv_probs = surv_probs.squeeze(-1)
            mean_survival = surv_probs.mean(dim=-1)
            score = score + self.survival_weight * mean_survival

        # Done masking: penalize terminal steps (done=True) heavily
        if done_mask is not None:
            done_penalty = done_mask.to(device=score.device, dtype=score.dtype).sum(dim=-1)
            score = score - 1e4 * done_penalty

        return torch.nan_to_num(score, nan=-1e9, posinf=1e9, neginf=-1e9)

    @torch.no_grad()
    def plan(
        self,
        predictor: CausalLatentPredictor,
        z_t: torch.Tensor,
        z_goal: torch.Tensor | None = None,
        allowed_mask: torch.Tensor | None = None,
        init_probs: torch.Tensor | None = None,
        recent_action_counts: torch.Tensor | None = None,
        action_side_risk: torch.Tensor | None = None,
        game_id: int | None = None,
    ) -> CEMPlanResult:
        """Run CEM over candidate action sequences and return the highest-scoring rollout."""
        if predictor.training:
            predictor.eval()
        device = z_t.device
        z_start = z_t.detach().to(device=device, dtype=torch.float32)
        if z_start.ndim == 1:
            z_start = z_start.unsqueeze(0)
        z_start_batch = z_start.expand(self.num_candidates, -1)

        # Dynamic action width: when init_probs is given, its shape[-1] is the
        # game's real control surface (learned/allowed keys), which may be fewer
        # than self.num_actions. The loop must use that width everywhere so the
        # one-hot refinement matches the prior probs shape (no hardcoding).
        a_dim = init_probs.shape[-1] if init_probs is not None else self.num_actions

        if init_probs is not None:
            probs = init_probs.detach().to(device=device, dtype=torch.float32).clone()
        else:
            probs = torch.full(
                (self.horizon, a_dim),
                1.0 / a_dim,
                device=device,
                dtype=torch.float32,
            )

        if allowed_mask is not None:
            mask = allowed_mask.to(device=device, dtype=torch.bool)
            if mask.any():
                probs = probs * mask.unsqueeze(0)
                row_sums = probs.sum(dim=-1, keepdim=True)
                fallback = mask.to(dtype=torch.float32).unsqueeze(0) / mask.sum().clamp_min(1)
                probs = torch.where(row_sums > 1e-8, probs / row_sums.clamp_min(1e-8), fallback)

        best_indices: torch.Tensor | None = None
        best_actions: torch.Tensor | None = None
        best_latents: torch.Tensor | None = None
        best_score = float("-inf")

        for _ in range(self.num_iters):
            flat_probs = probs.clamp_min(1e-6)
            flat_probs = flat_probs / flat_probs.sum(dim=-1, keepdim=True)
            sampled_flat = torch.multinomial(
                flat_probs,
                num_samples=self.num_candidates,
                replacement=True,
            )  # (H, M)
            cand_indices = sampled_flat.t().contiguous()  # (M, H)
            cand_actions = self._indices_to_actions(cand_indices, device=device, num_classes=a_dim)  # (M, H, act_dim)

            rollouts = predictor(z_start_batch, cand_actions, game_id=game_id)  # (M, H, D)
            surv_head = getattr(self, "survival_head", None)
            survival_logits: torch.Tensor | None = None
            if surv_head is not None and self.survival_weight != 0.0:
                survival_logits = surv_head(rollouts)
            scores = self._score_rollouts(
                z_start=z_start,
                rollout_latents=rollouts,
                z_goal=z_goal,
                allowed_mask=allowed_mask,
                action_indices=cand_indices,
                recent_action_counts=recent_action_counts,
                action_side_risk=action_side_risk,
                survival_logits=survival_logits,
                num_classes=a_dim,
            )  # (M,)

            iter_best_val, iter_best_idx = torch.max(scores, dim=0)
            iter_best_score = float(iter_best_val.item())
            if iter_best_score > best_score or best_indices is None:
                best_score = iter_best_score
                best_indices = cand_indices[iter_best_idx].clone()
                best_actions = cand_actions[iter_best_idx].clone()
                best_latents = rollouts[iter_best_idx].clone()

            elite_k = min(self.num_elites, self.num_candidates)
            _, elite_idx = torch.topk(scores, k=elite_k, largest=True, sorted=False)
            elite_actions = cand_indices[elite_idx]  # (K, H)
            elite_scores = scores[elite_idx]  # (K,)

            weights = F.softmax(elite_scores / self.temperature, dim=0).unsqueeze(1)  # (K, 1)
            elite_oh = F.one_hot(elite_actions, num_classes=a_dim).to(dtype=torch.float32)  # (K, H, A)
            refined = (elite_oh * weights.unsqueeze(-1)).sum(dim=0)  # (H, A)
            refined = refined / refined.sum(dim=-1, keepdim=True).clamp_min(1e-8)

            probs = self.momentum * probs + (1.0 - self.momentum) * refined
            if allowed_mask is not None:
                mask = allowed_mask.to(device=device, dtype=torch.bool)
                if mask.any():
                    probs = probs * mask.unsqueeze(0)
                    row_sums = probs.sum(dim=-1, keepdim=True)
                    fallback = mask.to(dtype=torch.float32).unsqueeze(0) / mask.sum().clamp_min(1)
                    probs = torch.where(row_sums > 1e-8, probs / row_sums.clamp_min(1e-8), fallback)

        assert best_indices is not None and best_actions is not None and best_latents is not None
        return CEMPlanResult(
            best_action_indices=best_indices,
            best_actions=best_actions,
            best_score=best_score,
            action_probs=probs,
            predicted_latents=best_latents,
        )