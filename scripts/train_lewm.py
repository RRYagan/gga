"""Train the LeWM encoder + predictor + game-agnostic survival head.

Planned flow
------------
1. Load a Zarr dataset through src/data_engine/episode_sampler.py with
   episode-aware strided windows (never cross an episode boundary).
2. Optimize total = L_pred + lambda * SIGReg from src/world_model/losses.py.
3. Log per-term losses, latent variance, and throughput; check the encoder's
   final BatchNorm keeps an isotropic latent space.
4. Checkpoint to work/checkpoints/lewm_<step>.pt and validate on held-out
   episodes.
5. Pick device/dtype/batch/rollout sizes from the active config (12 GB local
   vs 96 GB Kaggle).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data_engine.episode_sampler import ZarrEpisodeSampler
from src.world_model.encoder import LeWMEncoder
from src.world_model.losses import LeWMTotalLoss
from src.world_model.predictor import CausalLatentPredictor, SurvivalValueHead


def main() -> None:
    parser = argparse.ArgumentParser(description="Train LeWorldModel encoder, predictor, and survival head.")
    parser.add_argument("--store", type=Path, default=Path("work/zarr_store/trajectories.zarr"))
    parser.add_argument("--checkpoint", type=Path, default=Path("work/checkpoints/lewm_latest.pt"))
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--latent-dim", type=int, default=256)
    parser.add_argument("--act-dim", type=int, default=32)
    parser.add_argument("--backbone", type=str, default="resnet18")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--survival-weight", type=float, default=0.25)
    parser.add_argument("--sigreg-lambda", type=float, default=0.20)
    parser.add_argument("--ema-momentum", type=float, default=0.90)
    parser.add_argument("--held-out", type=int, default=0, help="Episodes held out for validation")
    parser.add_argument("--telemetry", type=Path, default=Path("work/telemetry/lewm_train.jsonl"),
                        help="Per-step world-model internal telemetry JSONL (EMA delta, latent drift, SIGReg curve)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sampler = ZarrEpisodeSampler(args.store, horizon=args.horizon, stride=1)
    if len(sampler) == 0:
        raise RuntimeError(f"No valid windows in {args.store}. Run collect_trajectories.py first.")

    # Main encoder (trainable), frozen EMA target encoder (JEPA collapse guard).
    enc = LeWMEncoder(latent_dim=args.latent_dim, backbone_name=args.backbone, pretrained=False).to(device)
    target_enc = LeWMEncoder(latent_dim=args.latent_dim, backbone_name=args.backbone, pretrained=False).to(device)
    # Seed the target from the main encoder so the EMA starts aligned.
    target_enc.load_state_dict(enc.state_dict())
    target_enc.eval()
    pred = CausalLatentPredictor(
        latent_dim=args.latent_dim,
        act_dim=args.act_dim,
        hidden_dim=args.latent_dim,
        num_layers=4,
        max_horizon=max(16, args.horizon),
    ).to(device)
    surv_head = SurvivalValueHead(latent_dim=args.latent_dim, hidden_dim=64).to(device)
    loss_fn = LeWMTotalLoss(sigreg_lambda=args.sigreg_lambda, num_slices=64).to(device)

    opt = torch.optim.AdamW(
        list(enc.parameters()) + list(pred.parameters()) + list(surv_head.parameters()),
        lr=args.lr,
    )

    momentum = min(max(float(args.ema_momentum), 0.0), 0.99)

    rng = np.random.default_rng(42)
    enc.train()
    pred.train()
    surv_head.train()

    for step in range(args.steps):
        batch = sampler.sample_batch(batch_size=args.batch_size, rng=rng)
        s_t = torch.as_tensor(batch["s_t"], device=device, dtype=torch.uint8)
        s_fut = torch.as_tensor(batch["s_future"], device=device, dtype=torch.uint8)
        a_fut = torch.as_tensor(batch["a_future"], device=device, dtype=torch.float32)

        b_sz, h_fut, h_px, w_px, c_px = s_fut.shape
        z_t = enc(s_t)
        # JEPA: predict against the frozen EMA target encoder, not the trainable one.
        with torch.no_grad():
            target_enc.eval()
            z_fut_target = target_enc(s_fut.reshape(b_sz * h_fut, h_px, w_px, c_px)).reshape(b_sz, h_fut, -1)
        z_fut_pred = pred(z_t, a_fut)

        all_z = torch.cat([z_t, z_fut_pred.reshape(b_sz * h_fut, -1)], dim=0)
        losses = loss_fn(z_fut_pred, z_fut_target, all_z)

        total_loss = losses.total
        surv_loss_val = 0.0
        if "survival_target" in batch and args.survival_weight > 0.0:
            surv_target = torch.as_tensor(batch["survival_target"], device=device, dtype=torch.float32).clamp(0.0, 1.0)
            surv_logits = surv_head(z_t.detach())
            surv_loss = F.binary_cross_entropy_with_logits(surv_logits, surv_target)
            total_loss = total_loss + args.survival_weight * surv_loss
            surv_loss_val = float(surv_loss.detach().item())

        opt.zero_grad(set_to_none=True)
        total_loss.backward()
        opt.step()

        # EMA update of the target encoder toward the main encoder.
        with torch.no_grad():
            for p_main, p_target in zip(enc.parameters(), target_enc.parameters()):
                p_target.mul_(momentum).add_(p_main, alpha=1.0 - momentum)

        # Internal telemetry per step: EMA target delta (parameter-space drift between
        # the trainable encoder and the frozen EMA target), latent drift, and the
        # SIGReg curve. This is the "under the hood" data that lets us watch JEPA
        # collapse risk directly instead of relying on the aggregate loss alone.
        ema_delta = 0.0
        with torch.no_grad():
            for p_main, p_target in zip(enc.parameters(), target_enc.parameters()):
                ema_delta += float((p_main - p_target).norm().item())
        latent_std = float(all_z.detach().std(dim=0).mean().item())
        telemetry_row = {
            "step": step + 1,
            "total": float(total_loss.detach().item()),
            "pred": float(losses.pred_loss.detach().item()),
            "sigreg": float(losses.sigreg_loss.detach().item()),
            "surv": surv_loss_val,
            "mean_std": latent_std,
            "ema_delta": ema_delta,
            "ema_momentum": momentum,
            "sigreg_lambda": args.sigreg_lambda,
        }
        # Write the per-step telemetry row into the JSONL (append mode).
        args.telemetry.parent.mkdir(parents=True, exist_ok=True)
        with args.telemetry.open("a", encoding="utf-8") as f:
            f.write(json.dumps(telemetry_row) + "\n")

        if (step + 1) % max(1, args.steps // 4) == 0 or step == 0:
            print(
                f"step={step + 1}/{args.steps} total={total_loss.detach().item():.4f} "
                f"pred={losses.pred_loss.detach().item():.4f} sigreg={losses.sigreg_loss.detach().item():.4f} "
                f"surv={surv_loss_val:.4f} mean_std={latent_std:.4f} ema_delta={ema_delta:.4f}"
            )

    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "encoder": enc.state_dict(),
            "predictor": pred.state_dict(),
            "survival_head": surv_head.state_dict(),
            "ema_target_encoder": target_enc.state_dict(),
        },
        args.checkpoint,
    )
    print(f"Saved checkpoint to {args.checkpoint}")


if __name__ == "__main__":
    main()