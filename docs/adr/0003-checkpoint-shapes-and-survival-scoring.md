# ADR 0003: Load the trained LeWM checkpoint with real dimensions and score survival before CEM ranking

- **Status:** Accepted
- **Date:** 2026-12-21
- **Files:** `submission.py`, `src/world_model/cem_planner.py`,
  `src/world_model/predictor.py`, `configs/local_12gb.yaml`,
  `configs/kaggle_96gb.yaml`, `scripts/run_local_games.py`,
  `scripts/train_lewm.py`
- **Related:** ADR 0007

## Context

The trained checkpoint `work/checkpoints/lewm_multigame_surv.pt` contains:

- encoder with projector hidden dimension **512** and latent dimension 256
  (132 checkpoint keys),
- predictor with hidden dimension **256**, **4 layers**, and a step-position
  embedding shaped `(16, 256)` — so `max_horizon` must be at least 16
  (35 checkpoint keys),
- game-agnostic survival head with hidden dimension **64**.

The previous wiring had three gaps:

1. Config/submission used mismatched or placeholder dimensions, so checkpoint
   keys could be silently skipped by a loose load.
2. The survival head was not loaded/wired into `LatentCEMPlanner`, even though
   the checkpoint and training script contained it.
3. `LatentCEMPlanner` had a duplicate `survival_weight` setup and computed
   survival scoring after `_score_rollouts` had already ranked candidates, so
   the survival term did not affect CEM selection.

## Decision

1. **Use the real checkpoint schema and safe loading.**
   `_build_world_model` resolves the checkpoint from `GGA_LEWM_CHECKPOINT`,
   config, repo-root relative paths, and `/kaggle/working` candidates. It builds
   the encoder with `encoder_hidden_dim` (default 512) and the predictor with
   separate `predictor_hidden_dim` (256), `predictor_layers` (4), and
   `max_horizon=max(16, horizon)`. `_load_compatible_state` loads only keys
   present in the model with matching shapes, so incompatible older files do
   not crash startup.
2. **Load and wire the survival head.**
   Infer the hidden width from `survival_head.net.0.weight` (64 here), build
   the single canonical `SurvivalValueHead` from
   `src/world_model/predictor.py` (also imported by `scripts/train_lewm.py`),
   load its state, and pass `survival_head` plus `survival_weight` (0.25 in both
   profiles) to `LatentCEMPlanner`. If no checkpoint exists, world-model loading
   is skipped cleanly (`loaded_wm=False`).
3. **Score survival inside candidate ranking.**
   In `LatentCEMPlanner.plan`, compute
   `survival_logits = surv_head(rollouts)` before `_score_rollouts` and pass
   them in. `_score_rollouts` adds
   `survival_weight * mean(sigmoid(survival_logits))` to candidate scores.
   Remove the duplicate weight setup and the dead post-scoring block.
4. **Keep both profiles on one schema.**
   `configs/local_12gb.yaml` and `configs/kaggle_96gb.yaml` expose matching
   world-model/CEM fields under `world_model.*` (the duplicate `planning:` block
   was removed), use `work/checkpoints/lewm_multigame_surv.pt` as the
   checkpoint path, and share the compile options (ADR 0007, ADR 0008).

## Consequences

- All 132 encoder and 35 predictor checkpoint keys now load, the survival head is
  active, and `LatentCEMPlanner.plan` returns a valid 6-step plan.
- Survival probability now participates in every CEM iteration's candidate
  ranking rather than being ignored.
- Config shape mismatches are less likely; future checkpoint dimension changes
  need matching config updates (the loader deliberately skips shape-mismatched
  keys instead of failing).
- The local runner uses the real model dimensions and checkpoint, keeping local
  and submission behavior aligned. No new module or architectural component was
  added.

## Verification

- Checkpoint load check: encoder **132/132**, predictor **35/35**, survival head
  `SurvivalValueHead` present, `planner.plan` output shape `(6,)`.
- Both YAML profiles parse and build the world model (`loaded_wm=True` on
  CUDA); `survival_weight=0.25`.
- Real runner meta reports `wm_loaded=True` and 47 steps with `used_cem=True` in
  the 0.5-minute Asteroid Capitalist run
  (`work/runs/verify_asteroid_final/asteroid_capitalist/steps.jsonl`).
