# Changelog

All changes are working-tree changes dated 2026-12-21; the repository has no
git commits. This file lists the final consolidated state. See
[`README.md`](README.md) for the outcome, canonical ownership table, gap map,
verification snapshot, and reproduction commands, and [`adr/`](adr/) for the
decisions.

## Documentation

- `docs/README.md` — change record, canonical ownership table, gap-to-fix map,
  verification snapshot, reproduction commands, operational notes, ADR index.
- `docs/CHANGELOG.md` — this file.
- `docs/adr/README.md` — ADR index.
- `docs/adr/0001-controller-observation-loop-and-decode.md` — controller state,
  protocol restart rule, adaptive JPEG decode, history/recent-action wiring.
- `docs/adr/0002-pointer-actions-and-asteroid-control.md` — pointer actions,
  Asteroid PLAY click, held-left fire overlay, generic exploration.
- `docs/adr/0003-checkpoint-shapes-and-survival-scoring.md` — real checkpoint
  dimensions, survival head load/wiring, pre-ranking survival score.
- `docs/adr/0004-system2-offline-and-multimodal-context.md` — offline-safe VLM
  directives and multimodal/temporal prompt context.
- `docs/adr/0005-agent-entrypoint-action-contract-and-warmup.md` — `Agent`
  entrypoint, real `gga.protocol.Action`, startup warmup, official server.
- `docs/adr/0006-local-runner-and-realism-gate.md` — canonical wrapper runner,
  official `gga.game.Game` browser mode, production profiler.
- `docs/adr/0007-canonical-ownership-and-duplicate-removal.md` — canonical
  ownership and duplicate-logic cleanup.
- `docs/adr/0008-compiled-inference-and-15ms-production-gate.md` — compiled
  fixed-shape encoder/predictor, warmup, eager fallback, 15 ms gate.

## Code and configuration changes

### `submission.py` — canonical owner

- Owns config loading, checkpoint resolution, world-model construction/loading,
  startup warmup/compile, `GGAAgentWrapper`, `Agent`, and `main()` (which starts
  the official `GGAInferenceServer`).
- Loads the single canonical `SurvivalValueHead` from
  `src/world_model/predictor.py`; infers its hidden width from the checkpoint.
- Uses the real checkpoint schema: encoder `encoder_hidden_dim=512`, predictor
  `predictor_hidden_dim=256`, `predictor_layers=4`,
  `max_horizon=max(16, horizon)`, survival head hidden 64; loads only
  shape-compatible keys via `_load_compatible_state`.
- Resolves checkpoints from `GGA_LEWM_CHECKPOINT`, `world_model.checkpoint`,
  repo-root relative paths, and `/kaggle/working` candidates.
- On CUDA compiles both fixed-shape encoder and predictor with
  `torch.compile(mode=compile_mode)` (config default `reduce-overhead`);
  compile failures fall back to eager.
- `_warmup_world_model` runs a zero uint8 encoder pass (cloned output) plus 20
  `LatentCEMPlanner.plan` calls under `torch.no_grad()` and synchronises CUDA;
  on failure reverts both modules to eager `_orig_mod` originals and re-warms.
- Returns real `gga.protocol.Action` from `GGAAgentWrapper.step()`; removed the
  local `AgentAction` alias/dataclass, duplicate `SurvivalValueHead`, and the
  duplicate wrapper `_sync_episode`/`_apply_tool_viewport` paths (now single-
  owned by the controller/System 1).

### `agent.py`

- Root entrypoint shim re-exporting `Agent` and `GGAAgentWrapper` from
  `submission.py` for `gga.runner` / `GGAInferenceServer`.

### `src/agent/controller.py`

- Initialise and reset all per-episode state (`_last_elapsed_s`,
  `_recent_actions`, `_subgoal_seeded`, step/reflex/flags/history, pixel
  tracker).
- Single owner of episode restart detection: reset on `elapsed_s <
  last_elapsed_s`, equal elapsed with empty `last_action`, dropped
  `reload`/`relaunch`, or published `game_id`/`title` change.
- Single owner of subgoal seeding from `info.description` once per episode.
- Decode `obs.image` JPEG bytes instead of treating integer `obs.frame` as
  pixels; parse JPEG SOF dimensions and select adaptive
  `IMREAD_REDUCED_COLOR_8/4/2` before one resize to `img_shape`.
- Pass `obs_info` to System 1; retain last 8 recent action summaries and up to
  3 history entries for System 2; forward rejected/dropped feedback to flags.
- Owns one `PixelDeltaTracker` from `src/telemetry.py` and passes `pixel_delta`
  into `TelemetryLogger.log_step(...)`; no local duplicate tracker.
- Never raises out of `step()`: unexpected exceptions return logged `skip`.

### `src/agent/system1_reflex.py`

- Detect pointer/fire/start intent from controls text, description, and subgoal.
- Menu clicks use viewport-normalized targets with Asteroid Capitalist PLAY
  `(0.5, 0.675)` first plus generic fallbacks; viewport comes from
  `obs.info.width/height`, frame shape, or 1600x1000, coordinates clamped.
- Overlay held-left-button fire on actions via `sequence` steps with rotating
  aim; preserve `max_sequence_steps`; keep firing under tight budget.
- Add generic pointer exploration, rejected-key filtering, and subgoal keyword
  bias.
- `.eval()` only when `.training` is true; clone compiled encoder outputs at
  both call sites to preserve them across CUDAGraph generations.

### `src/agent/state_flags.py`

- Runtime flags shared by System 1/System 2/controller; rejected-action and
  pixel-delta/stall updates guarded by a lock; episode reset helper.

### `src/agent/system2_planner.py`

- Add `VLMDirective.available`; failed/offline calls return `available=False`
  and `poll_latest` only records a note without mutating menu/control flags.
- Prompt includes description, controls, elapsed/stalled/remaining time,
  subgoal, and recent actions.
- Multimodal sheet: up to 3 history tiles (192 px) left of current frame
  (512 px max side), scaled to 160 px strip, JPEG quality 75.

### `src/world_model/predictor.py`

- Single canonical `SurvivalValueHead` definition; imported by `submission.py`
  and `scripts/train_lewm.py`.

### `src/world_model/cem_planner.py`

- Single `survival_weight` initialisation; compute `survival_logits` before
  `_score_rollouts` and add
  `survival_weight * mean(sigmoid(logits))` inside `_score_rollouts`.
- Remove the dead post-scoring survival block; `.eval()` predictor only when
  `.training` is true.

### `src/telemetry.py`

- Single canonical `PixelDeltaTracker`; `TelemetryLogger.log_step(...)` accepts
  controller-computed `pixel_delta` and only creates/computes its own when none
  is supplied.

### `src/env_setup.py`

- `GGA_ROOT` follows official kit semantics: harness root containing `gga/` and
  `games.json` (`<repo>/input` locally). Repo root discovery uses
  `GGA_REPO_ROOT` or the `src/env_setup.py` parent layout; input/work/browser
  discovery and staging unchanged in structure.

### `configs/local_12gb.yaml` and `configs/kaggle_96gb.yaml`

- One shared schema: CEM fields under `world_model.*`; duplicate `planning:`
  block removed.
- Real dimensions (`encoder_hidden_dim: 512`, `predictor_hidden_dim: 256`,
  `predictor_layers: 4`, `max_horizon >= 16`), checkpoint
  `work/checkpoints/lewm_multigame_surv.pt`, `survival_weight: 0.25`, CEM
  parameters, VLM timeout.
- Both enable `compile_encoder: true`, `compile_predictor: true`,
  `compile_mode: reduce-overhead`.

### `scripts/run_local_games.py` — canonical local runner

- Synthetic mode builds real `gga.protocol.Observation` objects via
  `SyntheticGameEnv` (JPEG bytes, elapsed, info metadata from `input/games.json`,
  frames, history, last_action feedback).
- Protocol tool set only; legacy aliases removed.
- Browser mode uses official `gga.game.Game` in headless mode with optional
  video and webm; legacy browser/input engine, auto-start probe, and stale
  `--load-wm`/`--game-url` plumbing removed.
- Reuses `submission.GGAAgentWrapper` for config/checkpoint/world-model/CEM/
  survival/telemetry; optional ring buffer + Zarr writer.
- Validates actions with `gga.protocol.validate`; prints trace locations.

### `scripts/profile_latency.py`

- Benchmarks production `GGAAgentWrapper` with configured checkpoint/CEM/
  survival head and real `gga.protocol.Observation` 1600x1000 JPEG frames
  (prefers `work/runs/verify_asteroid_final/**/final.jpg`, deterministic
  fallback).
- Default `--warmup-iters 20`; resets peak CUDA memory after warmup; reports
  mean, p95, peak VRAM, target flags, and projected 32x3000 compute.
- Duplicate inner `import os` removed.

### `scripts/run.sh`

- Gate restored to mean ≤15.0 ms, p95 ≤15.0 ms, peak VRAM ≤150.0 MB on the
  production profiler output.
- Runs canonical `run_local_games.py` synthetic + official browser modes and
  `submission.py` artifact check; trace analysis via `scripts/analyze_trace.py`.
- Removed `run_with_flags` help-text probing; `MODE=train` calls actual
  `collect_trajectories.py`/`train_lewm.py` flags (`--store`,
  `--steps-per-episode`, `--checkpoint`, `--steps`), added `TRAIN_STEPS`.
- Protected baseline checkpoint/candidate promotion flow retained.

### `scripts/collect_trajectories.py` and `scripts/train_lewm.py`

- Real CLI flags (`--store`, `--episodes`, `--steps-per-episode`; `--store`,
  `--checkpoint`, `--steps`, etc.).
- `train_lewm.py` imports the single canonical `SurvivalValueHead`; malformed
  module docstring fixed.

### `Makefile`

- `AGENT_FILE=agent.py` (root submission entrypoint), `PYTHONPATH=repo:input`,
  absolute `PLAYWRIGHT_BROWSERS_PATH`, no incorrect `GGA_ROOT` export.

### `README.md`

- Rewritten for the final workspace: canonical ownership summary, accurate
  layout/commands, official runner usage with root `agent.py`, gate and
  training helpers, updated troubleshooting; links to `docs/`.

## Removed stale/duplicate paths

- Duplicate `SurvivalValueHead` in `submission.py` (single owner:
  `src/world_model/predictor.py`).
- Duplicate `PixelDeltaTracker` in `controller.py` (single owner:
  `src/telemetry.py`).
- Wrapper duplicate `_sync_episode`/`_apply_tool_viewport` (single owner:
  controller/System 1).
- Local `AgentAction` dataclass/alias.
- Parallel world-model stacks in `run_local_games.py`/`profile_latency.py`.
- Legacy auto-start probe, hand-rolled browser/input engine, legacy tool
  aliases, `--load-wm`/`--game-url` flags.
- Duplicate `planning:` config block and mismatched placeholder config schema.
- `run_with_flags` training argument probing.

## Verification

See the full verification snapshot and reproduction commands in
[`README.md`](README.md#verification-snapshot). Key results:

- `py_compile` across `submission.py`, `agent.py`, `src/`, `scripts/`;
  `bash -n scripts/run.sh` pass.
- Production profile (3 x 100 iters): mean **10.57 / 10.58 / 10.57 ms**, p95
  **10.92 / 10.82 / 10.93 ms**, peak VRAM **63.3 MB** (target 15 ms; projected
  ~16.8 min for 32 x 3000 steps).
- Startup ~3.0–3.1 s with compiled encoder/predictor; eager fallback
  ~0.65–0.70 s; eager profile 14.12 ms mean / 14.35 ms p95.
- `scripts/run.sh MODE=test`: profiler `10.52 / 11.05 ms`, `63.3 MB`,
  submission artifact rows=1 columns `game_id,score`.
- `scripts/run.sh MODE=browser`: official `gga.game.Game` asteroid run 2/2
  steps, trace analyzer 0 errors/drops.
- Official `gga.runner` 0.5-minute Asteroid Capitalist: 149 steps, status `ok`,
  6 clicks + 143 sequences (143/143 held left), 47 CEM steps, wrapper meta
  mean 12.98 ms / p95 13.32 ms, reply mean 13.68 ms / p95 14.0 ms (single
  scheduling outlier 65.8 ms).
- Official `gga.runner` 0.25-minute tight-budget run: 74 steps, status `ok`,
  2 clicks + 72 sequences (72/72 held left), CEM disabled by budget.
- Checkpoint load: encoder 132/132, predictor 35/35, `SurvivalValueHead`
  loaded, planner output `(6,)`.
- Training helpers smoke: `collect_trajectories.py` wrote 1 episode / 4 rows;
  `train_lewm.py` ran 1 step and saved a 55 MB candidate checkpoint.
- `submission.py` script started official `GGAInferenceServer` locally and wrote
  placeholder `submission.parquet`, exit 0.
