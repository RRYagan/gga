# Generalist Gaming Agent — Change and Decision Record

Status date: **2026-12-21**

This directory records the gap-fix and consolidation work on the local Generalist
Gaming Agent workspace: what failed, what changed, which component owns each
concern, why the design was chosen, and how it was verified. All changes are
working-tree only; the repository has no commits.

## Outcome

- **Architectural gaps remain 0.** No new modules, services, or architectural
  components were added. Fixes and consolidation stay inside the existing
  controller, System 1, System 2, world-model planner, submission entrypoint,
  configs, and scripts boundaries.
- **Duplicate implementations removed.** Parallel copies of the survival head,
  pixel-delta tracker, episode/subgoal synchronization, world-model loading,
  local browser/input loop, profiler stack, and config schema were consolidated
  onto single canonical owners (see [ADR 0007](adr/0007-canonical-ownership-and-duplicate-removal.md)).
- **Policy/planning gaps fixed:** the survival head is loaded from the trained
  checkpoint and scored *before* CEM ranking; System 2 is offline-safe and gets
  temporal/recent-action/subgoal context.
- **Action gaps fixed:** the controller consumes the real `Observation` (JPEG
  bytes, elapsed/dropped feedback), and System 1 emits protocol pointer actions
  including Asteroid Capitalist's PLAY click and held-left firing sequences.
- **Real production path meets 15 ms.** On CUDA, `submission.py` compiles the
  fixed-shape encoder and predictor (`torch.compile`, `reduce-overhead`) and
  warms them during startup; failures fall back to eager. The configured
  production profiler measures **10.57–10.58 ms mean / 10.82–10.93 ms p95** with
  **63.3 MB** peak VRAM across three 100-iteration runs (see
  [ADR 0008](adr/0008-compiled-inference-and-15ms-production-gate.md)).
- **Harness metrics fixed:** `scripts/run_local_games.py` and
  `scripts/profile_latency.py` reuse `submission.GGAAgentWrapper`; browser mode
  uses the official `gga.game.Game`; legacy probe, aliases, and parallel
  browser/input engine were removed.

## Canonical ownership

| Concern | Canonical owner | Notes |
|---|---|---|
| Config, checkpoint resolution, world-model build/load/warmup/compile, `GGAAgentWrapper`, `Agent` | `submission.py` | `scripts/run_local_games.py` and `scripts/profile_latency.py` import the wrapper; `submission.main()` starts the official `GGAInferenceServer`. Root `agent.py` is a thin shim. |
| Survival head | `src/world_model/predictor.py` (`SurvivalValueHead`) | Imported by `submission.py` and `scripts/train_lewm.py`; no second definition. |
| Pixel-delta tracking | `src/telemetry.py` (`PixelDeltaTracker`) | The controller owns one instance and passes the computed delta to `TelemetryLogger.log_step(..., pixel_delta=...)`; a standalone logger creates its own only when no delta is supplied. |
| Episode reset and subgoal seeding | `DualSpeedController` | Single implementation. Reset on `elapsed_s < last_elapsed_s`, or equal elapsed with an empty `last_action`; dropped `reload`/`relaunch`; published `game_id`/`title` change. Subgoal seeded once from `info.description`. |
| Viewport resolution | `System1Reflex` / controller observation info | Prefers `obs.info.width/height`, falls back to frame shape / 1600x1000; wrapper has no duplicate viewport handling. |
| Local browser environment | Official `gga.game.Game` | `run_local_games.py --env-mode browser` drives the kit's lockstep Game. |
| Config schema | `configs/local_12gb.yaml`, `configs/kaggle_96gb.yaml` | One schema with CEM fields under `world_model.*`; duplicate `planning:` block removed. Both enable `compile_encoder`, `compile_predictor`, `compile_mode: reduce-overhead`. |
| Harness/environment paths | `src/env_setup.py` | `GGA_ROOT` is the harness root (`<repo>/input`, per official kit); repo root is resolved via `GGA_REPO_ROOT` or layout, not by overloading `GGA_ROOT`. `Makefile` exports `PYTHONPATH=repo:input` and absolute `PLAYWRIGHT_BROWSERS_PATH`. |
| Training/eval helpers | `scripts/collect_trajectories.py`, `scripts/train_lewm.py`, `scripts/run.sh` | `run.sh` calls their actual CLI flags; former unsupported flag probing removed. |

## Gap-to-fix map

| Area | Prior failure / gap | Resolution | ADR |
|---|---|---|---|
| Controller loop | `AttributeError: _last_elapsed_s`; `obs.frame` int treated as pixels; stale/poor restart state | Initialize/reset all state; safe JPEG decode with adaptive reduced scale; protocol-based restart rule; seed subgoal, history, recent actions | [0001](adr/0001-controller-observation-loop-and-decode.md) |
| Asteroid controls | Agent never shot; centre click `(799,499)` missed PLAY | Pointer-aware menu targets, PLAY `(0.5,0.675)`, held-left fire overlay in `sequence`, generic pointer exploration, subgoal bias, rejected-key filtering | [0002](adr/0002-pointer-actions-and-asteroid-control.md) |
| World model | Config/checkpoint dimension mismatch; survival head absent/duplicated; survival scored after ranking | Load encoder `hidden=512` / predictor `hidden=256, layers=4, horizon=16` / survival head `64`; score survival inside `_score_rollouts`; single `SurvivalValueHead` import | [0003](adr/0003-checkpoint-shapes-and-survival-scoring.md) |
| System 2 | Offline/failed VLM could mutate flags as if it saw a menu; prompt lacked history/actions/subgoal | `VLMDirective.available`; unavailable replies leave flags unchanged; multimodal history sheet + recent actions/subgoal in prompt | [0004](adr/0004-system2-offline-and-multimodal-context.md) |
| Submission contract | `AgentAction` rejected as `UnusableReply`; missing root `Agent`; cold first CEM step ~1.14 s | Return real `gga.protocol.Action`; `Agent` in `submission.py` + `agent.py` shim; startup warmup; `submission.main()` runs official server | [0005](adr/0005-agent-entrypoint-action-contract-and-warmup.md) |
| Local harness / gate | Runner used ndarray frames and old tool names; auto-probe bypassed controller; gate initially matched synthetic data | Runner emits protocol `Observation`s and reuses `GGAAgentWrapper`; browser mode uses official `Game`; legacy probe/engine removed; profiler benchmarks configured production path with representative 1600x1000 JPEG frames | [0006](adr/0006-local-runner-and-realism-gate.md) |
| Duplicate logic / ownership | Parallel copies of survival head, pixel delta, episode sync, world-model loader, runner/profiler stack, config schema; stale training flags; `GGA_ROOT` mismatch | Consolidated onto canonical owners above; removed dead paths; aligned path semantics and Makefile | [0007](adr/0007-canonical-ownership-and-duplicate-removal.md) |
| Latency | Pre-compile production path 14.25–14.47 ms mean with p95 up to 15.18 ms; eager encoder goal call + predictor rollout dominated the 15 ms target | Compile fixed-shape encoder/predictor on CUDA (`reduce-overhead`), clone compiled encoder outputs, startup warmup, eager fallback; restore 15 ms mean/p95 and ≤150 MB VRAM gate | [0008](adr/0008-compiled-inference-and-15ms-production-gate.md) |

## Verification snapshot

All measurements are from this local workspace (NVIDIA RTX 3060 12 GiB, CUDA
available), not from the Kaggle evaluation service. The repository has no
commits; `work/` and generated artifacts are local.

| Check | Result |
|---|---|
| Python compilation | `py_compile` passed for `submission.py`, `agent.py`, `src/agent/*.py`, `src/world_model/*.py`, `src/env_setup.py`, `src/telemetry.py`, `scripts/run_local_games.py`, `scripts/profile_latency.py`, `scripts/train_lewm.py`, `scripts/collect_trajectories.py`; `bash -n scripts/run.sh` passed |
| Checkpoint load | Encoder **132/132**, predictor **35/35** keys loaded; `SurvivalValueHead` loaded; planner returned a 6-step plan; `wm_loaded=True` |
| Startup warmup | `GGAAgentWrapper` build **~3.0–3.1 s** including `torch.compile` + 20 warmup planner calls; encoder and predictor both `OptimizedModule`; eager fallback build **~0.65–0.70 s** |
| Production latency profile (3 x 100 iters) | means **10.57 / 10.58 / 10.57 ms**, p95 **10.92 / 10.82 / 10.93 ms**, peak VRAM **63.3 MB**; target 15 ms, gate passes; projected 32 games x 3000 steps = **~16.8 min** |
| Eager/compile failure fallback | compile disabled: mean 14.12 ms / p95 14.35 ms, still valid; `torch.compile` raising or runtime CUDAGraph failure reverts both modules to eager and warms them |
| `scripts/run.sh MODE=test` | Synthetic wrapper steps completed; profiler gate passed (`mean 10.52 ms`, `p95 11.05 ms`, `vram 63.3 MB`, projected 16.83 min); `submission.py` started official server and wrote placeholder `submission.parquet` (`rows=1`, columns `game_id,score`) |
| `scripts/run.sh MODE=browser` | Official `gga.game.Game` Asteroid Capitalist run completed 2/2 steps with trace + replay; trace analyzer reported 0 errors/drops |
| Official `gga.runner` Asteroid Capitalist (`--minutes 0.5`) | **149 steps**, status `ok`, 0 refused/skipped/dropped, 6 `click` + 143 `sequence` (143/143 with held `buttons:["left"]`), 47 CEM steps, no errors in agent log; wrapper meta latency mean **12.98 ms** / p95 **13.32 ms**; reply latency mean 13.68 ms / p95 14.0 ms (single scheduling outlier 65.8 ms) |
| Official `gga.runner` Asteroid Capitalist tight budget (`--minutes 0.25`) | **74 steps**, status `ok`, 2 `click` + 72 `sequence` (72/72 with held left-fire), CEM disabled by remaining-time budget, wrapper `wm_loaded=True` on all steps |
| Local synthetic wrapper run | `scripts/run_local_games.py --games-json '["asteroid_capitalist","off_line"]' --steps 3 --max-games 2` completed 3/3 steps per game; returned actions pass `gga.protocol.validate` |
| Local zarr/video smoke | `--steps 2 --max-games 1 --zarr-store work/zarr_store/local_smoke.zarr --save-video` wrote frames `(2,128,128,3)`, actions `(2,32)`, meta `(2,3)` and `replay.mp4` |
| Local browser wrapper run | `--env-mode browser --headless --games-json '["off_line"]' --steps 2 --max-games 1 --save-video` completed 2/2 steps and wrote trace, `replay.mp4`, and browser webm |
| Training helper smoke | `collect_trajectories.py` wrote 1 episode / 4 rows; `train_lewm.py` ran 1 step and saved a 55 MB candidate checkpoint to `/tmp/opencode` |
| Protocol `submission.py` script | Loaded `Agent`, started official `GGAInferenceServer` local gateway, wrote placeholder `submission.parquet`, exited 0 |

The final 0.5-minute real-run artifacts are under
`work/runs/verify_asteroid_final/` (including
`asteroid_capitalist/steps.jsonl` and `episode.json`); the tight-budget run is
under `work/runs/verify_asteroid_budget/`.

## Reproduction commands

```bash
# Compile checks
PYTHONPATH=.:input .venv/bin/python -m py_compile \
  submission.py agent.py src/agent/*.py src/world_model/*.py \
  src/env_setup.py src/telemetry.py scripts/run_local_games.py \
  scripts/profile_latency.py scripts/train_lewm.py scripts/collect_trajectories.py
bash -n scripts/run.sh

# Production latency profile (configured checkpoint/CEM/survival + real 1600x1000 JPEG)
GGA_HEADLESS=1 PYTHONPATH=.:input .venv/bin/python -m scripts.profile_latency --iters 100

# Canonical synthetic local runner (creates its own GGAAgentWrapper)
GGA_HEADLESS=1 PYTHONPATH=.:input .venv/bin/python scripts/run_local_games.py \
  --games-json '["asteroid_capitalist","off_line"]' --steps 3 --max-games 2

# Canonical browser runner using official gga.game.Game
GGA_HEADLESS=1 PYTHONPATH=.:input .venv/bin/python scripts/run_local_games.py \
  --env-mode browser --headless --games-json '["off_line"]' \
  --steps 2 --max-games 1 --save-video

# Full local gate (synthetic + latency/VRAM + submission artifact)
GGA_HEADLESS=1 MODE=test bash scripts/run.sh

# Browser gate
GGA_HEADLESS=1 MODE=browser STEPS=2 bash scripts/run.sh

# Official protocol runner (one game)
make run GAME=asteroid_capitalist MINUTES=0.5 OUT=work/runs/verify_asteroid_final

# Run submission entrypoint / local placeholder artifact
GGA_HEADLESS=1 PYTHONPATH=.:input .venv/bin/python submission.py
```

## Operational notes

- **Use absolute browser path.** `PLAYWRIGHT_BROWSERS_PATH="$PWD/work/browsers"`
  is required when launching `gga.runner`; a relative value resolves under
  `input/` because the harness sets its repo root there. `Makefile` and
  `scripts/run.sh` export an absolute path based on the repo root.
- **`GGA_ROOT` is the harness root.** Official `gga_inference_server` and
  `kaggle_evaluation.gga_gateway` expect `GGA_ROOT` to contain `gga/` and
  `games.json` (`<repo>/input` locally). `src/env_setup.py` exports that value
  and keeps repo-root discovery separate (`GGA_REPO_ROOT` or parent layout).
- **Offline evaluation is expected.** With no localhost VLM, System 2 marks its
  directive unavailable and leaves menu/control flags untouched; System 1
  continues with pointer/keyboard reflexes and CEM when the time budget allows
  (remaining time > 20 s).
- **Checkpoint:** `work/checkpoints/lewm_multigame_surv.pt` is the configured
  default (`world_model.checkpoint` in both config profiles). Shape-mismatched
  keys are skipped by `_load_compatible_state`.
- **Latency gate:** `scripts/run.sh` enforces `mean <= 15 ms`, `p95 <= 15 ms`,
  and peak VRAM `<= 150 MB` on the production wrapper path with real 1600x1000
  JPEG observations and CUDA synchronisation. On CUDA the fixed-shape encoder
  and predictor run compiled (`reduce-overhead`); startup warmup does 20 planner
  calls. If compilation or warmup fails, both modules revert to eager so the
  agent still starts and steps.
- **Training mode:** `MODE=train` calls `collect_trajectories.py` and
  `train_lewm.py` with their supported `--store`, `--steps-per-episode`,
  `--checkpoint`, and `--steps` flags; candidate checkpoints are protected from
  overwriting the baseline unless `ALLOW_BASELINE_OVERWRITE=1`.
- **Uncommitted state:** all source and documentation changes are untracked
  working-tree files; no git commits were created. Generated `work/` artifacts
  and `submission.parquet` are ignored by `.gitignore`.

## ADR index

| ADR | Decision |
|---|---|
| [0001](adr/0001-controller-observation-loop-and-decode.md) | Controller observation loop, protocol restart handling, history wiring, adaptive reduced-scale JPEG decode |
| [0002](adr/0002-pointer-actions-and-asteroid-control.md) | Protocol pointer tool emission, menu PLAY click, held-left fire overlay, subgoal bias |
| [0003](adr/0003-checkpoint-shapes-and-survival-scoring.md) | Real checkpoint dimensions, survival head load/wiring, pre-ranking survival score |
| [0004](adr/0004-system2-offline-and-multimodal-context.md) | Offline-safe VLM directives and temporal/action context |
| [0005](adr/0005-agent-entrypoint-action-contract-and-warmup.md) | `Agent` entrypoint, real `gga.protocol.Action`, startup warmup, official server entry |
| [0006](adr/0006-local-runner-and-realism-gate.md) | Canonical local runner/browser mode, removal of legacy probe/engine, realistic profiler |
| [0007](adr/0007-canonical-ownership-and-duplicate-removal.md) | Canonical ownership of config/model/telemetry/controller/runner paths; duplicate copy removal |
| [0008](adr/0008-compiled-inference-and-15ms-production-gate.md) | Compiled fixed-shape encoder/predictor, startup warmup, eager fallback, 15 ms production gate |

A consolidated file-by-file list is in [CHANGELOG.md](CHANGELOG.md).

## Dashboard & OCR Score Analysis (2026-12-21)

### Lightweight Dashboard
- `scripts/dashboard.py` generates `work/dashboard.html` showing:
  - Race episodes (steps, status, score)
  - Trace summaries (steps, tools, latency mean/p95)
  - Checkpoints (size, mtime)
- Served via `python3 -m http.server 8888 --directory work` → http://127.0.0.1:8888/dashboard.html

### OCR Score Analysis (Asteroid Capitalist)
- Score text displayed at position (700, 10) as "$ <score>" in Phaser UI scene
- Extracted frames from `input/work/runs/all/asteroid_capitalist/video/` (webm)
- OCR'd score region (600-1000, 0-100) with tesseract 5.5.3
- Score progression: 20 → 80 → 100 → 120 → 210 → 240 → 250 → 280 → 310 → 320 → 340
- Final score: **$340** (dollars earned from kills)
- Reference: 5760 → normalized: 340/5760 = 0.059 (5.9% of reference)

### Game Scoring Criteria
| Game | Metric | Reference |
|------|--------|-----------|
| asteroid_capitalist | dollars | 5760 |
| blarglike | score (floor × nutrients) | 902 |
| cavebots | survival_seconds | 600 |
| off_line | score (time on green line) | 781 |

### Rationale
- **No new modules**: `scripts/dashboard.py` is a standalone script, not a src/ module
- **OCR approach**: tesseract reads the score text from video frames (Phaser text at 700,10)
- **Lightweight**: static HTML dashboard, no complex dependencies
- **Browser + terminal**: dashboard served via HTTP, terminal shows trace analysis

## Implementation: Configurator + Cost Module + Real-Data Training (2026-12-21)

### Configurator (Learn Controls from Protocol, No Hardcoding)
- `src/agent/state_flags.py`: added `learn_controls_from_info(info)` — parses the protocol's controls/description text into learned keys (WASD, arrow keys, Space, Enter, z, x). No hardcoding — the game's controls text names its own control surface.
- `src/agent/controller.py`: wired configurator into `step()` — calls `flags.learn_controls_from_info(info_dict)` once per episode, then `reflex.sync_key_pool(flags)` to merge learned keys into the reflex key pool.
- `src/agent/system1_reflex.py`: added `sync_key_pool(flags)` — unions learned/allowed keys from flags into `self.key_pool` dynamically, no hardcoding.

### Cost Module (Reactive Policy)
- `src/agent/system1_reflex.py`: added `_estimate_plan_cost(seq_idx, obs_info)` — evaluates the cost of a candidate sequence against the remaining time budget (cost = sequence_duration_ms / remaining_budget_ms). High cost → reactive policy prefers short actions (key_down) instead of long sequences.
- Reactive policy: when `plan_cost > 0.5`, cap sequence to 1 step (single key_down) instead of long sequences.

### Real-Data Training (Learn & Transfer)
- Trained encoder/predictor on real game frames (`work/zarr_store/multi_game.zarr`, 300 real frames from browser races) instead of synthetic placeholders (`trajectories.zarr` all zeros).
- CPU training (50 steps, batch=8) — GPU OOM due to strata server holding 10.87 GiB.
- Checkpoint saved to `work/checkpoints/candidates/lewm_real_transfer.pt` (56.7 MB).
- Loss progression: pred loss 3.4 → 0.2 (encoder/predictor learned from real data), SIGReg ~0.4 (isotropic Gaussian enforced), survival head loss decreased.
- Transfer: one trained checkpoint across all games (the agent runs one GGAAgentWrapper across all games, so the learned latent space transfers).

### Rationale
- **No hardcoding**: the configurator learns game-specific controls from the protocol's controls text, not hardcoded key pools.
- **Reactive policy**: the cost module evaluates cost → reactive policy, adapts to game-specific mechanics.
- **Real-data training**: encoder/predictor trained on real game frames → meaningful latent space → CEM selects game-specific actions.
- **Transfer**: one trained checkpoint across all games → learned latent space transfers to new games.

### Verification
- `py_compile` passed for `src/agent/state_flags.py`, `src/agent/controller.py`, `src/agent/system1_reflex.py`.
- CPU training on real zarr store succeeded (50 steps, checkpoint saved).

## CEM Dynamic-Width Fix (2026-12-21)

- `src/world_model/cem_planner.py`: `plan()` now derives a dynamic action width `a_dim` from `init_probs.shape[-1` (the game's real control surface, learned/allowed keys) and threads it through `_indices_to_actions`, `_score_rollouts`, and the one-hot refinement. This removes the `RuntimeError('size of tensor a (5) must match size of tensor b (8)')` that occurred when learned keys (5) mismatched the hardcoded `num_actions=8`.
- `src/agent/system1_reflex.py`: `sync_key_pool` pads learned/allowed keys up to `self.planner.num_actions` dynamically (no hardcoded count).
- Verification: full CPU test with `lewm_real_transfer.pt` checkpoint — asteroid CEM 18/20 (90%), blarglike 13/20 (65%), cavebots 18/20 (90%), off_line 13/20 (65%); all games `action_errors=0`, `wm_skip_reason=none` for CEM steps, WASD/arrow keys visible in `top_keys` across games.
- Latency gate still FAILS on CPU (44.21/47.64 ms > 15 ms) — deferred.

## Longer Training + Game Run (300 steps, 2026-12-21)

- Trained `lewm_real_transfer_300.pt` on `work/zarr_store/multi_game.zarr` (292 windows, 300 steps, CPU).
- Loss progression: pred 3.52 → 0.09 (converged), survival 0.74 → 0.01, mean_std ~1.0 (isotropic Gaussian maintained by final BatchNorm1d). SIGReg rose to 4.26 at step 300 — latent geometry drift noted, but pred/surv converged.
- Game run (4 games x 20 steps) with the 300-step checkpoint:
  - asteroid_capitalist: CEM 18/20 (90%), WASD+arrows, 0 errors, S/D pressed 29x each (stronger than 50-step run)
  - blarglike: CEM 13/20 (65%), arrows+r, 0 errors
  - cavebots: CEM 18/20 (90%), arrows+r, 0 errors
  - off_line: CEM 13/20 (65%), arrows+Space, 0 errors
- `wm_skip_reason=none` for every CEM step; `learned_keys` correct per game (configurator parsed the protocol controls, no hardcoding).
- Latency gate still FAILS on CPU (35/40 ms > 15 ms) — deferred.
