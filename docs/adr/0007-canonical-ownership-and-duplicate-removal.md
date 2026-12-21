# ADR 0007: Canonical ownership and removal of duplicate implementations

- **Status:** Accepted
- **Date:** 2026-12-21
- **Files:** `submission.py`, `agent.py`, `src/world_model/predictor.py`,
  `src/telemetry.py`, `src/agent/controller.py`, `src/agent/system1_reflex.py`,
  `src/agent/state_flags.py`, `src/env_setup.py`,
  `scripts/run_local_games.py`, `scripts/profile_latency.py`,
  `scripts/run.sh`, `scripts/train_lewm.py`, `scripts/collect_trajectories.py`,
  `configs/local_12gb.yaml`, `configs/kaggle_96gb.yaml`, `Makefile`
- **Related:** ADR 0001, ADR 0003, ADR 0005, ADR 0006

## Context

After the initial gap fixes, a full-project audit found several parallel copies
of the same logic and stale plumbing that had been added without matching the
existing architecture:

- `SurvivalValueHead` existed both in `src/world_model/predictor.py` and in
  `submission.py` (and training code rebuilt its own copy).
- `PixelDeltaTracker` existed both in `src/telemetry.py` and inside the
  controller, so the controller and logger could report different deltas.
- Episode restart detection and subgoal seeding were implemented in both
  `DualSpeedController` and `GGAAgentWrapper` (the wrapper duplicated
  `_sync_episode`/viewport inference), and the two rules disagreed.
- `scripts/run_local_games.py` rebuilt its own world model/checkpoint stack,
  used a legacy browser/input engine and legacy tool aliases, and defaulted to
  an auto-start probe that bypassed the controller.
- `scripts/profile_latency.py` rebuilt a parallel synthetic stack instead of
  measuring `GGAAgentWrapper`.
- The two configs contained a duplicate `planning:` block alongside the CEM
  keys under `world_model.*`.
- `scripts/run.sh` probed script `--help` output for training flags
  (`run_with_flags`) and could silently skip arguments; `MODE=train` did not
  call the real CLI flags.
- `GGA_ROOT` was treated as the workspace root in one place and as the harness
  root in another; the official kit defines it as the harness root (the
  directory containing `gga/` and `games.json`).
- System 1 and the CEM planner called `.eval()` on the encoder/predictor every
  step even when already in evaluation mode.

## Decision

Consolidate each concern onto one owner inside the existing modules:

| Concern | Canonical owner | What was removed / changed |
|---|---|---|
| Config loading, checkpoint resolution, world-model build/load/warmup/compile, `GGAAgentWrapper`, `Agent`, `main()` | `submission.py` | World-model rebuilds in the runner/profiler; local `AgentAction` alias; duplicate wrapper sync/viewport code |
| `SurvivalValueHead` | `src/world_model/predictor.py` | Second definition in `submission.py`; training now imports the same class |
| Pixel-delta tracking | `src/telemetry.py` (`PixelDeltaTracker`) | Controller-local duplicate class; controller owns one tracker and passes `pixel_delta` into `TelemetryLogger.log_step(...)`, which only computes its own when none is supplied |
| Episode restart detection and subgoal seeding | `DualSpeedController` | Wrapper `_sync_episode`/`_apply_tool_viewport` duplicates; controller also seeds the subgoal once from `info.description` |
| Episode restart rule | `DualSpeedController._check_episode_restart` | Protocol rule: reset when `elapsed_s < last_elapsed_s`, or `elapsed_s == last_elapsed_s` with an empty `last_action`; dropped `reload`/`relaunch`; published `game_id`/`title` change |
| Viewport resolution | `System1Reflex` / controller observation info | Wrapper-side viewport patching; prefers `obs.info.width/height`, falls back to frame shape or 1600x1000 |
| Local synthetic/browser harness | `scripts/run_local_games.py` using `GGAAgentWrapper`; browser mode uses official `gga.game.Game` | Legacy hand-rolled browser/input engine, auto-start probe, legacy tool aliases, `--load-wm`/`--game-url` plumbing |
| Production latency profiler | `scripts/profile_latency.py` using `GGAAgentWrapper` | Parallel synthetic model stack; duplicate inner `import os`; warmup default raised to 20 |
| Config schema | `configs/local_12gb.yaml`, `configs/kaggle_96gb.yaml` | Duplicate `planning:` block; CEM fields live only under `world_model.*`; both files share the schema and compile options |
| Environment path semantics | `src/env_setup.py` | Overloading `GGA_ROOT` as workspace root; `GGA_ROOT` now means the harness root (`<repo>/input`), repo discovery uses `GGA_REPO_ROOT` or the module's parent layout |
| Training/eval helper flags | `scripts/collect_trajectories.py`, `scripts/train_lewm.py`, `scripts/run.sh` | `run_with_flags` help-text probing; `run.sh MODE=train` now calls `--store`, `--steps-per-episode`, `--checkpoint`, `--steps`; added `TRAIN_STEPS` alongside `COLLECT_STEPS` |
| Makefile paths | `Makefile` | Wrong `GGA_ROOT` export; agent target is now root `agent.py`; `PYTHONPATH` is `repo:input`; `PLAYWRIGHT_BROWSERS_PATH` is absolute |

Additional cleanups:

- System 1 and `LatentCEMPlanner.plan` call `.eval()` only when
  `.training` is true.
- `GGAAgentWrapper.step()` returns the real `gga.protocol.Action`; no
  duck-typed action dataclass or backwards-compatible alias remains.
- `scripts/run.sh` restored the latency gate to **15 ms mean/p95** and
  **≤150 MB VRAM** (the earlier 25 ms relaxation was a regression from the
  realistic profile work).
- `scripts/train_lewm.py` docstring structure was fixed while keeping its
  actual CLI flags.

## Consequences

- There is one implementation per concern; changes to config/model/telemetry/
  episode/runner behavior have one place to go.
- Local runner, profiler, `run.sh`, and the official `gga.runner` all exercise
  the same `GGAAgentWrapper` production path.
- No new module, service, or architectural component was introduced; the
  existing module count and boundaries are unchanged (architectural gaps
  remain 0).
- `GGA_ROOT` matches the official kit contract; workspace-local tooling uses
  `GGA_REPO_ROOT` / layout discovery.
- Removed legacy paths are no longer accepted by the local scripts; any old
  ad-hoc invocation using `--load-wm`, `--game-url`, or legacy aliases must use
  the current CLI.

## Verification

- `py_compile` passes across `submission.py`, `agent.py`, `src/`, and
  `scripts/`; `bash -n scripts/run.sh` passes.
- `submission.py` script loaded `Agent`, started the official
  `GGAInferenceServer` local gateway, wrote placeholder `submission.parquet`,
  and exited 0.
- `scripts/run_local_games.py` synthetic 2-game run (3 steps each), zarr/video
  smoke (`(2,128,128,3)`, `(2,32)`, `(2,3)`), and official `Game` browser run
  completed successfully.
- `scripts/run.sh MODE=test` and `MODE=browser` passed; `MODE=train` helper CLIs
  were smoke-tested independently (`collect_trajectories.py` wrote 1 episode /
  4 rows; `train_lewm.py` ran 1 step and saved a candidate checkpoint).
- Official `gga.runner` 0.5-minute Asteroid Capitalist run: 149 steps, status
  `ok`, 47 CEM steps, empty error log.
