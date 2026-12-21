# ADR 0006: Canonical local runner, official browser mode, and production profiler

- **Status:** Accepted
- **Date:** 2026-12-21
- **Files:** `scripts/run_local_games.py`, `scripts/profile_latency.py`,
  `scripts/run.sh`, `scripts/analyze_trace.py`
- **Related:** ADR 0007, ADR 0008

## Context

The local harness and performance tooling had drifted from the real competition
loop and duplicated the production stack:

- `scripts/run_local_games.py` passed legacy dict/ndarray frames instead of real
  `gga.protocol.Observation` objects (JPEG bytes, elapsed time, info metadata,
  history, feedback), supported only legacy tool aliases (`mouse_move`,
  `mouse_click`), and rebuilt its own world model/checkpoint stack.
- Its automatic low-motion start probe could intercept steps and hide whether
  the controller's own actions worked; it also carried a separate hand-rolled
  browser/input engine and stale `--load-wm`/`--game-url` plumbing.
- `scripts/profile_latency.py` rebuilt a parallel synthetic world-model stack
  and measured a 128x128 ndarray, so the real 1600x1000 JPEG decode and
  configured checkpoint/CEM/survival path were not represented.
- `scripts/run.sh` gated an unrealistic synthetic profile and had drifted
  between 15 ms and 25 ms targets; its training mode probed `--help` output
  with `run_with_flags` instead of calling real flags.
- Episode sync/viewport and telemetry pixel-delta logic were duplicated across
  the runner/wrapper/controller (consolidated in ADR 0007).

## Decision

1. **Emit protocol observations in the canonical runner.**
   Synthetic mode builds `gga.protocol.Observation` objects with JPEG-encoded
   frames, `elapsed_s`, `info` fields (description/controls/remaining time/
   viewport/fps/grid_frames, plus published game metadata), `frames`, `history`,
   `held`, and `last_action` feedback. Metadata comes from `input/games.json`.
2. **Support only the universal protocol tools.**
   Actions use the protocol tool names (`click`, `move`, `drag`, `scroll`,
   `press_key`, `hold_keys`, `key_down`, `key_up`, `wait`, `skip`, `sequence`)
   and are validated with `gga.protocol.validate`. Legacy aliases were removed.
3. **Use the official browser engine.**
   `--env-mode browser` drives `gga.game.Game` (initialize/tools/
   get_observation/handle_tool/stop) in headless mode with optional
   `--save-video`, and writes traces and the browser webm. The hand-rolled
   browser/input engine, auto-start probe, and `--game-url`/`--load-wm` flags
   were removed.
4. **Reuse the production wrapper.**
   Both modes construct `submission.GGAAgentWrapper` (config, checkpoint,
   world-model dimensions, CEM, survival head, telemetry, optional ring buffer
   and Zarr writer) instead of rebuilding a parallel agent stack. The profiler
   likewise benchmarks `GGAAgentWrapper` end to end.
5. **Benchmark realistic production observations.**
   `scripts/profile_latency.py` sends real `gga.protocol.Observation` objects
   with 1600x1000 JPEG bytes and protocol tools, preferring a real frame from
   `work/runs/verify_asteroid_final/**/final.jpg` (falling back to a
   deterministic game-like frame). Default `--warmup-iters` is 20, peak CUDA
   memory is reset after warmup, and it reports mean/p95, peak VRAM, and
   projected compute for 32 games x 3000 steps. The duplicate inner `import os`
   was removed.
6. **Restore the real gate and real training flags.**
   `scripts/run.sh` enforces mean ≤15.0 ms, p95 ≤15.0 ms, and peak VRAM
   ≤150.0 MB on the production profiler, checks the submission artifact via
   `submission.py` + `submission.parquet`, runs the canonical synthetic and
   official browser paths, and offers `MODE=train` using the actual
   `collect_trajectories.py`/`train_lewm.py` CLI flags (`--store`,
   `--steps-per-episode`, `--checkpoint`, `--steps`; `TRAIN_STEPS` added).
   `run_with_flags` was removed.

## Consequences

- Local synthetic runs, browser runs, the profiler, and the official
  `gga.runner` all exercise the same wrapper/controller path; the auto-probe no
  longer masks controller behavior.
- The latency gate represents the real production path and restores the
  project's 15 ms target (ADR 0008).
- Browser runs are slower and heavier than synthetic smoke tests but use the
  real lockstep grid and observations; synthetic mode remains fast for CI/smoke.
- `PLAYWRIGHT_BROWSERS_PATH` must be absolute (`$PWD/work/browsers`) because
  `gga.runner` resolves relative paths under `input/`; `Makefile` and
  `scripts/run.sh` export an absolute path.
- Operational note: `--minutes 0.25` leaves `remaining_s <= 20`, so
  `time_budget_tight` intentionally disables CEM; use `--minutes 0.5` to
  exercise CEM in official runner checks.

## Verification

- Synthetic 2-game run (`--games-json '["asteroid_capitalist","off_line"]'
  --steps 3 --max-games 2`): 3/3 steps each, valid protocol actions.
- Zarr/video smoke (`--steps 2 --max-games 1 --zarr-store
  work/zarr_store/local_smoke.zarr --save-video`): frames `(2,128,128,3)`,
  actions `(2,32)`, meta `(2,3)`, `replay.mp4`.
- Browser wrapper run (`--env-mode browser --headless --games-json
  '["off_line"]' --steps 2 --max-games 1 --save-video`): 2/2 steps, trace,
  `replay.mp4`, browser webm.
- `GGA_HEADLESS=1 MODE=test STEPS=3 MAX_GAMES=1 PROFILE_ITERS=100 bash
  scripts/run.sh`: profiler gate passed (`mean 10.52 ms`, `p95 11.05 ms`,
  `63.3 MB`), submission artifact `rows=1`, columns `game_id,score`.
- `GGA_HEADLESS=1 MODE=browser STEPS=2 bash scripts/run.sh`: official Game
  asteroid run completed 2/2 steps, trace analysis reported 0 errors/drops.
- Official `gga.runner` runs: 149 steps at 0.5 min (47 CEM steps, 143/143
  held-left sequences) and 74 steps at 0.25 min (72/72 held-left sequences,
  CEM disabled by budget), both `status=ok`. Final artifacts:
  `work/runs/verify_asteroid_final/` and `work/runs/verify_asteroid_budget/`.
- Production profile (3 x 100 iters): mean `10.57/10.58/10.57 ms`, p95
  `10.92/10.82/10.93 ms`, peak VRAM `63.3 MB`, projected `~16.8 min` for
  32 x 3000 steps.
