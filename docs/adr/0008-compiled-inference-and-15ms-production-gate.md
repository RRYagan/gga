# ADR 0008: Compiled fixed-shape inference and the 15 ms production latency gate

- **Status:** Accepted
- **Date:** 2026-12-21
- **Files:** `submission.py`, `src/agent/system1_reflex.py`,
  `src/world_model/cem_planner.py`, `configs/local_12gb.yaml`,
  `configs/kaggle_96gb.yaml`, `scripts/profile_latency.py`, `scripts/run.sh`
- **Related:** ADR 0005, ADR 0006, ADR 0007

## Context

The latency target is **15 ms per tick** from the project evidence:
`src/agent/system1_reflex.py` states “target <15 ms per tick” and both configs
set `hardware.reflex_target_ms: 15.0`. The realistic production path
(`GGAAgentWrapper` with the configured checkpoint, survival head, and CEM)
measured roughly 14–15 ms mean and up to ~15.6 ms p95 before compilation, and
the official runner showed CEM steps near the 15 ms edge under concurrent
browser load (reply p95 ~15.3 ms in one run). The dominant costs were the
encoder calls (frame plus reactive-goal call) and the predictor rollout loop.

An earlier change relaxed `scripts/run.sh` to 25 ms to accommodate the
realistic profile. That contradicted the project's own target and masked the
cost of the production path; the gate was restored to 15 ms.

## Decision

1. **Compile the fixed-shape encoder and predictor on CUDA.**
   Both configs set:
   ```yaml
   compile_encoder: true
   compile_predictor: true
   compile_mode: reduce-overhead
   ```
   `_build_world_model` wraps both modules with `torch.compile(module,
   mode=compile_mode)` when `device.type == "cuda"` and the option is true.
   Any compile exception falls back to eager for that module.
2. **Clone compiled encoder outputs immediately.**
   With `reduce-overhead`, both modules use CUDAGraphs; the encoder output
   would be overwritten by the next graph generation while the predictor still
   references it (`RuntimeError: accessing tensor output of CUDAGraphs ...`).
   Every encoder call site that keeps its output across calls now returns
   `.clone()`: `System1Reflex._build_reactive_goal_latent`,
   `System1Reflex.select_action`, and the startup warmup in `submission.py`.
3. **Warm both graphs during startup.**
   `_warmup_world_model` runs a zero uint8 frame through the encoder, clones
   it, calls `planner.plan(predictor, z_t)` 20 times under `torch.no_grad()`,
   and synchronises CUDA. On any warmup failure, both modules are reverted to
   their eager `_orig_mod` originals and warmed again so startup still succeeds.
4. **Avoid per-step `.eval()` overhead.**
   System 1 and `LatentCEMPlanner.plan` call `.eval()` only when `.training` is
   true.
5. **Measure the real production path with realistic inputs.**
   `scripts/profile_latency.py` constructs `GGAAgentWrapper` from the active
   config/checkpoint and steps it with real `gga.protocol.Observation` objects
   (1600x1000 JPEG bytes, protocol tools, metadata), default warmup 20
   iterations, resets peak memory after warmup, and reports mean/p95 plus
   projected 32x3000-step compute time.
6. **Gate at 15 ms and 150 MB VRAM.**
   `scripts/run.sh` enforces mean ≤15.0 ms, p95 ≤15.0 ms, and peak VRAM
   ≤150.0 MB on the profiler output.

## Consequences

- The configured production profile runs comfortably inside target:
  **10.57–10.58 ms mean / 10.82–10.93 ms p95** across three 100-iteration
  runs with **63.3 MB** peak VRAM (post-warmup), projected **~16.8 min** for
  32 games x 3000 steps.
- Startup cost rises to **~3.0–3.1 s** including `torch.compile` and warmup;
  this is well inside the 15-minute startup budget and ensures live steps are
  warm.
- Eager fallback remains functional: compile disabled measures
  `mean 14.12 ms / p95 14.35 ms`; a compile exception or runtime CUDAGraph
  failure reverts both modules to eager and builds in ~0.65–0.70 s. Fallback
  does not guarantee p95 headroom under load, so compilation is the intended
  production configuration.
- Compilation is CUDA-only and shape-specialised; CPU runs use eager. The
  cloned-output requirement must be kept at any new encoder call site.
- Peak VRAM reporting is post-warmup measured peak (memory is reset after
  warmup), not compile-time peak; the actual allocation remains well under the
  150 MB gate.
- Results are local to this host (RTX 3060 12 GiB, torch 2.15.0+cu132); the
  Kaggle host will have different absolute timing but runs the same code path.

## Verification

- `scripts/profile_latency.py --iters 100` (3 runs):
  means `10.57 / 10.58 / 10.57 ms`, p95 `10.92 / 10.82 / 10.93 ms`, peak
  VRAM `63.3 MB`; `mean_ok=True`, `p95_ok=True`.
- Wrapper build with both modules `OptimizedModule`: ~3.0–3.1 s. Compile
  raising and runtime CUDAGraph failure both fall back to eager
  (`0.65 s` / `0.70 s`) with `loaded_wm=True`.
- `GGA_HEADLESS=1 MODE=test STEPS=3 MAX_GAMES=1 PROFILE_ITERS=100 bash
  scripts/run.sh` passed the restored 15 ms gate (profiler `10.52 / 11.05 ms`,
  `63.3 MB`).
- Official `gga.runner` 0.5-minute Asteroid Capitalist run with CEM active:
  149 steps, 47 CEM steps, wrapper meta latency mean **12.98 ms** / p95
  **13.32 ms**; reply latency mean 13.68 ms / p95 14.0 ms (single scheduling
  outlier 65.8 ms). Artifacts:
  `work/runs/verify_asteroid_final/asteroid_capitalist/`.
