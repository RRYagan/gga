# ADR 0005: `Agent` entrypoint, real `gga.protocol.Action` return, and startup warmup

- **Status:** Accepted
- **Date:** 2026-12-21
- **Files:** `submission.py`, `agent.py`
- **Related:** ADR 0001, ADR 0007, ADR 0008

## Context

The real harness loads an agent file and calls `agent.step(obs, tools)` in its
agent worker. The worker's `_action_reply` checks

```python
isinstance(action, gga.protocol.Action)
```

and rejects anything else with `UnusableReply: step() returned AgentAction, not
an Action`.

The previous submission wrapper:

- returned a local `AgentAction` dataclass, so the real runner failed all 149
  steps in the first end-to-end verification attempt;
- did not expose the expected `Agent` class at the root `agent.py` entrypoint;
- duplicated episode synchronization (`_sync_episode`) and viewport inference
  (`_apply_tool_viewport`) that the controller/System 1 already need to own,
  with restart rules that disagreed with the protocol reference; and
- incurred about **1.14 s** on the first live CEM step due to cold CUDA
  initialisation.

## Decision

1. **Return the real protocol Action type.**
   `GGAAgentWrapper.step` returns `gga.protocol.Action(tool=..., params=...,
   meta=...)`. The local `AgentAction` alias/dataclass was removed entirely.
   Filter the action against the harness-provided tool names, falling back to
   `skip` if needed. `step()` never raises out to the harness.
2. **Expose the competition entrypoint and official server.**
   `Agent(GGAAgentWrapper)` is defined in `submission.py`, and root `agent.py`
   re-exports `Agent` and `GGAAgentWrapper`. `submission.main()` starts the
   official `kaggle_evaluation.gga.gga_inference_server.GGAInferenceServer`
   (pointing its submission directory at the repo root when the Kaggle default
   is absent).
3. **Let the controller own episode synchronization and viewport handling.**
   The wrapper has no `_sync_episode`/`_apply_tool_viewport`; it delegates to
   `DualSpeedController`, which resets on the protocol rule (`elapsed_s <
   last_elapsed_s`, equal elapsed with an empty `last_action`, dropped
   `reload`/`relaunch`, or a published `game_id`/`title` change). System 1
   resolves the viewport from `obs.info.width/height`, frame shape, or
   1600x1000.
4. **Warm up the world model during startup.**
   `_warmup_world_model` is guarded by `loaded_wm`. It runs a zero uint8 frame
   through the encoder (cloning the output), calls `LatentCEMPlanner.plan`
   20 times under `torch.no_grad()`, and synchronises CUDA. When CUDA
   compilation is active it compiles and warms the encoder and predictor; if
   compilation or warmup fails, both modules revert to their eager `_orig_mod`
   originals and are warmed again (ADR 0008). Exceptions are swallowed so a
   missing optional model never blocks startup.
5. **Resolve configs/checkpoints across local and Kaggle layouts.**
   `load_config` respects `GGA_CONFIG`, chooses `configs/kaggle_96gb.yaml` on
   Kaggle and `configs/local_12gb.yaml` locally, and `_resolve_checkpoint_path`
   checks `GGA_LEWM_CHECKPOINT`, config, repo-root relative paths, and
   `/kaggle/working` candidates.

## Consequences

- Real `gga.runner` accepts every action; the `UnusableReply` failure is gone.
- Startup takes **~3.0–3.1 s** including `torch.compile` and 20 warmup planner
  calls (both modules `OptimizedModule`); the eager fallback builds in
  **~0.65–0.70 s**, and live CEM steps are no longer cold.
- Episode sync and viewport handling exist once, in the controller/System 1,
  and the wrapper remains a thin harness adapter.
- Returning a real `Action` is a hard protocol invariant; changing the
  wrapper's return type would immediately break the official worker.

## Verification

- Protocol loop: `agent.step(obs, tools)` returned a real `Action`; `click
  {x:800,y:674}` was emitted with missing viewport filled to 1600x1000.
- Real `gga.runner` runs: 149 steps (0.5 min) and 74 steps (0.25 min),
  status `ok`, zero rejected replies, agent log empty.
- Startup check: wrapper build **3.10 s** with encoder/predictor both
  `OptimizedModule`; compile-raising and runtime-failure tests both reverted to
  eager and built in **0.65 s / 0.70 s** with `loaded_wm=True`.
- Production profiler after warmup: mean **10.57–10.58 ms**, p95
  **10.82–10.93 ms**, peak VRAM **63.3 MB** (ADR 0008).
