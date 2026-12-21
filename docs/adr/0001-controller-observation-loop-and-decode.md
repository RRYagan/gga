# ADR 0001: Controller observation loop, restart handling, and reduced-scale JPEG decode

- **Status:** Accepted
- **Date:** 2026-12-21
- **Files:** `src/agent/controller.py`
- **Related:** ADR 0004, ADR 0007

## Context

The real protocol supplies each observation as `gga.protocol.Observation`:

- `obs.image` is JPEG bytes (not an RGB ndarray),
- `obs.frame` is an integer episode/frame counter (not pixels),
- `obs.elapsed_s` and `obs.last_action.dropped` signal game restarts,
- `obs.history`, `obs.info`, and `obs.last_action` carry temporal and feedback
  context.

The previous controller had three concrete failures:

1. `DualSpeedController.step` could raise
   `AttributeError: ... _last_elapsed_s` because per-episode state was not
   initialised and reset consistently.
2. `_extract_frame` treated `obs.frame` (an integer) as image pixels, so real
   observations fell back to a blank/zero frame and the agent effectively
   skipped every step.
3. Episode restarts (elapsed reset or dropped `reload`/`relaunch`) were not
   robustly detected, and the restart check was duplicated.

Profiling also showed that decoding a 1600x1000 JPEG to full resolution before
resizing to the model's 128x128 input dominated the per-step budget.

## Decision

1. **Initialise and reset all state explicitly.**
   `_prev_gray`, `_step_idx`, `_z_goal`, `_last_elapsed_s`, `_recent_actions`,
   and `_subgoal_seeded` are initialised in `__init__` and reset in
   `start_episode`.
2. **Use the protocol's new-game/restart rule.**
   Restart when `elapsed_s < last_elapsed_s`, when `elapsed_s ==
   last_elapsed_s` with an empty `last_action` (the previous game ended at its
   first observation), when dropped codes include `reload`/`relaunch`, or when
   the published `game_id`/`title` changes. On restart, reset
   reflex/flags/history/step state and seed the subgoal once from
   `info.description` when present. The controller is the sole owner of this
   logic; the duplicate wrapper-side `_sync_episode` was removed (ADR 0007).
3. **Make `obs.image` the source of truth for pixels.**
   Decode JPEG/byte observations with OpenCV. Read the JPEG width/height from
   the SOF marker without decoding pixels, choose
   `IMREAD_REDUCED_COLOR_8` (min side >= 6x target), `_4` (>= 3x), `_2`
   (>= 1.5x), or `IMREAD_COLOR`, then convert BGR->RGB and resize once to
   `img_shape` (128x128x3 default). Use `obs.frame` only when it is a legacy
   ndarray/PIL image, never when it is an integer. Keep the blank-frame and
   exception-to-`skip` safety fallback.
4. **Wire observation context through the controller.**
   Pass `obs_info` to System 1, retain the last 8 recent action summaries, pass
   up to 3 history entries to System 2, and feed rejected/dropped feedback into
   `AgentStateFlags`.

## Consequences

- Real `Observation` steps are decoded and acted on instead of being treated as
  blank frames.
- Isolated JPEG extract+resize dropped from about 13.8 ms to about 8.0 ms on the
  local CUDA host, with the same 128x128x3 model input; in the instrumented
  production step, decode is ~0.5 ms/step. The full production path, including
  compiled inference, is measured in ADR 0008 (10.57–10.58 ms mean).
- Reduced-scale decode intentionally drops fine detail that cannot survive the
  128x128 resize; the selection is adaptive, so larger future `img_shape` values
  automatically decode at a higher effective resolution.
- Restart handling is single-owner in the controller (ADR 0007), preventing
  stale targets/subgoals after a reload or game change.

## Verification

- `py_compile` passes for `src/agent/controller.py`.
- A real `gga.protocol.Observation` with JPEG bytes produced `click {x:800,y:674}`
  followed by held-left `sequence` actions and passed `gga.protocol.validate`.
- Real `gga.runner` asteroid runs completed with no controller exceptions and
  empty agent logs (149 steps at 0.5 min; 74 steps at 0.25 min; final artifacts
  under `work/runs/verify_asteroid_final/` and
  `work/runs/verify_asteroid_budget/`).
