# ADR 0004: Offline-safe System 2 directives with temporal and action context

- **Status:** Accepted
- **Date:** 2026-12-21
- **Files:** `src/agent/system2_planner.py`, `src/agent/controller.py`
- **Related:** ADR 0001, ADR 0007

## Context

System 2 runs asynchronously against a localhost VLM endpoint. In local and
offline evaluation there may be no server (or the call may time out). Previously:

- a failed/offline call could produce a directive indistinguishable from a real
  VLM response and mutate menu/control flags;
- frame stalls could be interpreted as a menu even when an animated menu stalls;
- the prompt had only limited state, no last-action history, and no visual
  history, so the VLM could not reason about recent events or progress.

## Decision

1. **Make VLM availability explicit.**
   Add `VLMDirective.available: bool = True`. Exceptions in `_call_vlm` return
   `available=False` with a diagnostic `raw_text`. `poll_latest` applies flags
   only when the latest directive is available; unavailable results only write a
   note (`vlm-unavailable:...`) and leave menu/control/subgoal flags untouched.
2. **Do not fabricate menu state from stalls.**
   Remove implicit stall-to-menu inference; menu/gameover state comes from the
   VLM when available or from System 1's controls/reflex logic. Stalls still
   trigger System 2 requests and CEM fallback/exploration.
3. **Provide temporal/action context.**
   The controller passes the last 8 recent action summaries and up to 3 history
   `(elapsed_s, jpeg)` entries. The prompt includes title, genre, description,
   controls, elapsed time, stalled count, remaining time, current subgoal, and
   recent actions.
4. **Build a single multimodal history sheet.**
   `_build_vlm_image` places up to 3 earlier history tiles (resized to 192 px
   max side) to the left of the current frame (512 px max side), scales the
   strip to 160 px high, and JPEG-encodes it at quality 75. With no history it
   sends the current frame alone.
5. **Seed a subgoal from observation metadata.**
   When `obs.info.description` exists, the controller seeds
   `flags.current_subgoal_text` once per episode, giving the VLM and System 1 a
   starting objective even while no VLM responds.

## Consequences

- Offline behavior is stable: no fake menu verdicts or control-key changes
  from a missing server; System 1 continues with pointer/keyboard reflexes.
- When a VLM is reachable, it sees recent action history and a short visual
  history strip, improving subgoal/menu consistency.
- The background worker remains non-blocking and unchanged in structure; no new
  component or process was added.
- Without a VLM, menu state relies on controls text plus the System 1 click
  path; this is intentional until a VLM supplies a verdict.

## Verification

- `py_compile` passes for `system2_planner.py`.
- Real `gga.runner` runs were executed without a VLM server: agent logs stayed
  empty, flags were not corrupted, and all 149/74 decisions were valid actions.
- Prompt/image construction and `available=False` handling are exercised by the
  offline runner path; no separate VLM-server benchmark was run in this workspace.
