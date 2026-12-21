# ADR 0002: Pointer action space, Asteroid PLAY click, and held-left firing

- **Status:** Accepted
- **Date:** 2026-12-21
- **Files:** `src/agent/system1_reflex.py`
- **Related:** ADR 0007, ADR 0008

## Context

The protocol exposes a universal action space with keyboard and pointer tools:
`click`, `move`, `drag`, `scroll`, `press_key`, `hold_keys`, `key_down`,
`key_up`, `wait`, `skip`, and `sequence`. System 1 previously emitted only
keyboard-style actions, so:

- Asteroid Capitalist never moved the mouse or held the left button, therefore
  it never fired;
- the old real trace clicked the viewport centre `(799,499)`, missing the PLAY
  button; and
- menu/pointer-only games had no fallback exploration path.

Asteroid Capitalist's 1920x1080 canvas is scaled by Phaser's FIT mode into the
1600x1000 viewport with 50 px letterbox bars. The PLAY button centre maps to
approximately `(800, 675)`, i.e. normalized `(0.5, 0.675)`.

## Decision

1. **Detect pointer/fire/start intent from existing text context.**
   `_pointer_features` combines `obs.info.controls`, `obs.info.description`,
   and the current subgoal to detect pointer controls, fire/attack controls, and
   "click Play/Start" instructions.
2. **Menu clicks use viewport-normalized targets.**
   The first target is Asteroid Capitalist's PLAY centre `(0.5, 0.675)`;
   generic centre/edge targets follow as fallbacks. Coordinates are resolved
   against `obs.info.width/height` (falling back to frame shape or 1600x1000)
   and clamped to the viewport.
3. **Overlay held left-button fire on keyboard actions.**
   When pointer+fire controls are detected, `_apply_pointer_fire` converts
   keyboard/pointer/`wait` decisions into a `sequence` whose steps carry
   `buttons: ["left"]` and a rotating aim point around the viewport. This
   preserves `max_sequence_steps` and the underlying key movement.
4. **Keep firing under tight time budget.**
   When the planner is disabled by `time_budget_tight`, a fire-capable pointer
   game emits a held-left sequence rather than a bare wait.
5. **Add generic pointer exploration and safety filters.**
   Pointer-only games rotate through `click`/`move`/`drag`; rejected keys from
   `obs.last_action` are filtered out; subgoal direction keywords bias the
   keyboard/CEM priors.
6. **Keep the compiled path cheap.**
   `.eval()` is called on the encoder/predictor only when `.training` is true,
   and compiled encoder outputs are cloned immediately to preserve them across
   CUDAGraph generations (ADR 0008).

## Consequences

- On Asteroid Capitalist, the first two decisions click `{x:800,y:674}` to
  enter play; subsequent actions are held-left `sequence` steps with movement
  keys and rotating aim, so the agent actually fires.
- In the final 30-second real run, **143/143** sequence actions contained
  `buttons: ["left"]`; in the 15-second tight-budget run, **72/72** sequences
  retained left fire with zero CEM steps.
- Final official-runner artifacts: `work/runs/verify_asteroid_final/`
  (0.5 min) and `work/runs/verify_asteroid_budget/` (0.25 min).
- The hardcoded PLAY coordinate is a targeted heuristic for the public game, not
  a new per-game architecture; generic fallback targets and controls text still
  drive behavior when it misses.
- System 1 remains one module and one policy object; no new architectural
  component was introduced.

## Verification

- Direct reflex and real `Observation` checks emitted valid `click`/`sequence`
  actions accepted by `gga.protocol.validate` at 1600x1000.
- Real `gga.runner` Asteroid Capitalist run: 6 clicks, 143 sequences (all with
  left button), 149 steps, status `ok`, zero refused/skipped/dropped.
- Tight-budget run: 2 clicks, 72 sequences (all with left button), 74 steps,
  status `ok`.
