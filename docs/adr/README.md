# Architecture Decision Records

All ADRs are **Accepted** as of 2026-12-21. They document fixes and
consolidation made within the existing module architecture (architectural gap
count remains 0).

| ADR | Status | Decision |
|---|---|---|
| [0001](0001-controller-observation-loop-and-decode.md) | Accepted | Controller observation loop, protocol restart handling, history wiring, adaptive reduced-scale JPEG decode |
| [0002](0002-pointer-actions-and-asteroid-control.md) | Accepted | Protocol pointer tools, menu PLAY click target, held-left fire sequences, subgoal bias |
| [0003](0003-checkpoint-shapes-and-survival-scoring.md) | Accepted | Real checkpoint dimensions, survival head load/wiring, pre-ranking survival score |
| [0004](0004-system2-offline-and-multimodal-context.md) | Accepted | Offline-safe System 2 directives and multimodal temporal context |
| [0005](0005-agent-entrypoint-action-contract-and-warmup.md) | Accepted | `Agent` entrypoint, real `gga.protocol.Action`, startup warmup, official server entry |
| [0006](0006-local-runner-and-realism-gate.md) | Accepted | Canonical wrapper runner, official `gga.game.Game` browser mode, production profiler |
| [0007](0007-canonical-ownership-and-duplicate-removal.md) | Accepted | Canonical ownership of config/model/telemetry/controller/runner paths; duplicate copy removal; `GGA_ROOT` semantics |
| [0008](0008-compiled-inference-and-15ms-production-gate.md) | Accepted | Compiled fixed-shape encoder/predictor, startup warmup, eager fallback, restored 15 ms production gate |
