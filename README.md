# Generalist Gaming Agent — local workspace

Local development workspace for the Kaggle
[Generalist Gaming Agent](https://www.kaggle.com/competitions/generalist-gaming-agent)
competition. The agent runs a dual-speed design: LeWorldModel latent dynamics +
CEM (fast, System 1 reflex) plus an asynchronous VLM planner (slow, System 2).

The competition kit is mirrored read-only in `input/`. The canonical
implementation lives in `src/` and `submission.py`; root `agent.py` is the
submission entrypoint shim. Gap fixes, canonical ownership, decisions, and
verification evidence are recorded in [`docs/README.md`](docs/README.md) and
[`docs/adr/`](docs/adr/). The module architecture is unchanged (architectural
gaps remain 0).

## Layout

```text
generalist-gaming-agent/
├── input/                     # read-only competition kit (mirrors /kaggle/input)
│   ├── assets/                # 4 sample browser games
│   ├── gga/                   # competition harness (runner, protocol, game)
│   ├── kaggle_evaluation/     # official gateway + GGAInferenceServer
│   ├── kit/                   # offline wheels/, browsers/, debs/
│   ├── submission/            # reference agent template
│   ├── games.json             # game registry + scoring rules
│   └── assets.sha256
│
├── configs/
│   ├── local_12gb.yaml        # RTX 3060 (12 GB) + 64 GB RAM profile
│   └── kaggle_96gb.yaml       # RTX Pro 6000 (96 GB) offline profile
│
├── docs/                      # change record + ADRs + changelog
│   ├── README.md
│   ├── CHANGELOG.md
│   └── adr/
│
├── src/
│   ├── env_setup.py           # Step 1: paths, sys.path, browsers, headless env
│   ├── telemetry.py           # Step 2: trace.jsonl + replay.mp4 + PixelDeltaTracker
│   ├── data_engine/           # ring buffer, async Zarr v3 writer, sampler
│   ├── world_model/           # LeWM encoder/predictor/losses/survival head/CEM planner
│   └── agent/                 # state flags, System 1, System 2, DualSpeedController
│
├── scripts/
│   ├── setup_local.sh         # working local environment setup
│   ├── run_local_games.py     # canonical wrapper runner (synthetic + official browser)
│   ├── profile_latency.py     # production-path latency/VRAM profiler
│   ├── analyze_trace.py       # trace summarizer
│   ├── collect_trajectories.py
│   ├── train_lewm.py
│   └── run.sh                 # test/browser/train/promote gates
│
├── work/                      # writable runtime (git-ignored)
│   ├── browsers/              # copy of input/kit/browsers with +x
│   ├── checkpoints/           # trained LeWM checkpoints (lewm_multigame_surv.pt)
│   ├── zarr_store/
│   ├── traces/
│   └── runs/                  # local gga.runner artifacts
│
├── agent.py                   # root submission entrypoint shim (Agent)
├── submission.py              # canonical config/model/wrapper/Agent + official server main
├── Makefile
└── requirements.txt           # full dependency list
```

## Requirements

- Linux, Python 3.13 (`uv`-managed; the Kaggle harness requires ≥3.13)
- [uv](https://docs.astral.sh/uv/)
- No sudo: the bundled Chromium runs headless on the system Mesa stack

The handoff mentions Python 3.11, but this kit and the current `.venv` are
3.13; keep 3.13 unless the Kaggle image changes.

## Setup

```bash
./scripts/setup_local.sh
```

Equivalent steps:

```bash
uv sync                                   # harness deps (fastapi, uvicorn, playwright, pillow)
cp -a input/kit/browsers/. work/browsers/ # writable browser tree (once)
chmod +x work/browsers/chromium-1223/chrome-linux64/{chrome,chrome-wrapper,chrome_crashpad_handler,chrome_sandbox}
chmod +x work/browsers/chromium_headless_shell-1223/chrome-headless-shell-linux64/chrome-headless-shell
chmod +x work/browsers/ffmpeg-1011/ffmpeg-linux
PYTHONPATH=input .venv/bin/python -m gga.assets verify
```

Training stack (torch/timm/zarr/opencv) is optional:

```bash
uv sync --extra train
```

## Run the agent

`submission.py` is the canonical owner of config loading, checkpoint resolution,
world-model build/load/warmup/compile, `GGAAgentWrapper`, and `Agent`. Root
`agent.py` re-exports `Agent` for the harness. `submission.main()` starts the
official `GGAInferenceServer`.

```bash
# Official protocol runner, one game (root submission entrypoint)
make run GAME=asteroid_capitalist MINUTES=0.5 OUT=work/runs/verify_asteroid_final

# All four public games
make run-all MINUTES=1

# Canonical synthetic local runner (protocol Observation + GGAAgentWrapper)
GGA_HEADLESS=1 PYTHONPATH=.:input .venv/bin/python scripts/run_local_games.py \
  --games-json '["asteroid_capitalist","off_line"]' --steps 3 --max-games 2

# Canonical browser runner using official gga.game.Game
GGA_HEADLESS=1 PYTHONPATH=.:input .venv/bin/python scripts/run_local_games.py \
  --env-mode browser --headless --games-json '["off_line"]' \
  --steps 2 --max-games 1 --save-video

# Production latency profile (configured checkpoint/CEM/survival + real JPEG)
GGA_HEADLESS=1 PYTHONPATH=.:input .venv/bin/python -m scripts.profile_latency --iters 100

# Full local gate (canonical runner + 15 ms/150 MB gate + submission artifact)
GGA_HEADLESS=1 MODE=test bash scripts/run.sh

# Browser gate
GGA_HEADLESS=1 MODE=browser STEPS=2 bash scripts/run.sh

# Submission entrypoint / local placeholder artifact
GGA_HEADLESS=1 PYTHONPATH=.:input .venv/bin/python submission.py
```

Notes:

- `input/gga` resolves its repository root to `input/`, so pass `--out` under
  `work/` when invoking `gga.runner` directly.
- `PLAYWRIGHT_BROWSERS_PATH` must be absolute (`$PWD/work/browsers`) for direct
  runner invocations; `Makefile` and `scripts/run.sh` export the absolute path.
- Latency gate: mean ≤15.0 ms, p95 ≤15.0 ms, peak VRAM ≤150.0 MB. On CUDA the
  fixed-shape encoder and predictor compile with `torch.compile(mode=
  "reduce-overhead")` and warm up during startup (~3 s); compile/warmup
  failures fall back to eager. Measured on the local RTX 3060: ~10.6 ms mean /
  ~10.9 ms p95, 63.3 MB post-warmup peak VRAM.
- Official runner checks: `--minutes 0.5` exercises CEM (the 0.25-minute smoke
  leaves ≤20 s remaining, so `time_budget_tight` disables CEM by design).
- Training helpers use real CLI flags: `scripts/collect_trajectories.py
  --store ... --steps-per-episode ...`, `scripts/train_lewm.py --store ...
  --checkpoint ... --steps ...`; `bash scripts/run.sh MODE=train` wires these
  and protects the baseline checkpoint unless `ALLOW_BASELINE_OVERWRITE=1`.

Local scores are `null`: the participant dataset ships the game builds but not
the score readers. Runs validate the loop, timing, and gameplay; the official
gateway on Kaggle computes normalized scores.

## Public games

| id | title | genre | viewport | minutes | metric | reference |
|---|---|---|---|---|---|---|
| `asteroid_capitalist` | Asteroid Capitalist | Action | 1600x1000 | 10 | dollars | 5760 |
| `blarglike` | Blarglike: Ascend. Detonate. Bloom. | Adventure | 1600x1000 | 10 | score | 902 |
| `cavebots` | Cavebots | Strategy | 1600x900 | 10 | survival_seconds | 600 |
| `off_line` | Off Line | Racing | 640x640 | 10 | score | 781 |

Full descriptions and controls live in `input/games.json`.

## Change documentation

Recent gap fixes, canonical ownership, architectural decisions, and verification
results live in [`docs/README.md`](docs/README.md), with one ADR per decision
under [`docs/adr/`](docs/adr/) and a file-by-file list in
[`docs/CHANGELOG.md`](docs/CHANGELOG.md). All changes are uncommitted
working-tree changes; the repository has no commits.

## Troubleshooting

- `EACCES ... chrome-headless-shell`: rerun `./scripts/setup_local.sh` to
  restore executable bits.
- `RuntimeError: xvfb-run is required`: export `GGA_HEADLESS=1`; Xvfb is not
  installed on this host and sudo is not available.
- `unknown agent 'random'`: the participant dataset ships no `agents/`
  directory; pass a path, or use the default root `agent.py`.
- `cavebots` can render below 1x real time on software GL; the runner accounts
  for it, but close heavy apps for cleaner timing.
- Offline VLM: with no localhost VLM server, System 2 marks its directive
  unavailable and leaves menu/control flags untouched; System 1 continues with
  pointer/keyboard reflexes and CEM when the time budget allows.
- `GGA_ROOT`: per the official kit this is the harness root (contains `gga/`
  and `games.json`, i.e. `<repo>/input` locally). Repo-root discovery uses
  `GGA_REPO_ROOT` or the source layout; do not point `GGA_ROOT` at the repo
  root.
