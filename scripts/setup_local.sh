#!/usr/bin/env bash
# One-time local setup for the Generalist Gaming Agent competition.
#
#   ./scripts/setup_local.sh
#
# Idempotent: safe to re-run after updating the dataset or the lockfile.
set -euo pipefail
cd "$(dirname "$0")/.."

if ! command -v uv >/dev/null 2>&1; then
  echo "error: uv is required (https://docs.astral.sh/uv/getting-started/installation/)" >&2
  exit 1
fi

INPUT=input
WORK=work

echo "==> Python environment (uv sync)"
uv sync

# input/ mirrors /kaggle/input and is treated as read-only. The dataset bundles
# a pinned Playwright Chromium under input/kit/browsers; copy it to the
# writable work/ tree once and restore the executable bits the zip drops.
if [[ -d "$INPUT/kit/browsers" ]]; then
  if [[ ! -x "$WORK/browsers/chromium-1223/chrome-linux64/chrome" ]]; then
    echo "==> Copying bundled Chromium: $INPUT/kit/browsers -> $WORK/browsers"
    mkdir -p "$WORK/browsers"
    cp -a "$INPUT/kit/browsers/." "$WORK/browsers/"
  else
    echo "==> Bundled Chromium already present in $WORK/browsers"
  fi

  echo "==> Restoring executable bits on browser binaries"
  chmod +x \
    "$WORK/browsers/chromium-1223/chrome-linux64/chrome" \
    "$WORK/browsers/chromium-1223/chrome-linux64/chrome-wrapper" \
    "$WORK/browsers/chromium-1223/chrome-linux64/chrome_crashpad_handler" \
    "$WORK/browsers/chromium-1223/chrome-linux64/chrome_sandbox" \
    "$WORK/browsers/chromium_headless_shell-1223/chrome-headless-shell-linux64/chrome-headless-shell" \
    "$WORK/browsers/ffmpeg-1011/ffmpeg-linux" 2>/dev/null || true
else
  echo "==> input/kit/browsers not found; installing Playwright Chromium from the network"
  .venv/bin/python -m playwright install chromium
fi

echo "==> Verifying bundled game assets against input/assets.sha256"
PYTHONPATH="$INPUT" .venv/bin/python -m gga.assets verify

cat <<'EOF'

Setup complete.

Quick check (1 minute, one game, reference template):
  PYTHONPATH=input GGA_HEADLESS=1 PLAYWRIGHT_BROWSERS_PATH=work/browsers \
    .venv/bin/python -m gga.runner --game off_line \
      --agent input/submission/agent.py --minutes 1 --out work/runs/smoke

All four public games:
  make run-all MINUTES=1

Or: make run GAME=off_line MINUTES=1

Reminder: local scores are null — the participant dataset ships no score readers.
EOF
