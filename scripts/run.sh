#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# GGA Full Workflow Runner & Gate Enforcer
# ==============================================================================
# Works whether placed at ./run.sh or ./scripts/run.sh.
# Enforces:
#   1. Canonical GGAAgentWrapper rollout check via scripts/run_local_games.py
#   2. Latency (<=15.0 ms mean/p95) & Peak VRAM (<=150.0 MB) gate via profile_latency
#   3. Submission check (submission.py + submission.parquet schema/row check)
#   4. Official gga.game.Game browser run (--env-mode browser + --save-video) & trace analysis
#   5. Protected candidate checkpoints & explicit MODE=promote gate before updating
#      work/checkpoints/lewm_multigame_surv.pt
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
if [[ -f "${SCRIPT_DIR}/submission.py" ]]; then
  REPO_ROOT="${SCRIPT_DIR}"
elif [[ -f "${SCRIPT_DIR}/../submission.py" ]]; then
  REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
else
  REPO_ROOT="$(pwd)"
fi
cd "${REPO_ROOT}"

export PYTHONPATH=".:input"
export PLAYWRIGHT_BROWSERS_PATH="${REPO_ROOT}/work/browsers"

MODE="${MODE:-test}" # test | browser | train | analyze | promote | all
STEPS="${STEPS:-20}"
MAX_GAMES="${MAX_GAMES:-4}"
CKPT="${CKPT:-work/checkpoints/lewm_multigame_surv.pt}"
CANDIDATE_CKPT="${CANDIDATE_CKPT:-${CKPT}}"
PROMOTE_TARGET_CKPT="${PROMOTE_TARGET_CKPT:-work/checkpoints/lewm_multigame_surv.pt}"
PROFILE_ITERS="${PROFILE_ITERS:-100}"
BROWSER_GAME="${BROWSER_GAME:-asteroid_capitalist}"
ANALYZE_TARGET="${ANALYZE_TARGET:-}"
ANALYZE_STRIDE="${ANALYZE_STRIDE:-1}"
ANALYZE_ONLY_MOVING="${ANALYZE_ONLY_MOVING:-0}"

GGA_CONFIG="${GGA_CONFIG:-}"
COLLECT_STEPS="${COLLECT_STEPS:-}"
TRAIN_STEPS="${TRAIN_STEPS:-}"
TRAIN_EPOCHS="${TRAIN_EPOCHS:-}"
# Always collect gameplay trajectories for further training: every run flushes
# into a fresh 5-column-schema Zarr store (the writer's meta is [episode_id,
# valid, pixel_delta, reward, done]); the old 3-column stores cannot accept
# appended 5-column rows, so gameplay_data.zarr is the collection target.
ZARR_STORE="${ZARR_STORE:-work/zarr_store/gameplay_data.zarr}"

EXTRACT_FRAMES="${EXTRACT_FRAMES:-0}"
FRAME_STRIDE="${FRAME_STRIDE:-1}"

# Enforced GGA gates: production wrapper path with configured world model,
# 1600x1000 JPEG observation, and CUDA sync (target from System 1/configs).
MAX_MEAN_LAT_MS="${MAX_MEAN_LAT_MS:-15.0}"
MAX_P95_LAT_MS="${MAX_P95_LAT_MS:-15.0}"
MAX_VRAM_MB="${MAX_VRAM_MB:-150.0}"
ALLOW_BASELINE_OVERWRITE="${ALLOW_BASELINE_OVERWRITE:-0}"

latest_trace() {
  local prefix="$1"
  uv run python - <<'PY' "work/traces" "${prefix}"
from pathlib import Path
import sys

root = Path(sys.argv[1])
prefix = sys.argv[2]
if not root.exists():
    sys.exit(0)
pattern = f"{prefix}*" if prefix else "*"
matches = sorted(
    [p for p in root.glob(pattern) if p.is_dir() and (p / "trace.jsonl").exists()],
    key=lambda p: p.stat().st_mtime,
)
if matches:
    print(matches[-1])
PY
}

enforce_latency_vram_gate() {
  local log_path="$1"
  uv run python - <<'PY' "${log_path}" "${MAX_MEAN_LAT_MS}" "${MAX_P95_LAT_MS}" "${MAX_VRAM_MB}"
import re, sys

log_file, max_mean, max_p95, max_vram = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
text = open(log_file, encoding="utf-8").read()

m_mean = re.search(r"mean(?:_step)?\s*[=:]\s*([0-9.]+)\s*ms", text, re.I)
m_p95 = re.search(r"p95\s*[=:]\s*([0-9.]+)\s*ms", text, re.I)
m_vram = re.search(r"(?:peak_)?vram\s*[=:]\s*([0-9.]+)\s*MB", text, re.I)

errs = []
if not m_mean and not m_p95 and not m_vram:
    errs.append("no latency/VRAM metrics parsed from profile_latency output")
if m_mean and float(m_mean.group(1)) > max_mean:
    errs.append(f"mean={m_mean.group(1)}ms > {max_mean}ms")
if m_p95 and float(m_p95.group(1)) > max_p95:
    errs.append(f"p95={m_p95.group(1)}ms > {max_p95}ms")
if m_vram and float(m_vram.group(1)) > max_vram:
    errs.append(f"vram={m_vram.group(1)}MB > {max_vram}MB")

if errs:
    print("GATE FAILED:", "; ".join(errs), file=sys.stderr)
    sys.exit(1)
print(f"Latency/VRAM gate passed (limits: mean<={max_mean}ms, p95<={max_p95}ms, vram<={max_vram}MB).")
PY
}

enforce_submission_artifact() {
  uv run python submission.py
  if [[ ! -f "submission.parquet" || ! -s "submission.parquet" ]]; then
    echo "SUBMISSION GATE FAILED: submission.parquet missing or empty." >&2
    exit 1
  fi
  uv run python - <<'PY'
import sys

try:
    import polars as pl
    df = pl.read_parquet("submission.parquet")
    cols = set(df.columns)
    rows = df.height
except Exception:
    import pandas as pd
    df = pd.read_parquet("submission.parquet")
    cols = set(df.columns)
    rows = len(df)

required = {"game_id", "score"}
if not required.issubset(cols) or rows < 1:
    print(f"SUBMISSION GATE FAILED: cols={sorted(cols)}, rows={rows}", file=sys.stderr)
    sys.exit(1)
print(f"Submission artifact verified: rows={rows}, cols={sorted(cols)}")
PY
}

run_analyze() {
  local trace_dir="$1"
  local script_path="scripts/analyze_trace.py"
  [[ -f "${script_path}" ]] || script_path="analyze_trace.py"

  if [[ ! -f "${script_path}" ]]; then
    echo "ERROR: analyze_trace.py not found (checked scripts/analyze_trace.py and analyze_trace.py)." >&2
    return 1
  fi

  local args=("${trace_dir}" "--stride" "${ANALYZE_STRIDE}")
  if [[ "${ANALYZE_ONLY_MOVING}" == "1" ]]; then
    args+=("--only-moving")
  fi
  uv run python "${script_path}" "${args[@]}"
}


run_test() {
  local ckpt_to_use="${1:-${CKPT}}"
  echo "=== 1. Canonical GGAAgentWrapper Harness (${MAX_GAMES} games x ${STEPS} steps, ckpt=${ckpt_to_use}) ==="
  local local_args=(--steps "${STEPS}" --max-games "${MAX_GAMES}")
  [[ -n "${GGA_CONFIG}" ]] && local_args+=(--config "${GGA_CONFIG}")
  [[ -n "${ckpt_to_use}" ]] && local_args+=(--checkpoint "${ckpt_to_use}")
  # Always collect: every test run flushes gameplay trajectories into the store.
  local_args+=(--zarr-store "${ZARR_STORE}")
  uv run python scripts/run_local_games.py "${local_args[@]}"

  echo "=== 2. Latency & VRAM Gate (${PROFILE_ITERS} iters) ==="
  mkdir -p work
  local profile_args=(--iters "${PROFILE_ITERS}")
  [[ -n "${GGA_CONFIG}" ]] && profile_args+=(--config "${GGA_CONFIG}")
  [[ -n "${ckpt_to_use}" ]] && profile_args+=(--checkpoint "${ckpt_to_use}")
  uv run python -m scripts.profile_latency "${profile_args[@]}" | tee work/profile_latency_last.log
  enforce_latency_vram_gate "work/profile_latency_last.log"

  echo "=== 3. Submission Check ==="
  enforce_submission_artifact

  if [[ -d "tests" ]]; then
    uv run pytest -q
  fi
}

run_extract_frames() {
  local trace_dir="$1"
  local replay_mp4="${trace_dir}/replay.mp4"
  if [[ ! -f "${replay_mp4}" ]]; then
    echo "No replay.mp4 found in ${trace_dir}; skipping frame split." >&2
    return 0
  fi

  local out_dir="${trace_dir}/frames"
  mkdir -p "${out_dir}"
  local stride="${FRAME_STRIDE}"
  [[ "${stride}" -ge 1 ]] || stride=1

  if command -v ffmpeg >/dev/null 2>&1; then
    ffmpeg -hide_banner -loglevel error -i "${replay_mp4}" \
      -vf "select=not(mod(n\\,${stride})),setpts=N/FRAME_RATE/TB" \
      -fps_mode vfr "${out_dir}/frame_%05d.png"
  else
    uv run python - <<'PY' "${replay_mp4}" "${out_dir}" "${stride}"
from pathlib import Path
import sys
import cv2

video_path, out_dir, stride = Path(sys.argv[1]), Path(sys.argv[2]), max(1, int(sys.argv[3]))
cap = cv2.VideoCapture(str(video_path))
idx = 0
saved = 0
try:
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % stride == 0:
            cv2.imwrite(str(out_dir / f"frame_{saved:05d}.png"), frame)
            saved += 1
        idx += 1
finally:
    cap.release()
print(f"Extracted {saved} frames -> {out_dir}")
PY
  fi
  echo "Frames written to ${out_dir}"
}

run_browser() {
  echo "=== 4. Official Game Browser Run (${BROWSER_GAME}) ==="
  local browser_args=(
    --env-mode browser
    --headless
    --games-json "[\"${BROWSER_GAME}\"]"
    --steps "${STEPS}"
    --max-games 1
    --save-video
  )
  [[ -n "${GGA_CONFIG}" ]] && browser_args+=(--config "${GGA_CONFIG}")
  [[ -n "${CKPT}" ]] && browser_args+=(--checkpoint "${CKPT}")
  # Always collect: every browser run flushes gameplay trajectories into the store.
  browser_args+=(--zarr-store "${ZARR_STORE}")

  uv run python scripts/run_local_games.py "${browser_args[@]}"

  local trace_dir
  trace_dir="$(latest_trace "${BROWSER_GAME}_ep0")"
  if [[ -z "${trace_dir}" ]]; then
    trace_dir="$(latest_trace "")"
  fi
  if [[ -n "${trace_dir}" ]]; then
    echo "=== 4b. Trace Analysis (${trace_dir}) ==="
    run_analyze "${trace_dir}"
    if [[ "${EXTRACT_FRAMES}" == "1" ]]; then
      echo "=== 4c. Frame Extraction (${trace_dir}) ==="
      run_extract_frames "${trace_dir}"
    fi
  fi
}

run_train() {
  echo "=== 5. Collect & Train ==="
  local store="${ZARR_STORE:-work/zarr_store/trajectories.zarr}"
  local collect_args=(--store "${store}")
  [[ -n "${COLLECT_STEPS}" ]] && collect_args+=(--steps-per-episode "${COLLECT_STEPS}")
  uv run python scripts/collect_trajectories.py "${collect_args[@]}"

  local out_ckpt="${CKPT}"
  if [[ "${out_ckpt}" == "${PROMOTE_TARGET_CKPT}" && "${ALLOW_BASELINE_OVERWRITE}" != "1" ]]; then
    mkdir -p work/checkpoints/candidates
    out_ckpt="work/checkpoints/candidates/lewm_candidate_$(date +%Y%m%d_%H%M%S).pt"
    echo "Protecting baseline ${PROMOTE_TARGET_CKPT}; writing candidate checkpoint to ${out_ckpt} (set ALLOW_BASELINE_OVERWRITE=1 to override)."
  fi

  local train_args=(--store "${store}" --checkpoint "${out_ckpt}")
  local train_steps="${TRAIN_STEPS:-${TRAIN_EPOCHS}}"
  [[ -n "${train_steps}" ]] && train_args+=(--steps "${train_steps}")
  uv run python scripts/train_lewm.py "${train_args[@]}"

  CANDIDATE_CKPT="${out_ckpt}"
}

run_promote() {
  local cand="${CANDIDATE_CKPT}"
  if [[ ! -f "${cand}" ]]; then
    echo "PROMOTE GATE FAILED: candidate checkpoint not found at ${cand}" >&2
    exit 1
  fi

  echo "=== Promotion Gate: Verifying Candidate (${cand}) ==="
  CKPT="${cand}" run_test "${cand}"

  mkdir -p "$(dirname "${PROMOTE_TARGET_CKPT}")" "work/checkpoints/backups"
  if [[ -f "${PROMOTE_TARGET_CKPT}" ]]; then
    local backup_path="work/checkpoints/backups/lewm_prev_$(date +%Y%m%d_%H%M%S).pt"
    cp -p "${PROMOTE_TARGET_CKPT}" "${backup_path}"
    echo "Backed up previous baseline checkpoint -> ${backup_path}"
  fi

  if [[ "${cand}" != "${PROMOTE_TARGET_CKPT}" ]]; then
    cp -p "${cand}" "${PROMOTE_TARGET_CKPT}"
    echo "Promoted ${cand} -> ${PROMOTE_TARGET_CKPT}"
  fi
}

run_analyze_mode() {
  local target="${ANALYZE_TARGET}"
  [[ -z "${target}" ]] && target="$(latest_trace "")"
  if [[ -z "${target}" ]]; then
    echo "No trace found in work/traces." >&2
    exit 1
  fi
  echo "=== Analyze (${target}) ==="
  run_analyze "${target}"
}

case "${MODE}" in
  test) run_test "${CKPT}" ;;
  browser) run_browser ;;
  train) run_train; run_test "${CANDIDATE_CKPT}" ;;
  promote) run_promote ;;
  analyze) run_analyze_mode ;;
  all)
    run_test "${CKPT}"
    [[ "${RUN_BROWSER:-0}" == "1" ]] && run_browser
    [[ "${RUN_TRAIN_GATE:-0}" == "1" ]] && run_train
    [[ "${RUN_ANALYZE:-0}" == "1" ]] && run_analyze_mode
    ;;
  *)
    echo "Unknown MODE=${MODE}" >&2
    exit 1
    ;;
esac