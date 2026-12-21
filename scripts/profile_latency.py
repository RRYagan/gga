"""Profile the production agent step path: latency, VRAM, and time budget.

Benchmarks ``GGAAgentWrapper`` exactly as the harness drives it (configured
world model/checkpoint/CEM/survival head, real ``gga.protocol.Observation`` with
JPEG bytes and ``gga.protocol.tools()``), instead of rebuilding a parallel
synthetic stack. A real game frame from ``work/runs/**/final.jpg`` is preferred;
a deterministic game-like 1600x1000 JPEG is rendered when none exists.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np
import torch

from gga.protocol import Observation, tools as protocol_tools
from submission import GGAAgentWrapper, load_config


def _render_fallback_frame(width: int, height: int) -> np.ndarray:
    """Deterministic game-like RGB frame (gradient, star field, HUD blocks)."""
    rng = np.random.default_rng(0)
    y = np.linspace(0, 1, height, dtype=np.float32)[:, None]
    x = np.linspace(0, 1, width, dtype=np.float32)[None, :]
    frame = np.empty((height, width, 3), dtype=np.uint8)
    frame[:, :, 0] = np.clip(18 + 90 * y + 45 * x, 0, 255).astype(np.uint8)
    frame[:, :, 1] = np.clip(12 + 55 * y + 25 * (1 - x), 0, 255).astype(np.uint8)
    frame[:, :, 2] = np.clip(35 + 120 * (1 - y) + 60 * x, 0, 255).astype(np.uint8)
    for _ in range(120):
        cx, cy = int(rng.integers(0, width)), int(rng.integers(0, height))
        radius = int(rng.integers(1, 4))
        color = tuple(int(c) for c in rng.integers(120, 256, size=3))
        cv2.circle(frame, (cx, cy), radius, color, -1)
    cv2.rectangle(frame, (width // 2 - 90, height // 2 - 24), (width // 2 + 90, height // 2 + 24), (230, 210, 60), -1)
    cv2.putText(frame, "GGA", (width // 2 - 44, height // 2 + 9), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2)
    return frame


def _encode_jpeg(frame: np.ndarray, quality: int = 85) -> bytes:
    rgb = np.asarray(frame, dtype=np.uint8)
    if rgb.ndim == 2:
        rgb = np.repeat(rgb[:, :, None], 3, axis=-1)
    elif rgb.shape[-1] == 4:
        rgb = rgb[:, :, :3]
    ok, encoded = cv2.imencode(
        ".jpg",
        cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR),
        [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)],
    )
    if not ok:
        raise RuntimeError("failed to encode profiler observation frame")
    return encoded.tobytes()


def _load_real_frame(repo_root: Path, width: int, height: int) -> np.ndarray | None:
    preferred = repo_root / "work/runs/verify_asteroid_final/asteroid_capitalist/final.jpg"
    candidates = [preferred] if preferred.is_file() else []
    runs = repo_root / "work/runs"
    if runs.is_dir():
        candidates.extend(sorted(runs.rglob("final.jpg"), key=lambda p: p.stat().st_mtime, reverse=True))
    for path in candidates:
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if img.shape[0] != height or img.shape[1] != width:
            img = cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)
        return img
    return None


def _build_frames(repo_root: Path, width: int, height: int) -> tuple[bytes, bytes]:
    base = _load_real_frame(repo_root, width, height)
    if base is None:
        base = _render_fallback_frame(width, height)
        variant = np.roll(base, 48, axis=1)
        variant[:, :48] = base.mean(axis=(0, 1)).astype(np.uint8)
    else:
        # Shift a little so consecutive steps have a realistic non-zero pixel delta.
        variant = np.roll(base, 48, axis=1)
        variant[:, :48] = base[:, :48]
    return _encode_jpeg(base), _encode_jpeg(variant)


def _game_info(repo_root: Path) -> dict[str, Any]:
    try:
        from gga.spec import load_games

        games = load_games(repo_root / "input/games.json")
        spec = games.get("asteroid_capitalist") or next(iter(games.values()))
        return {
            "game_id": spec.id if spec.published else None,
            "title": spec.title if spec.published else None,
            "genre": spec.genre if spec.published else None,
            "description": spec.description,
            "controls": spec.controls,
            "width": spec.viewport[0],
            "height": spec.viewport[1],
        }
    except Exception:
        return {
            "game_id": "asteroid_capitalist",
            "title": "Asteroid Capitalist",
            "genre": "Action",
            "description": "Fly home through a lawless solar system, destroying rival ships while staying alive.",
            "controls": "Click Play to start. Use WASD or arrow keys to fly, move the mouse to aim, and hold the left mouse button to fire continuously.",
            "width": 1600,
            "height": 1000,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark the production GGAAgentWrapper step latency and VRAM.")
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--warmup-iters", type=int, default=20)
    parser.add_argument("--config", type=Path, default=None, help="Config YAML (default: load_config())")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Override world_model.checkpoint")
    parser.add_argument("--num-games", type=int, default=32)
    parser.add_argument("--steps-per-game", type=int, default=3000)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.checkpoint is not None:
        cfg.setdefault("world_model", {})["checkpoint"] = str(args.checkpoint)

    repo_root = Path(__file__).resolve().parents[1]
    info_base = _game_info(repo_root)
    width = int(info_base.pop("width", 1600))
    height = int(info_base.pop("height", 1000))
    if info_base.get("game_id") is None:
        info_base.pop("game_id", None)
        info_base.pop("title", None)
        info_base.pop("genre", None)

    jpeg_a, jpeg_b = _build_frames(repo_root, width, height)
    jpegs = (jpeg_a, jpeg_b)
    tools = protocol_tools(width, height)

    wrapper = GGAAgentWrapper(cfg)
    device = str(wrapper.device)
    print(
        f"config={args.config or os.environ.get('GGA_CONFIG') or 'default'} "
        f"checkpoint={cfg.get('world_model', {}).get('checkpoint')} "
        f"device={device} wm_loaded={wrapper.loaded_wm}"
    )

    def make_obs(step_idx: int, last_action: dict[str, Any]) -> Observation:
        elapsed = round(step_idx * 0.2, 4)
        jpeg = jpegs[step_idx % len(jpegs)]
        info = {
            **info_base,
            "remaining_s": max(0.0, 600.0 - elapsed),
            "width": width,
            "height": height,
            "fps": 20,
            "grid_frames": 4,
            "watchdog_frames": 200,
            "max_keys": 8,
            "max_steps": 200,
        }
        frames = [
            (round(max(0.0, elapsed - (3 - k) * 0.05), 4), jpegs[(step_idx - (3 - k)) % len(jpegs)])
            for k in range(4)
        ]
        return Observation(
            image=jpeg,
            elapsed_s=elapsed,
            info=info,
            frames=frames,
            held={"keys": [], "buttons": [], "pointer": None},
            program_left_s=0.0,
            last_action=last_action,
            frame=step_idx * 4,
            program=[],
            history=[],
        )

    last_action: dict[str, Any] = {}
    try:
        for i in range(max(0, args.warmup_iters)):
            action = wrapper.step(make_obs(i, last_action), tools)
            last_action = {"tool": action.tool, "ok": True, "error": None}
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        latencies: list[float] = []
        for i in range(args.iters):
            obs = make_obs(args.warmup_iters + i, last_action)
            t0 = time.perf_counter()
            action = wrapper.step(obs, tools)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            latencies.append((time.perf_counter() - t0) * 1000.0)
            last_action = {"tool": action.tool, "ok": True, "error": None}
    finally:
        wrapper.close()

    arr = np.array(latencies, dtype=np.float64)
    mean_ms = float(arr.mean()) if arr.size else 0.0
    p95_ms = float(np.percentile(arr, 95)) if arr.size else 0.0
    total_est_s = (mean_ms / 1000.0) * args.num_games * args.steps_per_game
    vram_mb = (torch.cuda.max_memory_allocated() / (1024 ** 2)) if torch.cuda.is_available() else 0.0
    target_ms = float(cfg.get("hardware", {}).get("reflex_target_ms", 15.0))

    print(f"device={device} mean_step={mean_ms:.2f}ms p95={p95_ms:.2f}ms peak_vram={vram_mb:.1f}MB")
    print(
        f"target={target_ms:.1f}ms mean_ok={mean_ms <= target_ms} p95_ok={p95_ms <= target_ms}"
    )
    print(
        f"Estimated compute across {args.num_games} games x {args.steps_per_game} steps: "
        f"{total_est_s:.1f}s ({total_est_s / 60.0:.2f} min)"
    )


if __name__ == "__main__":
    main()
