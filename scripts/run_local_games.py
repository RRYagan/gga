"""Run the canonical ``GGAAgentWrapper`` locally against synthetic or real games.

Synthetic mode (default) builds protocol-shaped ``gga.protocol.Observation``
objects with JPEG frames and checks returned ``Action`` objects using the
protocol validator. Browser mode uses the official ``gga.game.Game`` engine, so
local runs exercise the same lockstep grid, tool schemas, and observations as
the competition harness. The world model, checkpoint, config, and controller
all come from ``submission.GGAAgentWrapper``; this script does not rebuild a
parallel agent stack.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np

from gga.protocol import Action, EpisodeEnded, Observation, tools as protocol_tools, validate
from src.data_engine.ring_buffer import SharedTrajectoryRingBuffer
from src.data_engine.zarr_writer import ZarrTrajectoryWriter
from src.telemetry import TelemetryLogger
from submission import GGAAgentWrapper, load_config


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GAMES_JSON = REPO_ROOT / "input" / "games.json"


def _read_games_payload(value: str) -> Any:
    """Load inline JSON or a JSON file passed to ``--games-json``."""
    text = value.strip()
    if text.startswith(("[", "{")):
        return json.loads(text)
    path = Path(text).expanduser()
    if not path.is_absolute():
        for base in (Path.cwd(), REPO_ROOT):
            candidate = base / path
            if candidate.is_file():
                path = candidate
                break
    if not path.is_file():
        raise FileNotFoundError(
            f"--games-json is neither JSON text nor an existing file: {value!r}"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def _game_ids_from_payload(payload: Any) -> list[str]:
    if isinstance(payload, dict) and "games" in payload:
        payload = payload["games"]
    if isinstance(payload, dict):
        entries = list(payload.keys())
    elif isinstance(payload, list):
        entries = payload
    else:
        entries = []
    ids: list[str] = []
    for index, entry in enumerate(entries):
        if isinstance(entry, str) and entry:
            ids.append(entry)
        elif isinstance(entry, dict):
            game_id = entry.get("id") or entry.get("game_id") or f"game_{index}"
            ids.append(str(game_id))
    return ids


def _load_game_ids(games_json: str) -> list[str]:
    ids = _game_ids_from_payload(_read_games_payload(games_json))
    if not ids:
        raise ValueError(f"no game ids found in --games-json {games_json!r}")
    return ids


def _load_game_metadata() -> dict[str, dict[str, Any]]:
    if not DEFAULT_GAMES_JSON.is_file():
        return {}
    raw = json.loads(DEFAULT_GAMES_JSON.read_text(encoding="utf-8"))
    games = raw.get("games", raw) if isinstance(raw, dict) else {}
    return {str(k): dict(v) for k, v in games.items() if isinstance(v, dict)}


def _encode_jpeg(frame_rgb: np.ndarray, quality: int = 85) -> bytes:
    rgb = np.asarray(frame_rgb, dtype=np.uint8)
    if rgb.ndim == 2:
        rgb = np.repeat(rgb[:, :, None], 3, axis=-1)
    elif rgb.ndim == 3 and rgb.shape[-1] == 4:
        rgb = rgb[:, :, :3]
    ok, encoded = cv2.imencode(
        ".jpg",
        cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR),
        [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)],
    )
    if not ok:
        raise RuntimeError("failed to encode synthetic observation frame")
    return encoded.tobytes()


class SyntheticGameEnv:
    """Protocol-shaped deterministic synthetic environment for smoke testing."""

    def __init__(
        self,
        metadata: dict[str, dict[str, Any]],
        *,
        width: int = 1600,
        height: int = 1000,
        minutes: float = 10.0,
    ) -> None:
        self._metadata = metadata
        self._default_width = int(width)
        self._default_height = int(height)
        self._default_minutes = float(minutes)
        self._game_id = "synthetic"
        self._episode_idx = 0
        self._step = 0
        self._last_action: dict[str, Any] = {}
        self._last_frame_idx = 0

    def _spec(self, game_id: str) -> dict[str, Any]:
        meta = self._metadata.get(game_id, {})
        viewport = meta.get("viewport") or [self._default_width, self._default_height]
        return {
            "width": int(viewport[0]),
            "height": int(viewport[1]),
            "minutes": float(meta.get("minutes", self._default_minutes)),
            "title": meta.get("title", game_id),
            "genre": meta.get("genre", "Synthetic"),
            "description": meta.get(
                "description", "Synthetic local game for exercising agent actions."
            ),
            "controls": meta.get(
                "controls",
                "Use the arrow keys to move, Space to act, and the mouse to aim or click.",
            ),
            "published": bool(meta.get("published", True)),
        }

    def reset(self, game_id: str, episode_idx: int) -> None:
        self._game_id = game_id
        self._episode_idx = int(episode_idx)
        self._step = 0
        self._last_action = {}
        self._last_frame_idx = 0

    def _render_frame(self, width: int, height: int, frame_idx: int) -> np.ndarray:
        y = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
        x = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
        phase = float((frame_idx + self._episode_idx * 17) % 120)
        frame = np.empty((height, width, 3), dtype=np.uint8)
        frame[:, :, 0] = np.clip(20 + 70 * y + 30 * x + phase * 0.3, 0, 255).astype(np.uint8)
        frame[:, :, 1] = np.clip(15 + 40 * y + 20 * (1.0 - x), 0, 255).astype(np.uint8)
        frame[:, :, 2] = np.clip(40 + 90 * (1.0 - y) + 40 * x + phase * 0.2, 0, 255).astype(np.uint8)
        cx = int((frame_idx * 17 + self._episode_idx * 29) % max(1, width))
        cy = int((frame_idx * 11 + 50) % max(1, height))
        radius = max(4, min(width, height) // 48)
        cv2.circle(frame, (cx, cy), radius, (240, 210, 70), -1)
        return frame

    def _info(self, game_id: str, elapsed_s: float) -> dict[str, Any]:
        spec = self._spec(game_id)
        info: dict[str, Any] = {
            "description": spec["description"],
            "controls": spec["controls"],
            "remaining_s": max(0.0, spec["minutes"] * 60.0 - elapsed_s),
            "width": spec["width"],
            "height": spec["height"],
            "fps": 20,
            "grid_frames": 4,
            "watchdog_frames": 200,
            "max_keys": 8,
            "max_steps": 200,
        }
        if spec["published"]:
            info = {
                "game_id": game_id,
                "title": spec["title"],
                "genre": spec["genre"],
                **info,
            }
        return info

    def observation(self, game_id: str, step: int) -> Observation:
        spec = self._spec(game_id)
        width, height = spec["width"], spec["height"]
        elapsed_s = round(step * 0.2, 4)
        frame_start = step * 4
        frames: list[tuple[float, bytes]] = []
        jpeg = b""
        for offset in range(4):
            frame_idx = frame_start + offset
            jpeg = _encode_jpeg(self._render_frame(width, height, frame_idx))
            frames.append((round((frame_idx) / 20.0, 4), jpeg))
        self._last_frame_idx = frame_start + 3
        return Observation(
            image=jpeg,
            elapsed_s=elapsed_s,
            info=self._info(game_id, elapsed_s),
            frames=frames,
            held={"keys": [], "buttons": [], "pointer": None},
            program_left_s=0.0,
            last_action=dict(self._last_action),
            frame=self._last_frame_idx,
            program=[],
            history=[],
        )

    def apply_action(self, game_id: str, action: Action) -> dict[str, Any]:
        spec = self._spec(game_id)
        error: str | None = None
        try:
            validate(action.tool, action.params, spec["width"], spec["height"])
        except Exception as exc:
            error = str(exc)
        self._last_action = {
            "tool": action.tool,
            "ok": error is None,
            "error": error,
            "received_frame": self._last_frame_idx,
            "run_frame": self._last_frame_idx,
            "wall_latency_s": None,
            "frame": self._last_frame_idx,
        }
        return self._last_action

    def close(self) -> None:
        pass


def _resolve_work_path(path: Path) -> Path:
    if path.is_absolute():
        return path
    work_dir = Path(os.environ.get("GGA_WORK_DIR") or (REPO_ROOT / "work"))
    if path.parts and path.parts[0] == "work":
        return work_dir.joinpath(*path.parts[1:])
    return REPO_ROOT / path


def _run_synthetic_episode(
    wrapper: GGAAgentWrapper,
    env: SyntheticGameEnv,
    game_id: str,
    episode_idx: int,
    args: argparse.Namespace,
    telemetry: TelemetryLogger,
) -> int:
    env.reset(game_id, episode_idx)
    obs = env.observation(game_id, 0)
    tool_list = protocol_tools(obs.info["width"], obs.info["height"])
    steps_done = 0
    for step in range(args.steps):
        if step > 0:
            obs = env.observation(game_id, step)
        action = wrapper.step(obs, tool_list)
        env.apply_action(game_id, action)
        steps_done += 1
    return steps_done


def _run_browser_episode(
    wrapper: GGAAgentWrapper,
    game_id: str,
    args: argparse.Namespace,
    telemetry: TelemetryLogger,
) -> tuple[int, float | None]:
    from gga.game import Game

    video_dir = None
    if args.save_video:
        video_dir = str(telemetry.ep_dir / "video")
        Path(video_dir).mkdir(parents=True, exist_ok=True)
    game = Game(game_id, video_dir=video_dir)
    steps_done = 0
    score: float | None = None
    config: dict[str, Any] = {}
    if args.minutes is not None:
        config["minutes"] = float(args.minutes)
    try:
        game.initialize(config)
        tool_list = game.tools()
        while steps_done < args.steps and not game.is_terminal():
            try:
                obs = game.get_observation()
            except EpisodeEnded:
                break
            if obs.info.get("remaining_s") == 0.0:
                break
            action = wrapper.step(obs, tool_list)
            result = game.handle_tool(action.tool, action.params)
            if not result.get("ok", False) and result.get("error") != "episode is stopped":
                print(f"[{game_id}] action error: {result.get('error')}")
            steps_done += 1
    finally:
        try:
            score = game.get_score()
        except Exception:
            score = None
        game.stop()
    return steps_done, score


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the canonical GGA agent locally.")
    parser.add_argument(
        "--games-json",
        type=str,
        default=str(DEFAULT_GAMES_JSON),
        help="Path to games.json or inline JSON list/object of game ids",
    )
    parser.add_argument("--traces-dir", type=Path, default=Path("work/traces"))
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--max-games", type=int, default=4)
    parser.add_argument("--save-video", action="store_true")
    parser.add_argument(
        "--zarr-store",
        type=Path,
        default=Path("work/zarr_store/gameplay_data.zarr"),
        help="Zarr v3 store every run flushes trajectories into (always collect for further training)",
    )
    parser.add_argument("--chunk-steps", type=int, default=256)
    parser.add_argument("--env-mode", choices=["synthetic", "browser"], default="synthetic")
    parser.add_argument("--headless", action="store_true", help="Force headless Chromium")
    parser.add_argument("--width", type=int, default=1600, help="Synthetic viewport width")
    parser.add_argument("--height", type=int, default=1000, help="Synthetic viewport height")
    parser.add_argument("--config", type=Path, default=None, help="Config YAML (default: load_config())")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Override world_model.checkpoint")
    parser.add_argument("--minutes", type=float, default=None, help="Browser episode length cap")
    args = parser.parse_args()

    if args.headless:
        os.environ["GGA_HEADLESS"] = "1"

    game_ids = _load_game_ids(args.games_json)
    selected_ids = game_ids[: max(0, args.max_games)]
    if not selected_ids:
        raise SystemExit("no games selected (check --games-json/--max-games)")

    traces_dir = _resolve_work_path(args.traces_dir)
    traces_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_config(args.config)
    if args.checkpoint is not None:
        cfg.setdefault("world_model", {})["checkpoint"] = str(args.checkpoint)
    data_cfg = cfg.get("data_engine", {}) or {}
    img_shape = tuple(data_cfg.get("img_shape", [128, 128, 3]))
    act_dim = int(data_cfg.get("act_dim", 32))

    ring_buf: SharedTrajectoryRingBuffer | None = None
    zarr_writer: ZarrTrajectoryWriter | None = None
    if args.zarr_store is not None:
        zarr_store = _resolve_work_path(args.zarr_store)
        zarr_store.parent.mkdir(parents=True, exist_ok=True)
        ring_capacity = min(
            int(data_cfg.get("ring_capacity", 32768)),
            max(256, len(selected_ids) * max(1, args.steps) + 64),
        )
        ring_buf = SharedTrajectoryRingBuffer(
            capacity=ring_capacity,
            img_shape=img_shape,  # type: ignore[arg-type]
            act_dim=act_dim,
        )
        zarr_writer = ZarrTrajectoryWriter(
            store_path=zarr_store,
            img_shape=img_shape,  # type: ignore[arg-type]
            act_dim=act_dim,
            chunk_steps=args.chunk_steps,
        )

    metadata = _load_game_metadata()
    env = SyntheticGameEnv(metadata, width=args.width, height=args.height)

    wrapper: GGAAgentWrapper | None = None
    try:
        wrapper = GGAAgentWrapper(cfg, ring_buffer=ring_buf)
        for ep_idx, game_id in enumerate(selected_ids):
            telemetry = TelemetryLogger(
                trace_root=traces_dir,
                episode_tag=f"{game_id}_ep{ep_idx}",
                save_video=args.save_video,
                fps=20.0,
            )
            wrapper.set_telemetry(telemetry)
            ep_ring_start = ring_buf.write_idx if ring_buf is not None else 0
            started = time.perf_counter()
            steps_done = 0
            score: float | None = None
            try:
                if args.env_mode == "browser":
                    steps_done, score = _run_browser_episode(wrapper, game_id, args, telemetry)
                else:
                    steps_done = _run_synthetic_episode(
                        wrapper, env, game_id, ep_idx, args, telemetry
                    )
            finally:
                telemetry.close()
                if ring_buf is not None and zarr_writer is not None:
                    ep_ring_end = ring_buf.write_idx
                    if ep_ring_end > ep_ring_start:
                        zarr_writer.flush_range(ring_buf, ep_ring_start, ep_ring_end)
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            trace_dir = getattr(telemetry, "run_dir", traces_dir)
            suffix = f" score={score}" if args.env_mode == "browser" else ""
            print(
                f"[{game_id}] completed {steps_done}/{args.steps} steps in "
                f"{elapsed_ms:.1f} ms{suffix} -> {trace_dir}"
            )
    finally:
        if wrapper is not None:
            try:
                wrapper.set_telemetry(None)  # type: ignore[arg-type]
            except Exception:
                pass
            wrapper.close()
        env.close()
        if zarr_writer is not None:
            zarr_writer.close()
        if ring_buf is not None:
            ring_buf.close()


if __name__ == "__main__":
    main()
