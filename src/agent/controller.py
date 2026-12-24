"""Dual-speed controller and Agent entrypoint (placeholder).

Planned behaviour
-----------------
- Own the single Agent instance across all games; reset per-game state on the
  protocol's new-game rules (elapsed_s decrease, equal elapsed with empty
  last_action, dropped reload/relaunch, or published game_id/title change).
- Each step: update state flags from obs.last_action, run System 1, apply any
  ready System 2 directive, emit one Action, write telemetry, and feed the ring
  buffer.
- Order of precedence: safety/budget check -> System 2 directive -> System 1
  reflex -> ``skip`` fallback.
- Never raise out of step(): any exception degrades to ``skip`` and is logged.
- Respect the decision budget: 90 s cap in the evaluation service; aim for
  <= 200 ms replies so the next grid point is reachable.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np
import torch

from src.data_engine.ring_buffer import SharedTrajectoryRingBuffer
from src.telemetry import PixelDeltaTracker, TelemetryLogger

from .state_flags import AgentStateFlags
from .system1_reflex import ReflexDecision, System1Reflex
from .system2_planner import AsyncVLMPlanner


def _jpeg_dimensions(raw: bytes) -> tuple[int, int] | None:
    """Read a JPEG's width/height from its SOF marker without decoding pixels."""
    n = len(raw)
    if n < 4 or raw[0] != 0xFF or raw[1] != 0xD8:
        return None
    i = 2
    while i < n:
        if raw[i] != 0xFF:
            i += 1
            continue
        while i < n and raw[i] == 0xFF:
            i += 1
        if i >= n:
            return None
        marker = raw[i]
        i += 1
        if marker == 0xD9 or marker == 0xDA:
            return None
        if marker == 0xD8 or marker == 0x01 or 0xD0 <= marker <= 0xD7:
            continue
        if i + 2 > n:
            return None
        seg_len = int.from_bytes(raw[i : i + 2], "big")
        if seg_len < 2:
            return None
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            if i + 7 <= n:
                height = int.from_bytes(raw[i + 3 : i + 5], "big")
                width = int.from_bytes(raw[i + 5 : i + 7], "big")
                if width > 0 and height > 0:
                    return width, height
            return None
        i += seg_len
    return None


def _reduced_decode_flag(raw: bytes, img_shape: tuple[int, int, int]) -> int:
    dims = _jpeg_dimensions(raw)
    if dims is None:
        return cv2.IMREAD_COLOR
    min_side = min(dims)
    target_min = max(1, min(int(img_shape[0]), int(img_shape[1])))
    if min_side >= 6 * target_min:
        return cv2.IMREAD_REDUCED_COLOR_8
    if min_side >= 3 * target_min:
        return cv2.IMREAD_REDUCED_COLOR_4
    if min_side >= 1.5 * target_min:
        return cv2.IMREAD_REDUCED_COLOR_2
    return cv2.IMREAD_COLOR


@dataclass
class StepOutput:
    """Result returned by DualSpeedController.step(obs)."""

    tool: str
    params: dict[str, Any]
    latency_ms: float
    pixel_delta: float
    used_cem: bool = False
    fallback_skip: bool = False


class DualSpeedController:
    """Coordinates System-1 reflex control, System-2 async VLM planning, telemetry, and ring buffer."""

    def __init__(
        self,
        flags: AgentStateFlags | None = None,
        reflex: System1Reflex | None = None,
        planner: AsyncVLMPlanner | None = None,
        telemetry: TelemetryLogger | None = None,
        ring_buffer: SharedTrajectoryRingBuffer | None = None,
        img_shape: tuple[int, int, int] = (128, 128, 3),
        stall_epsilon: float = 0.002,
        stall_trigger_steps: int = 10,
        tight_budget_remaining_s: float = 20.0,
        episode_id: int = 0,
    ) -> None:
        self.flags = flags or AgentStateFlags()
        self.reflex = reflex or System1Reflex()
        self.planner = planner
        self.telemetry = telemetry
        self.ring_buffer = ring_buffer
        self.img_shape = (int(img_shape[0]), int(img_shape[1]), int(img_shape[2]))
        self.stall_epsilon = float(stall_epsilon)
        self.stall_trigger_steps = int(stall_trigger_steps)
        self.tight_budget_remaining_s = float(tight_budget_remaining_s)
        self.episode_id = int(episode_id)

        self._pixel_tracker = PixelDeltaTracker()
        self._step_idx = 0
        self._z_goal: torch.Tensor | None = None
        self._last_elapsed_s: float | None = None
        self._last_game_key: str | None = None
        self._recent_actions: list[str] = []
        self._subgoal_seeded = False
        self._controls_learned = False

    def start_episode(self, episode_id: int) -> None:
        self.episode_id = int(episode_id)
        self._pixel_tracker.reset()
        self._step_idx = 0
        self._z_goal = None
        self._last_elapsed_s = None
        self._last_game_key = None
        self._recent_actions = []
        self._subgoal_seeded = False
        self._controls_learned = False
        self.reflex.reset()
        self.flags.reset_for_episode()

    def _extract_info(self, obs: Any) -> dict[str, Any]:
        info = getattr(obs, "info", None)
        if info is None and isinstance(obs, dict):
            info = obs.get("info")
        return info if isinstance(info, dict) else {}

    def _check_episode_restart(self, obs: Any) -> None:
        """Reset per-game state using the protocol's new-game/restart rules.

        A new game starts when elapsed_s restarts near 0, or when elapsed_s
        equals the last value with an empty last_action (the previous game
        ended at its first observation); a published game_id/title change is
        also a new game. dropped reload/relaunch entries restart the same game
        while elapsed_s keeps running.
        """
        info = self._extract_info(obs)
        elapsed = getattr(obs, "elapsed_s", None)
        if elapsed is None and isinstance(obs, dict):
            elapsed = obs.get("elapsed_s")
        if elapsed is None:
            elapsed = info.get("elapsed_s")

        last_action = getattr(obs, "last_action", None)
        if last_action is None and isinstance(obs, dict):
            last_action = obs.get("last_action")
        dropped = last_action.get("dropped") if isinstance(last_action, dict) else None
        restarted = isinstance(dropped, (list, tuple)) and any(
            isinstance(entry, dict) and entry.get("code") in ("reload", "relaunch")
            for entry in dropped
        )

        cur_elapsed = float(elapsed) if isinstance(elapsed, (int, float)) else None
        if cur_elapsed is not None and self._last_elapsed_s is not None:
            if cur_elapsed < self._last_elapsed_s or (
                cur_elapsed == self._last_elapsed_s and not last_action
            ):
                restarted = True

        game_key = info.get("game_id") or info.get("title")
        if (
            isinstance(game_key, str)
            and game_key
            and self._last_game_key is not None
            and game_key != self._last_game_key
        ):
            restarted = True

        if restarted:
            self.start_episode(episode_id=self.episode_id + 1)
        if cur_elapsed is not None:
            self._last_elapsed_s = cur_elapsed
        if isinstance(game_key, str) and game_key:
            self._last_game_key = game_key

    def _seed_subgoal_from_info(self, info: dict[str, Any]) -> None:
        if self._subgoal_seeded:
            return
        desc = info.get("description")
        if isinstance(desc, str) and desc.strip():
            self.flags.update_from_vlm(subgoal_text=desc.strip()[:240])
            self._subgoal_seeded = True

    def _extract_history(self, obs: Any) -> list[tuple[float, bytes]]:
        history = getattr(obs, "history", None)
        if history is None and isinstance(obs, dict):
            history = obs.get("history")
        out: list[tuple[float, bytes]] = []
        if isinstance(history, (list, tuple)):
            for entry in history[-3:]:
                if isinstance(entry, (list, tuple)) and len(entry) == 2 and isinstance(entry[1], (bytes, bytearray)):
                    out.append((float(entry[0]), bytes(entry[1])))
        return out

    def _extract_frame(self, obs: Any) -> np.ndarray:
        """Decode the observation image and resize once to the configured img_shape."""
        raw = getattr(obs, "image", None)
        if raw is None and isinstance(obs, dict):
            raw = obs.get("image")
        if raw is None:
            # Legacy/synthetic observations may supply an ndarray frame directly.
            # On the real protocol obs.frame is an int episode index, never pixels.
            legacy = getattr(obs, "frame", None)
            if legacy is None and isinstance(obs, dict):
                legacy = obs.get("frame")
            if isinstance(legacy, np.ndarray) or (legacy is not None and hasattr(legacy, "convert")):
                raw = legacy

        arr: np.ndarray | None = None
        if isinstance(raw, np.ndarray):
            arr = raw
        elif isinstance(raw, (bytes, bytearray)):
            raw_bytes = bytes(raw)
            buf = np.frombuffer(raw_bytes, dtype=np.uint8)
            flag = _reduced_decode_flag(raw_bytes, self.img_shape)
            bgr = cv2.imdecode(buf, flag)
            if bgr is not None:
                arr = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        elif raw is not None and hasattr(raw, "convert"):
            arr = np.asarray(raw.convert("RGB"), dtype=np.uint8)

        if arr is None:
            arr = np.zeros((self.img_shape[0], self.img_shape[1], 3), dtype=np.uint8)
        if arr.ndim == 2:
            arr = np.repeat(arr[:, :, None], 3, axis=-1)
        elif arr.ndim == 3 and arr.shape[-1] == 4:
            arr = arr[:, :, :3]
        arr = np.asarray(arr, dtype=np.uint8)
        if arr.shape[0] != self.img_shape[0] or arr.shape[1] != self.img_shape[1]:
            arr = cv2.resize(arr, (self.img_shape[1], self.img_shape[0]), interpolation=cv2.INTER_AREA)
        return np.ascontiguousarray(arr, dtype=np.uint8)

    def _inspect_obs_feedback(self, obs: Any) -> dict[str, Any]:
        """Check remaining budget and record rejected or dropped actions from obs.last_action."""
        info = self._extract_info(obs)
        if isinstance(info, dict):
            rem = info.get("remaining_s")
            if isinstance(rem, (int, float)) and rem <= self.tight_budget_remaining_s:
                self.flags.set_budget_tight(True)

        last_action = getattr(obs, "last_action", None)
        if last_action is None and isinstance(obs, dict):
            last_action = obs.get("last_action")

        summary: dict[str, Any] = {}
        if isinstance(last_action, dict) and last_action:
            ok = last_action.get("ok", True)
            err = last_action.get("error")
            dropped = last_action.get("dropped")
            summary = {
                "tool": last_action.get("tool"),
                "ok": ok,
                "error": err,
                "dropped_count": len(dropped) if isinstance(dropped, list) else 0,
            }
            if ok is False or err is not None or dropped:
                self.flags.record_rejected_action(dict(last_action))
        return summary

    def step(self, obs: Any) -> StepOutput:
        """Execute one decision tick and never raise out to the harness."""
        t0 = time.perf_counter()
        try:
            self._check_episode_restart(obs)
            info_dict = self._extract_info(obs)
            self._seed_subgoal_from_info(info_dict)
            # Configurator: learn the game's control surface from the protocol brief, once per episode.
            if not self._controls_learned:
                self.flags.learn_controls_from_info(info_dict)
                # Sync the reflex key pool with the learned control surface (no hardcoding).
                self.reflex.sync_key_pool(self.flags)
                self._controls_learned = True
            rgb_frame = self._extract_frame(obs)
            delta = self._pixel_tracker.update(rgb_frame)
            stalled = self.flags.record_pixel_delta(delta, stall_epsilon=self.stall_epsilon)
            last_summary = self._inspect_obs_feedback(obs)

            if self.planner is not None:
                self.planner.poll_latest()
                self.planner.submit(
                    step_idx=self._step_idx,
                    frame=rgb_frame,
                    game_info=info_dict,
                    force=(stalled >= self.stall_trigger_steps),
                    recent_actions=list(self._recent_actions),
                    history=self._extract_history(obs),
                )

            decision: ReflexDecision = self.reflex.select_action(
                frame=rgb_frame,
                flags=self.flags,
                z_goal=self._z_goal,
                obs_info=info_dict,
            )

            # _extract_frame already resized to img_shape; reuse for the ring buffer.
            resized = rgb_frame
            # Compute reward (heuristic proxy) and done (episode-terminal)
            reward = delta / max(1.0, abs(delta))  # normalize to [0,1]
            done = True if self.flags.snapshot().get("is_gameover") else False
            if self.ring_buffer is not None:
                try:
                    self.ring_buffer.push(
                        frame_rgb=resized,
                        action_vec=decision.action_vec,
                        episode_id=self.episode_id,
                        valid=True,
                        pixel_delta=delta,
                        reward=reward,
                        done=done,
                    )
                except TypeError:
                    self.ring_buffer.push(
                        resized,
                        decision.action_vec,
                        self.episode_id,
                        True,
                        delta,
                        reward,
                        done,
                    )

            latency_ms = (time.perf_counter() - t0) * 1000.0
            state_snap = self.flags.snapshot()
            if decision.used_cem:
                wm_skip_reason = "none"
            elif (
                getattr(self.reflex, "encoder", None) is None
                or getattr(self.reflex, "predictor", None) is None
                or getattr(self.reflex, "planner", None) is None
            ):
                wm_skip_reason = "no_wm"
            elif state_snap.get("time_budget_tight"):
                wm_skip_reason = "budget_tight"
            elif state_snap.get("is_menu_or_gameover"):
                wm_skip_reason = "menu_or_gameover"
            else:
                wm_skip_reason = "fallback_rule"

            state_snap["used_cem"] = bool(decision.used_cem)
            state_snap["wm_skip_reason"] = wm_skip_reason

            self._recent_actions.append(
                f"{decision.tool}:{json.dumps(decision.params, default=str)[:160]}"
            )
            if len(self._recent_actions) > 8:
                self._recent_actions = self._recent_actions[-8:]

            if self.telemetry is not None:
                self.telemetry.log_step(
                    self._step_idx,
                    rgb_frame,
                    {"tool": decision.tool, "params": decision.params},
                    latency_ms,
                    last_action=last_summary,
                    flags_snapshot=state_snap,
                    pixel_delta=delta,
                )

            self._step_idx += 1
            return StepOutput(
                tool=decision.tool,
                params=decision.params,
                latency_ms=latency_ms,
                pixel_delta=delta,
                used_cem=decision.used_cem,
                fallback_skip=False,
            )
        except Exception as exc:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            err_snap = self.flags.snapshot()
            err_snap["used_cem"] = False
            err_snap["wm_skip_reason"] = f"exception:{type(exc).__name__}"
            if self.telemetry is not None:
                try:
                    fallback_frame = np.zeros((self.img_shape[0], self.img_shape[1], 3), dtype=np.uint8)
                    self.telemetry.log_step(
                        self._step_idx,
                        fallback_frame,
                        {"tool": "skip", "params": {}},
                        latency_ms,
                        last_action={"error": repr(exc)},
                        flags_snapshot=err_snap,
                        pixel_delta=0.0,
                    )
                except Exception:
                    pass

            self._step_idx += 1
            return StepOutput(
                tool="skip",
                params={},
                latency_ms=latency_ms,
                pixel_delta=0.0,
                used_cem=False,
                fallback_skip=True,
            )