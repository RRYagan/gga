"""System 1 — fast reflex policy (target <15 ms per tick)."""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any

import numpy as np
import torch

from src.world_model.cem_planner import LatentCEMPlanner
from src.world_model.encoder import LeWMEncoder
from src.world_model.predictor import CausalLatentPredictor

from .state_flags import AgentStateFlags


DEFAULT_KEY_POOL: list[str] = [
    "ArrowUp",
    "ArrowDown",
    "ArrowLeft",
    "ArrowRight",
    "Space",
    "Enter",
    "z",
    "x",
]

# Normalized viewport targets tried when a game is on a menu / needs a click to start.
# The first entry is the PLAY button of Asteroid Capitalist after Phaser's FIT scaling
# of the 1920x1080 game canvas into the 1600x1000 default viewport: the button spans
# x 810..1110, y 700..800 in game space -> centre (960, 750) -> scaled (800, 675)
# with 50 px letterbox bars -> normalized (0.5, 0.675). The rest are generic fallbacks.
DEFAULT_MENU_CLICK_TARGETS: list[tuple[float, float]] = [
    (0.5, 0.675),
    (0.5, 0.5),
    (0.5, 0.7),
    (0.5, 0.6),
    (0.5, 0.75),
    (0.5, 0.8),
    (0.5, 0.3),
    (0.25, 0.5),
    (0.75, 0.5),
    (0.5, 0.15),
]

_POINTER_RE = re.compile(r"(click|mouse|pointer|drag|hover|scroll|cursor|touch)", re.IGNORECASE)
_FIRE_RE = re.compile(r"(fire|shoot|shooting|attack|weapon|laser|bullet|destroy|kill)", re.IGNORECASE)
_SUBGOAL_FIRE_RE = re.compile(r"(fire|shoot|attack|destroy|kill|enemy|enemies|laser|ship)", re.IGNORECASE)
_CLICK_PLAY_RE = re.compile(
    r"(click|press|hit|select).{0,24}\b(play|start)\b|\b(play|start)\b.{0,24}(click|button)",
    re.IGNORECASE,
)
_SUBGOAL_BIAS_RE: dict[str, tuple[str, ...]] = {
    "ArrowRight": (r"\bright\b", r"\beast\b"),
    "ArrowLeft": (r"\bleft\b", r"\bwest\b"),
    "ArrowUp": (r"\bup\b", r"\bforward\b", r"\bnorth\b", r"\bjump\b"),
    "ArrowDown": (r"\bdown\b", r"\bsouth\b", r"\bcrouch\b"),
    "Space": (r"\bjump\b", r"\baction\b", r"\buse\b"),
    "Enter": (r"\bstart\b", r"\bplay\b", r"\bconfirm\b", r"\bmenu\b"),
}


@dataclass
class ReflexDecision:
    """Action payload emitted by System 1 for the gga harness."""

    tool: str
    params: dict[str, Any]
    action_vec: np.ndarray          # (act_dim,) float32 for ring buffer / training
    action_idx: int
    used_cem: bool = False
    plan_score: float = 0.0


class System1Reflex:
    """Low-latency (<15 ms target) action selector using LeWM + CEM or fallback rules."""

    def __init__(
        self,
        act_dim: int = 32,
        encoder: LeWMEncoder | None = None,
        predictor: CausalLatentPredictor | None = None,
        planner: LatentCEMPlanner | None = None,
        device: str = "cpu",
        key_pool: list[str] | None = None,
        hold_duration_ms: int = 160,
        max_sequence_steps: int = 8,
        menu_click_targets: list[tuple[float, float]] | None = None,
    ) -> None:
        self.act_dim = int(act_dim)
        self.encoder = encoder
        self.predictor = predictor
        self.planner = planner
        self.device = torch.device(device)
        self.key_pool = list(key_pool) if key_pool else list(DEFAULT_KEY_POOL)
        self.hold_duration_ms = max(40, int(hold_duration_ms))
        self.max_sequence_steps = max(1, min(int(max_sequence_steps), 200))
        self.menu_click_targets = (
            list(menu_click_targets) if menu_click_targets else list(DEFAULT_MENU_CLICK_TARGETS)
        )
        self._step_counter = 0
        self._recent_action_counts: torch.Tensor | None = None
        self._menu_click_idx = 0

    def reset(self) -> None:
        self._step_counter = 0
        self._recent_action_counts = None
        self._menu_click_idx = 0

    def sync_key_pool(self, flags: AgentStateFlags) -> None:
        """Configurator: union learned/allowed keys from flags into the reflex key pool, no hardcoding.

        The game's controls text names its own control surface (WASD, arrows, Space, Enter, z, x).
        This merges those parsed keys into self.key_pool so System 1 can act on the game's real
        controls instead of a generic pool. Called once per episode by the controller.
        Padding: when the learned keys are fewer than the config's num_actions, pad with generic
        keys from DEFAULT_KEY_POOL to fill the gap (so the CEM/encoder/predictor tensor shapes match).
        """
        snap = flags.snapshot()
        learned = list(snap.get("learned_keys", []))
        allowed = list(snap.get("allowed_keys", []))
        # Union learned + allowed keys into the pool (deduplicate, preserve order).
        merged = list(self.key_pool)
        for k in learned + allowed:
            if k not in merged:
                merged.append(k)
        # Pad to the planner's num_actions if the learned keys are too few (dynamic, no hardcoding).
        # The planner's num_actions is the CEM action space; if learned keys < num_actions, pad.
        if self.planner is not None:
            target_num_actions = self.planner.num_actions
            if len(merged) < target_num_actions:
                # Pad with generic keys from DEFAULT_KEY_POOL (no hardcoding, just fill the gap).
                for k in DEFAULT_KEY_POOL:
                    if k not in merged:
                        merged.append(k)
                        if len(merged) >= target_num_actions:
                            break
        self.key_pool = merged

    def _active_keys(self, flags: AgentStateFlags) -> list[str]:
        snap = flags.snapshot()
        allowed = [k for k in snap["allowed_keys"] if k in self.key_pool]
        keys = allowed if allowed else list(self.key_pool)
        # Never blindly repeat keys the harness refused (obs.last_action ok=false).
        rejected_keys: set[str] = set()
        try:
            for record in flags.rejected_actions[-16:]:
                if not isinstance(record, dict):
                    continue
                params = record.get("params")
                if not isinstance(params, dict):
                    continue
                key = params.get("key")
                if isinstance(key, str):
                    rejected_keys.add(key)
                step_keys = params.get("keys")
                if isinstance(step_keys, list):
                    rejected_keys.update(str(k) for k in step_keys)
        except Exception:
            rejected_keys = set()
        filtered = [k for k in keys if k not in rejected_keys]
        return filtered if filtered else keys

    @staticmethod
    def _controls_text(obs_info: dict[str, Any] | None) -> str:
        if not isinstance(obs_info, dict):
            return ""
        parts = [obs_info.get("controls"), obs_info.get("description")]
        return " ".join(str(p) for p in parts if isinstance(p, str))

    @staticmethod
    def _viewport(frame: Any, obs_info: dict[str, Any] | None) -> tuple[int, int]:
        if isinstance(obs_info, dict):
            width = obs_info.get("width")
            height = obs_info.get("height")
            if isinstance(width, (int, float)) and isinstance(height, (int, float)):
                if width > 0 and height > 0:
                    return int(width), int(height)
        try:
            if isinstance(frame, np.ndarray) and frame.ndim >= 2:
                return int(frame.shape[1]), int(frame.shape[0])
        except Exception:
            pass
        return 1600, 1000

    @staticmethod
    def _clamp_xy(x: float, y: float, viewport: tuple[int, int]) -> tuple[int, int]:
        w, h = viewport
        return max(0, min(w - 1, int(round(x)))), max(0, min(h - 1, int(round(y))))

    def _click_at(self, nx: float, ny: float, viewport: tuple[int, int]) -> tuple[str, dict[str, Any]]:
        w, h = viewport
        x, y = self._clamp_xy(nx * max(0, w - 1), ny * max(0, h - 1), viewport)
        return "click", {"x": x, "y": y}

    def _aim_point(self, viewport: tuple[int, int]) -> tuple[int, int]:
        """Rotate the pointer around the viewport so held fire sweeps all directions."""
        w, h = viewport
        angle = self._step_counter * 0.55
        radius = 0.35 * max(1, min(w, h))
        x = w * 0.5 + math.cos(angle) * radius
        y = h * 0.5 + math.sin(angle) * radius
        return self._clamp_xy(x, y, viewport)

    def _pointer_features(self, obs_info: dict[str, Any] | None, flags: AgentStateFlags) -> dict[str, bool]:
        text = self._controls_text(obs_info)
        snap = flags.snapshot()
        subgoal = str(snap.get("current_subgoal_text", ""))
        pointer_supported = bool(_POINTER_RE.search(text))
        fire_control = bool(_FIRE_RE.search(text)) or bool(_SUBGOAL_FIRE_RE.search(subgoal))
        start_click = bool(_CLICK_PLAY_RE.search(text))
        return {
            "pointer": pointer_supported or fire_control or start_click,
            "fire": fire_control or bool(_SUBGOAL_FIRE_RE.search(subgoal)),
            "start_click": start_click,
        }

    def _apply_pointer_fire(
        self,
        tool: str,
        params: dict[str, Any],
        viewport: tuple[int, int],
    ) -> tuple[str, dict[str, Any]]:
        """Overlay a held left mouse button at a sweeping aim point on a keyboard action."""
        x, y = self._aim_point(viewport)
        if tool == "sequence":
            steps = []
            for raw_step in params.get("steps") or []:
                if not isinstance(raw_step, dict):
                    continue
                step = dict(raw_step)
                step["buttons"] = ["left"]
                step["x"] = x
                step["y"] = y
                steps.append(step)
            if steps:
                return "sequence", {"steps": steps}

        if tool in ("key_down", "press_key"):
            key = params.get("key")
            step: dict[str, Any] = {
                "keys": [key] if isinstance(key, str) and key else [],
                "buttons": ["left"],
                "x": x,
                "y": y,
                "duration_ms": self.hold_duration_ms,
            }
            return "sequence", {"steps": [step]}

        if tool in ("click", "move", "drag", "wait"):
            step = {
                "keys": [],
                "buttons": ["left"] if tool != "move" else [],
                "x": x,
                "y": y,
                "duration_ms": self.hold_duration_ms,
            }
            return "sequence", {"steps": [step]}

        return tool, params

    def _pointer_explore_action(
        self,
        viewport: tuple[int, int],
    ) -> tuple[str, dict[str, Any]]:
        """Rotate generic pointer tools (click/move/drag) for mouse-driven games."""
        w, h = viewport
        ax, ay = self._aim_point(viewport)
        cx, cy = self._clamp_xy(w * 0.5, h * 0.5, viewport)
        mode = self._step_counter % 4
        if mode == 1:
            return "click", {"x": ax, "y": ay}
        if mode == 2:
            return "move", {"x": ax, "y": ay}
        if mode == 3:
            return "drag", {
                "x": cx,
                "y": cy,
                "x2": ax,
                "y2": ay,
                "hold_ms": self.hold_duration_ms,
            }
        return "click", {"x": cx, "y": cy}

    def _menu_action(
        self,
        flags: AgentStateFlags,
        obs_info: dict[str, Any] | None,
        viewport: tuple[int, int],
        pointer_features: dict[str, bool],
    ) -> tuple[str, dict[str, Any]]:
        """Menu navigation: click a PLAY-like target when controls say so, else keyboard."""
        if pointer_features["start_click"] and pointer_features["pointer"]:
            targets = self.menu_click_targets
            if targets:
                nx, ny = targets[self._menu_click_idx % len(targets)]
                self._menu_click_idx += 1
                return self._click_at(nx, ny, viewport)
        keys = self._active_keys(flags)
        if self._step_counter % 4 == 3:
            return "key_down", {"key": "Enter" if "Enter" in self.key_pool else keys[0]}
        nav_keys = [k for k in ("ArrowDown", "ArrowRight", "Space", "Enter") if k in keys] or keys
        chosen_key = nav_keys[self._step_counter % len(nav_keys)]
        return "key_down", {"key": chosen_key}

    def _to_frame_tensor(self, frame: np.ndarray) -> torch.Tensor:
        """Convert an RGB frame array into a contiguous uint8 tensor on self.device."""
        arr = np.ascontiguousarray(frame, dtype=np.uint8)
        t = torch.from_numpy(arr).to(device=self.device, dtype=torch.uint8)
        if t.ndim == 3:
            t = t.unsqueeze(0)
        return t

    def _estimate_border_risks(self, frame: np.ndarray, stalled_frames: int) -> tuple[float, float]:
        """Estimate normalized [0, 1] left-wall and right-wall risk from frame edges and stalls."""
        stall_boost = min(1.0, max(0, stalled_frames) / 4.0)
        if frame is None or not isinstance(frame, np.ndarray) or frame.ndim < 2 or frame.shape[1] < 16:
            return (0.6 * stall_boost, 0.3 * stall_boost)

        _, w = frame.shape[:2]
        band = max(4, w // 16)
        gray = frame.mean(axis=-1).astype(np.float32) if frame.ndim == 3 else frame.astype(np.float32)

        left_edge = (
            float(np.abs(np.diff(gray[:, :band], axis=1)).mean())
            if band > 1
            else float(gray[:, :band].mean())
        )
        right_edge = (
            float(np.abs(np.diff(gray[:, w - band :], axis=1)).mean())
            if band > 1
            else float(gray[:, w - band :].mean())
        )
        denom = max(1.0, left_edge + right_edge)

        left_rel = left_edge / denom
        right_rel = right_edge / denom

        left_risk = min(
            1.0,
            max(
                0.0,
                (left_rel - 0.52) * 3.0
                + (0.5 * stall_boost if left_rel >= right_rel else 0.1 * stall_boost),
            ),
        )
        right_risk = min(
            1.0,
            max(
                0.0,
                (right_rel - 0.52) * 3.0
                + (0.5 * stall_boost if right_rel > left_rel else 0.1 * stall_boost),
            ),
        )
        return left_risk, right_risk

    def _build_reactive_goal_latent(
        self,
        frame: np.ndarray,
        left_risk: float,
        right_risk: float,
    ) -> torch.Tensor | None:
        """Encode a shifted target frame as a reactive z_goal when wall/stall risk is elevated."""
        if self.encoder is None or frame is None or not isinstance(frame, np.ndarray) or frame.ndim < 2:
            return None
        if max(left_risk, right_risk) < 0.35:
            return None

        shift_px = max(4, frame.shape[1] // 12)
        if left_risk >= right_risk:
            shifted = np.roll(frame, shift=shift_px, axis=1)
            shifted[:, :shift_px] = frame.mean(axis=(0, 1), keepdims=True).astype(frame.dtype)
        else:
            shifted = np.roll(frame, shift=-shift_px, axis=1)
            shifted[:, -shift_px:] = frame.mean(axis=(0, 1), keepdims=True).astype(frame.dtype)

        # Clone so a reduce-overhead compiled encoder output is a normal tensor
        # before the next encoder/predictor CUDAGraph generation can overwrite it.
        return self.encoder(self._to_frame_tensor(shifted)).clone()

    def _build_cem_prior_and_risk(
        self,
        keys: list[str],
        num_actions: int,
        left_risk: float,
        right_risk: float,
        stalled_frames: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build initial CEM probabilities, allowed mask, and per-action side risk."""
        horizon = self.planner.horizon if self.planner is not None else 6
        probs = torch.full(
            (horizon, num_actions),
            1.0 / max(1, num_actions),
            device=self.device,
            dtype=torch.float32,
        )
        allowed_mask = torch.ones((num_actions,), device=self.device, dtype=torch.bool)
        side_risk = torch.zeros((num_actions,), device=self.device, dtype=torch.float32)

        left_idx = (
            keys.index("ArrowLeft")
            if "ArrowLeft" in keys and keys.index("ArrowLeft") < num_actions
            else -1
        )
        right_idx = (
            keys.index("ArrowRight")
            if "ArrowRight" in keys and keys.index("ArrowRight") < num_actions
            else -1
        )

        if left_idx >= 0:
            side_risk[left_idx] = float(left_risk)
        if right_idx >= 0:
            side_risk[right_idx] = float(right_risk)

        if left_risk >= 0.35 and right_idx >= 0:
            probs[:, right_idx] += 0.35 * min(1.0, left_risk)
            if left_idx >= 0:
                probs[:, left_idx] *= max(0.15, 1.0 - 0.75 * left_risk)
                if stalled_frames >= 3 and left_risk >= 0.75:
                    allowed_mask[left_idx] = False
        elif right_risk >= 0.35 and left_idx >= 0:
            probs[:, left_idx] += 0.35 * min(1.0, right_risk)
            if right_idx >= 0:
                probs[:, right_idx] *= max(0.15, 1.0 - 0.75 * right_risk)
                if stalled_frames >= 3 and right_risk >= 0.75:
                    allowed_mask[right_idx] = False

        probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        return probs, allowed_mask, side_risk

    def _apply_subgoal_bias(
        self,
        probs: torch.Tensor,
        keys: list[str],
        num_actions: int,
        flags: AgentStateFlags,
    ) -> torch.Tensor:
        """Let the current subgoal text bias directional action priors."""
        snap = flags.snapshot()
        subgoal = str(snap.get("current_subgoal_text", ""))
        if not subgoal:
            return probs
        boosted = False
        for key, patterns in _SUBGOAL_BIAS_RE.items():
            if key in keys and keys.index(key) < num_actions:
                if any(re.search(pat, subgoal, re.IGNORECASE) for pat in patterns):
                    idx = keys.index(key)
                    probs[:, idx] += 0.35
                    boosted = True
        if not boosted:
            return probs
        return probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)

    def _update_recent_counts(self, seq_idx: list[int], num_actions: int) -> None:
        if self._recent_action_counts is None or self._recent_action_counts.shape[0] != num_actions:
            self._recent_action_counts = torch.zeros(
                (num_actions,), device=self.device, dtype=torch.float32
            )
        self._recent_action_counts *= 0.85
        for idx in seq_idx:
            if 0 <= idx < num_actions:
                self._recent_action_counts[idx] += 1.0

    def _action_to_tool_call(
        self,
        action_idx: int,
        flags: AgentStateFlags,
        use_sequence: bool = False,
        sequence_indices: list[int] | None = None,
        max_steps_override: int | None = None,
        obs_info: dict[str, Any] | None = None,
        viewport: tuple[int, int] | None = None,
    ) -> tuple[str, dict[str, Any]]:
        """Convert discrete action index/indices into a gga tool name and params dict."""
        snap = flags.snapshot()
        keys = self._active_keys(flags)

        if snap["is_menu_or_gameover"] or snap["control_mode"] == "menu_nav":
            features = self._pointer_features(obs_info, flags)
            return self._menu_action(flags, obs_info, viewport or (1600, 1000), features)

        if action_idx >= len(keys):
            return "wait", {"duration_ms": self.hold_duration_ms, "release_inputs": False}

        key = keys[action_idx]
        step_cap = (
            self.max_sequence_steps
            if max_steps_override is None
            else max(1, min(self.max_sequence_steps, max_steps_override))
        )
        if use_sequence and sequence_indices:
            steps: list[dict[str, Any]] = []
            for idx in sequence_indices[:step_cap]:
                if idx < len(keys):
                    steps.append({"keys": [keys[idx]], "duration_ms": self.hold_duration_ms})
                else:
                    steps.append({"keys": [], "duration_ms": self.hold_duration_ms})
            if steps:
                return "sequence", {"steps": steps}

        return "key_down", {"key": key}

    def _estimate_plan_cost(
        self,
        seq_idx: list[int],
        obs_info: dict[str, Any] | None,
    ) -> float:
        """Cost module: evaluate the cost of a candidate sequence against the remaining time budget.

        Cost = sequence_duration_ms / remaining_budget_ms. High cost means the sequence is too
        long for the remaining budget; the reactive policy then prefers short actions (key_down)
        instead of long sequences. This is the reactive policy driver.
        """
        seq_len = len(seq_idx)
        seq_duration_ms = seq_len * self.hold_duration_ms
        # Read remaining_s from obs_info (the protocol's time budget).
        remaining_s = 0.0
        if isinstance(obs_info, dict):
            rem = obs_info.get("remaining_s")
            if isinstance(rem, (int, float)):
                remaining_s = float(rem)
        remaining_ms = remaining_s * 1000.0
        if remaining_ms <= 0:
            return 1.0  # no budget info, treat as high cost
        cost = seq_duration_ms / max(1.0, remaining_ms)
        return min(1.0, cost)

    def _encode_action_vec(
        self,
        action_idx: int,
        num_slots: int,
        keys: list[str] | None = None,
        params: dict[str, Any] | None = None,
        viewport: tuple[int, int] | None = None,
    ) -> np.ndarray:
        """Encode keys + buttons + pointer x/y + duration into the 32-dim action vector.

        Layout: slots 0-7 key one-hot, 8-10 buttons, 11-12 pointer x/y, 13 duration.
        """
        vec = np.zeros((self.act_dim,), dtype=np.float32)

        # Slots 0-7: key one-hot (from the keys list at action_idx)
        if keys and 0 <= action_idx < len(keys):
            key = keys[action_idx]
            if key in self.key_pool:
                key_idx = self.key_pool.index(key)
                if key_idx < 8:
                    vec[key_idx] = 1.0

        # Slots 8-10: buttons (left, right, middle)
        if params:
            buttons = params.get("buttons")
            if isinstance(buttons, list):
                for i, btn in enumerate(buttons[:3]):
                    if i < 3:
                        vec[8 + i] = 1.0

        # Slots 11-12: pointer x/y normalized to [0,1] relative to viewport
        if params and viewport:
            x = params.get("x")
            y = params.get("y")
            if isinstance(x, (int, float)) and isinstance(y, (int, float)):
                w, h = viewport
                vec[11] = float(x) / max(1, w - 1)
                vec[12] = float(y) / max(1, h - 1)

        # Slot 13: duration normalized to seconds
        if params:
            duration = params.get("duration_ms") or params.get("hold_ms")
            if isinstance(duration, (int, float)):
                vec[13] = float(duration) / 1000.0

        return vec

    def select_action(
        self,
        frame: np.ndarray,
        flags: AgentStateFlags,
        z_goal: torch.Tensor | None = None,
        obs_info: dict[str, Any] | None = None,
    ) -> ReflexDecision:
        """Select a fast action for the current observation."""
        self._step_counter += 1
        snap = flags.snapshot()
        keys = self._active_keys(flags)
        num_slots = len(keys) + 1  # +1 for wait/hold
        stalled = int(snap.get("stalled_frames", 0) or 0)
        left_risk, right_risk = self._estimate_border_risks(frame, stalled)
        viewport = self._viewport(frame, obs_info)
        features = self._pointer_features(obs_info, flags)

        # Opening: give start screens one click/press before the normal policy.
        if self._step_counter <= 2:
            if features["start_click"] and features["pointer"] and self.menu_click_targets:
                nx, ny = self.menu_click_targets[0]
                action = self._click_at(nx, ny, viewport)
            elif self._step_counter == 1:
                action = ("press_key", {"key": "Enter" if "Enter" in self.key_pool else keys[0]})
            else:
                action = ("press_key", {"key": "Space" if "Space" in self.key_pool else keys[0]})
            return ReflexDecision(
                tool=action[0],
                params=action[1],
                action_vec=self._encode_action_vec(0, num_slots, keys=keys, params=action[1], viewport=viewport),
                action_idx=0,
                used_cem=False,
                plan_score=0.0,
            )

        # Explicit menu / gameover directive from System 2, or pointer start controls after a stall.
        if snap["is_menu_or_gameover"] or snap["control_mode"] == "menu_nav":
            tool, params = self._menu_action(flags, obs_info, viewport, features)
            return ReflexDecision(
                tool=tool,
                params=params,
                action_vec=self._encode_action_vec(0, num_slots, keys=keys, params=params, viewport=viewport),
                action_idx=0,
                used_cem=False,
                plan_score=0.0,
            )

        if stalled >= 6 and features["start_click"] and features["pointer"] and self._step_counter % 2 == 0:
            tool, params = self._menu_action(flags, obs_info, viewport, features)
            return ReflexDecision(
                tool=tool,
                params=params,
                action_vec=self._encode_action_vec(0, num_slots, keys=keys, params=params, viewport=viewport),
                action_idx=0,
                used_cem=False,
                plan_score=0.0,
            )

        if snap["time_budget_tight"] and features["fire"] and features["pointer"]:
            # Preserve the pointer fire when the planner is disabled by a tight budget.
            tool, params = self._apply_pointer_fire("wait", {}, viewport)
            return ReflexDecision(
                tool=tool,
                params=params,
                action_vec=self._encode_action_vec(num_slots - 1, num_slots, keys=keys, params=params, viewport=viewport),
                action_idx=num_slots - 1,
                used_cem=False,
                plan_score=0.0,
            )

        can_use_wm = (
            self.encoder is not None
            and self.predictor is not None
            and self.planner is not None
            and not snap["time_budget_tight"]
            and not snap["is_menu_or_gameover"]
        )

        # Active-play stall breaker: when stalled >= 3 steps, bias away from over-used actions
        # and rotate an escape/start/turn key rather than looping on a stuck state.
        stall_escape = (not snap["is_menu_or_gameover"]) and stalled >= 3
        if stall_escape and self._recent_action_counts is not None and self._recent_action_counts.numel() > 0:
            self._recent_action_counts = self._recent_action_counts * 0.5 + 1.5

        if can_use_wm and not (features["pointer"] and not features["fire"] and self._step_counter % 4 == 0):
            if self.encoder.training:
                self.encoder.eval()
            if self.predictor.training:
                self.predictor.eval()
            num_actions = min(self.planner.num_actions, len(keys))
            init_probs, allowed_mask, action_side_risk = self._build_cem_prior_and_risk(
                keys=keys,
                num_actions=num_actions,
                left_risk=left_risk,
                right_risk=right_risk,
                stalled_frames=stalled,
            )
            if stall_escape and num_actions > 1:
                # Penalize heavily repeated actions and boost alternative steering/action keys
                if self._recent_action_counts is not None and self._recent_action_counts.shape[0] == num_actions:
                    penalty = torch.softmax(-self._recent_action_counts, dim=-1)
                    init_probs = 0.5 * init_probs + 0.5 * penalty
                escape_key = (
                    "ArrowRight" if (left_risk >= right_risk and "ArrowRight" in keys)
                    else "ArrowLeft" if ("ArrowLeft" in keys)
                    else keys[self._step_counter % len(keys)]
                )
                esc_idx = keys.index(escape_key) if escape_key in keys and keys.index(escape_key) < num_actions else -1
                if esc_idx >= 0:
                    init_probs[:, esc_idx] += 0.5
                init_probs = init_probs / init_probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            init_probs = self._apply_subgoal_bias(init_probs, keys, num_actions, flags)

            with torch.no_grad():
                frame_t = self._to_frame_tensor(frame)
                z_t = self.encoder(frame_t).clone()
                active_goal = (
                    z_goal
                    if z_goal is not None
                    else self._build_reactive_goal_latent(
                        frame=frame,
                        left_risk=left_risk,
                        right_risk=right_risk,
                    )
                )
                plan = self.planner.plan(
                    self.predictor,
                    z_t,
                    z_goal=active_goal,
                    allowed_mask=allowed_mask,
                    init_probs=init_probs,
                    recent_action_counts=self._recent_action_counts,
                    action_side_risk=action_side_risk,
                )
                seq_idx = [int(i) for i in plan.best_action_indices.detach().cpu().tolist()]
                if stall_escape and len(seq_idx) > 0:
                    escape_candidates = [
                        i for i, k in enumerate(keys[:num_actions])
                        if k in ("ArrowLeft", "ArrowRight", "ArrowDown", "Space", "Enter")
                    ]
                    if escape_candidates:
                        pick = escape_candidates[self._step_counter % len(escape_candidates)]
                        seq_idx = [pick] + [x for x in seq_idx[:1] if x != pick]
                self._update_recent_counts(seq_idx, num_actions=num_actions)
                first_idx = seq_idx[0] if seq_idx else 0

                high_risk = max(left_risk, right_risk) >= 0.5 or stalled >= 2
                # Cost module: when the sequence is too long for the remaining budget, cap to short actions.
                plan_cost = self._estimate_plan_cost(seq_idx, obs_info)
                cost_cap = 1 if plan_cost > 0.5 else None  # reactive policy: high cost → single key_down
                max_steps_override = 2 if high_risk else None
                if cost_cap is not None:
                    max_steps_override = min(max_steps_override or 2, cost_cap)

                tool, params = self._action_to_tool_call(
                    first_idx,
                    flags,
                    use_sequence=len(seq_idx) > 1,
                    sequence_indices=seq_idx,
                    max_steps_override=max_steps_override,
                    obs_info=obs_info,
                    viewport=viewport,
                )
                if features["fire"] and features["pointer"]:
                    tool, params = self._apply_pointer_fire(tool, params, viewport)
                return ReflexDecision(
                    tool=tool,
                    params=params,
                    action_vec=self._encode_action_vec(first_idx, num_slots, keys=keys, params=params, viewport=viewport),
                    action_idx=first_idx,
                    used_cem=True,
                    plan_score=float(plan.best_score),
                )

        if features["pointer"] and not features["fire"] and not stall_escape:
            tool, params = self._pointer_explore_action(viewport)
            return ReflexDecision(
                tool=tool,
                params=params,
                action_vec=self._encode_action_vec(num_slots - 1, num_slots, keys=keys, params=params, viewport=viewport),
                action_idx=num_slots - 1,
                used_cem=False,
                plan_score=0.0,
            )

        if stall_escape:
            escape_keys = [k for k in ("ArrowLeft", "ArrowRight", "ArrowDown", "Space", "Enter") if k in keys]
            if escape_keys:
                chosen = escape_keys[self._step_counter % len(escape_keys)]
                idx = keys.index(chosen) if chosen in keys else (self._step_counter % max(1, num_slots))
                self._update_recent_counts([idx], num_actions=max(1, len(keys)))
                tool, params = "key_down", {"key": chosen}
                if features["fire"] and features["pointer"]:
                    tool, params = self._apply_pointer_fire(tool, params, viewport)
                return ReflexDecision(
                    tool=tool,
                    params=params,
                    action_vec=self._encode_action_vec(idx, num_slots, keys=keys, params=params, viewport=viewport),
                    action_idx=idx,
                    used_cem=False,
                    plan_score=0.0,
                )

        idx = self._step_counter % max(1, num_slots)
        tool, params = self._action_to_tool_call(
            idx, flags, use_sequence=False, obs_info=obs_info, viewport=viewport
        )
        if features["fire"] and features["pointer"]:
            tool, params = self._apply_pointer_fire(tool, params, viewport)
        return ReflexDecision(
            tool=tool,
            params=params,
            action_vec=self._encode_action_vec(idx, num_slots, keys=keys, params=params, viewport=viewport),
            action_idx=idx,
            used_cem=False,
            plan_score=0.0,
        )
