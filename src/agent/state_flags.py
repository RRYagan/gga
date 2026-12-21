"""Runtime state flags shared by System 1 and System 2 (placeholder).

Fields to model
---------------
- is_menu_or_gameover: static-frame detection plus VLM verdict.
- control_mode: menu / gameplay / dialog / unknown.
- allowed_keys and rejected_actions: learned from VLM controls text and from
  obs.last_action refusals (refused tools/keys must not repeat blindly).
- stalled_frames: pixel-delta below threshold for N consecutive steps.
- time_budget_tight: remaining_s below the configured planning reserve.
- online_adapt_enabled: whether System 2 may revise the plan mid-episode.
- current_subgoal_text: latest directive from System 2.

Lifecycle
---------
- Reset per game when obs.elapsed_s decreases, equals the last value with an
  empty last_action, when dropped entries include reload/relaunch, or when a
  published game_id/title changes.
- Keep the hard limits in view: 90 s per decision, 10 min per game, 15 min
  startup, 9 h notebook ceiling.
"""


from __future__ import annotations

from dataclasses import dataclass, field
import re
import threading
from typing import Any


@dataclass
class AgentStateFlags:
    """Explicit runtime flags shared across System 1 reflex, System 2 planner, and controller."""

    is_menu_or_gameover: bool = False
    control_mode: str = "active_play"
    allowed_keys: list[str] = field(default_factory=list)
    learned_keys: list[str] = field(default_factory=list)  # parsed from the protocol's controls text, no hardcoding
    rejected_actions: list[dict[str, Any]] = field(default_factory=list)
    stalled_frames: int = 0
    time_budget_tight: bool = False
    online_adapt_enabled: bool = True
    current_subgoal_text: str = "Explore environment, avoid hazards, and advance game objective."
    last_vlm_note: str = ""
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def record_pixel_delta(self, delta: float, stall_epsilon: float = 0.002) -> int:
        """Update stalled_frames counter from normalized frame-to-frame pixel delta."""
        with self._lock:
            if delta <= stall_epsilon:
                self.stalled_frames += 1
            else:
                self.stalled_frames = 0
            return self.stalled_frames

    def record_rejected_action(self, record: dict[str, Any]) -> None:
        """Record a refused, dropped, or overridden action from obs.last_action."""
        with self._lock:
            self.rejected_actions.append(record)
            if len(self.rejected_actions) > 128:
                self.rejected_actions = self.rejected_actions[-128:]

    def update_from_vlm(
        self,
        *,
        is_menu_or_gameover: bool | None = None,
        control_mode: str | None = None,
        allowed_keys: list[str] | None = None,
        subgoal_text: str | None = None,
        note: str | None = None,
    ) -> None:
        """Apply completed directives from System 2 asynchronously."""
        with self._lock:
            if is_menu_or_gameover is not None:
                self.is_menu_or_gameover = bool(is_menu_or_gameover)
            if control_mode:
                self.control_mode = str(control_mode)
            if allowed_keys is not None:
                self.allowed_keys = [str(k) for k in allowed_keys]
            if subgoal_text:
                self.current_subgoal_text = str(subgoal_text).strip()
            if note is not None:
                self.last_vlm_note = str(note).strip()

    def learn_controls_from_info(self, info: dict[str, Any]) -> None:
        """Configurator: parse the protocol's controls/description text into learned keys, no hardcoding.

        The game brief names its own controls (WASD, arrow keys, Space, Enter, click/mouse).
        This reads that text and stores the parsed key tokens so System 1 can act on the
        game's real control surface instead of a generic pool. Pointer/click hints are kept
        separate (System 1 handles them via its own pointer regex).
        """
        controls = str(info.get("controls", ""))
        description = str(info.get("description", ""))
        text = (controls + " " + description).lower()

        parsed: list[str] = []
        # WASD movement keys
        if re.search(r"\bwasd\b", text) or re.search(r"\bw\b.{0,30}\ba\b.{0,30}\bs\b.{0,30}\bd\b", text):
            parsed.extend(["W", "A", "S", "D"])
        # Arrow keys (the grid/steering surface for most games)
        if re.search(r"\barrow\b", text) or re.search(r"\barrow keys\b", text):
            parsed.extend(["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"])
        # Space / Enter (start, action, confirm)
        if re.search(r"\bspace\b", text):
            parsed.append("Space")
        if re.search(r"\benter\b", text):
            parsed.append("Enter")
        # Named single keys (z, x, r, etc.) mentioned in controls
        for key in ("z", "x", "r"):
            if re.search(r"\b" + re.escape(key) + r"\b", text):
                parsed.append(key)

        with self._lock:
            self.learned_keys = parsed
            # Merge learned keys into allowed_keys so _active_keys can use them.
            self.allowed_keys = list(self.allowed_keys) + [k for k in parsed if k not in self.allowed_keys]

    def set_budget_tight(self, tight: bool) -> None:
        with self._lock:
            self.time_budget_tight = bool(tight)

    def reset_for_episode(self) -> None:
        """Reset per-episode flags while preserving online_adapt_enabled."""
        with self._lock:
            self.is_menu_or_gameover = False
            self.control_mode = "active_play"
            self.allowed_keys = []
            self.learned_keys = []
            self.rejected_actions = []
            self.stalled_frames = 0
            self.time_budget_tight = False
            self.last_vlm_note = ""
            self.current_subgoal_text = (
                "Explore environment, avoid hazards, and advance game objective."
            )

    def snapshot(self) -> dict[str, Any]:
        """Return a thread-safe plain dict copy for telemetry and logging."""
        with self._lock:
            return {
                "is_menu_or_gameover": self.is_menu_or_gameover,
                "control_mode": self.control_mode,
                "allowed_keys": list(self.allowed_keys),
                "learned_keys": list(self.learned_keys),
                "rejected_count": len(self.rejected_actions),
                "stalled_frames": self.stalled_frames,
                "time_budget_tight": self.time_budget_tight,
                "online_adapt_enabled": self.online_adapt_enabled,
                "current_subgoal_text": self.current_subgoal_text,
                "last_vlm_note": self.last_vlm_note,
            }