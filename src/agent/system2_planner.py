"""System 2 — asynchronous VLM planner (placeholder).

Planned behaviour
-----------------
- Background thread/process calling a local VLM: llama-server on
  127.0.0.1:8080 locally (4-bit, bounded context); a localhost model server is
  also allowed on Kaggle. There is no internet during evaluation.
- Input: downscaled screenshot, game description/controls from obs.info, recent
  action history, and current flags.
- Output: menu/game-over verdict, valid controls, and a short sub-goal text.
- Publish immutable results for System 1 to consume on a later tick; never block
  the 200 ms loop.
- Trigger on episode start, periodically (config interval), and after stalls.
- Budget: queries must fit the 90 s decision cap with margin; cancel/ignore
  stale answers when the game restarts.
"""
from __future__ import annotations

import base64
from dataclasses import dataclass
import io
import json
import queue
import threading
import time
from typing import Any

import httpx
import numpy as np
from PIL import Image

from .state_flags import AgentStateFlags


@dataclass
class VLMDirective:
    """Parsed high-level guidance returned by System 2."""

    is_menu_or_gameover: bool
    control_mode: str
    allowed_keys: list[str]
    subgoal_text: str
    raw_text: str = ""
    latency_ms: float = 0.0
    available: bool = True


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _parse_vlm_json(content: str, fallback_subgoal: str) -> VLMDirective:
    """Extract JSON directive from VLM text response safely."""
    text = content.strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            data = json.loads(text[start : end + 1])
            return VLMDirective(
                is_menu_or_gameover=_as_bool(data.get("is_menu_or_gameover", False)),
                control_mode=str(data.get("control_mode", "active_play")),
                allowed_keys=[str(k) for k in data.get("allowed_keys", []) if isinstance(k, (str, int))],
                subgoal_text=str(data.get("subgoal_text") or fallback_subgoal).strip(),
                raw_text=text,
            )
        except json.JSONDecodeError:
            pass

    line = text.splitlines()[0].strip() if text else fallback_subgoal
    return VLMDirective(
        is_menu_or_gameover=False,
        control_mode="active_play",
        allowed_keys=[],
        subgoal_text=line[:240] or fallback_subgoal,
        raw_text=text,
    )


def _resize_pil(pil_img: Image.Image, max_side: int) -> Image.Image:
    w, h = pil_img.size
    if max(w, h) <= max_side:
        return pil_img
    scale = max_side / float(max(w, h))
    return pil_img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.BILINEAR)


def _frame_to_pil(frame: np.ndarray, max_side: int = 512) -> Image.Image:
    arr = np.asarray(frame, dtype=np.uint8)
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=-1)
    elif arr.shape[-1] == 4:
        arr = arr[:, :, :3]
    return _resize_pil(Image.fromarray(arr, mode="RGB"), max_side)


def _build_vlm_image(frame: np.ndarray, history: list[Any] | None) -> Image.Image:
    """Build one image: earlier history tiles on the left, current frame on the right."""
    current = _frame_to_pil(frame, max_side=512)
    tiles: list[Image.Image] = []
    for entry in (history or [])[-3:]:
        jpeg = entry[1] if isinstance(entry, (list, tuple)) and len(entry) == 2 else None
        if not isinstance(jpeg, (bytes, bytearray)):
            continue
        try:
            with Image.open(io.BytesIO(bytes(jpeg))) as im:
                tiles.append(_resize_pil(im.convert("RGB"), 192))
        except Exception:
            continue
    if not tiles:
        return current

    target_h = 160
    resized: list[Image.Image] = []
    for tile in tiles + [current]:
        w, h = tile.size
        new_w = max(1, int(w * target_h / max(1, h)))
        resized.append(tile.resize((new_w, target_h), Image.BILINEAR))
    gap = 4
    sheet = Image.new("RGB", (sum(im.width for im in resized) + gap * (len(resized) - 1), target_h), (0, 0, 0))
    x = 0
    for im in resized:
        sheet.paste(im, (x, 0))
        x += im.width + gap
    return sheet


class AsyncVLMPlanner:
    """Asynchronous System-2 VLM planner running on a background worker thread."""

    def __init__(
        self,
        flags: AgentStateFlags,
        endpoint: str = "http://127.0.0.1:8080/v1/chat/completions",
        model: str = "qwen2.5-vl",
        timeout_s: float = 2.0,
        refresh_interval_steps: int = 50,
        stall_threshold_steps: int = 10,
    ) -> None:
        self.flags = flags
        self.endpoint = endpoint
        self.model = model
        self.timeout_s = float(timeout_s)
        self.refresh_interval_steps = max(1, int(refresh_interval_steps))
        self.stall_threshold_steps = max(1, int(stall_threshold_steps))

        self._jobs: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=2)
        self._results: queue.Queue[VLMDirective] = queue.Queue(maxsize=16)
        self._stop_event = threading.Event()
        self._busy = False
        self._busy_lock = threading.Lock()
        self._last_trigger_step = -10**9
        self._worker = threading.Thread(target=self._worker_loop, name="System2-VLM", daemon=True)
        self._worker.start()

    def should_trigger(self, step_idx: int, stalled_frames: int, force: bool = False) -> bool:
        if force:
            return True
        if step_idx == 0:
            return True
        if stalled_frames >= self.stall_threshold_steps and (step_idx - self._last_trigger_step) >= 5:
            return True
        if (step_idx - self._last_trigger_step) >= self.refresh_interval_steps:
            return True
        return False

    def submit(
        self,
        step_idx: int,
        frame: np.ndarray,
        game_info: dict[str, Any] | None = None,
        force: bool = False,
        recent_actions: list[str] | None = None,
        history: list[tuple[float, bytes]] | None = None,
    ) -> bool:
        """Queue a non-blocking VLM request if due and worker is idle."""
        snap = self.flags.snapshot()
        if not self.should_trigger(step_idx, snap["stalled_frames"], force=force):
            return False

        with self._busy_lock:
            if self._busy:
                return False
            self._busy = True
            self._last_trigger_step = step_idx

        payload = {
            "step_idx": step_idx,
            "frame": np.array(frame, copy=True),
            "game_info": dict(game_info or {}),
            "state": snap,
            "recent_actions": list(recent_actions or [])[-8:],
            "history": list(history or [])[-3:],
        }
        try:
            self._jobs.put_nowait(payload)
            return True
        except queue.Full:
            with self._busy_lock:
                self._busy = False
            return False

    def poll_latest(self) -> VLMDirective | None:
        """Drain any completed VLM directives and apply the newest one to flags."""
        latest: VLMDirective | None = None
        while True:
            try:
                latest = self._results.get_nowait()
            except queue.Empty:
                break

        if latest is not None:
            if latest.available:
                self.flags.update_from_vlm(
                    is_menu_or_gameover=latest.is_menu_or_gameover,
                    control_mode=latest.control_mode,
                    allowed_keys=latest.allowed_keys if latest.allowed_keys else None,
                    subgoal_text=latest.subgoal_text,
                    note=f"vlm:{latest.latency_ms:.0f}ms",
                )
            else:
                # No VLM server / failed call: leave menu and control flags untouched
                # instead of treating frame stalls as a menu (animated menus stall too).
                self.flags.update_from_vlm(note=f"vlm-unavailable:{latest.raw_text}")
        return latest

    def _call_vlm(self, job: dict[str, Any]) -> VLMDirective:
        t0 = time.perf_counter()
        state = job.get("state", {})
        fallback = state.get("current_subgoal_text", "")
        info = job.get("game_info") or {}
        recent_actions = job.get("recent_actions") or []
        history = job.get("history") or []
        pil_img = _build_vlm_image(job["frame"], history)
        buf = io.BytesIO()
        pil_img.save(buf, format="JPEG", quality=75)
        b64_img = base64.b64encode(buf.getvalue()).decode("ascii")
        prompt = (
            "You are a real-time game planner. Inspect the frame (the rightmost tile is the "
            "current frame, earlier tiles are history) and reply ONLY with JSON:\n"
            '{"is_menu_or_gameover": bool, "control_mode": "menu_nav"|"active_play", '
            '"allowed_keys": ["ArrowUp","ArrowDown","ArrowLeft","ArrowRight","Space","Enter"], '
            '"subgoal_text": "short concrete objective"}\n'
            f"Game info: title={info.get('title', 'unknown')}, genre={info.get('genre', 'unknown')}, "
            f"description={info.get('description', '')}\n"
            f"controls={info.get('controls', '')}\n"
            f"elapsed_s={state.get('elapsed_s', 'unknown')}, stalled={state.get('stalled_frames', 0)}, "
            f"remaining_s={info.get('remaining_s', 'unknown')}\n"
            f"current_subgoal={fallback}\n"
            f"recent_actions={json.dumps(recent_actions)[:500]}"
        )
        body = {
            "model": self.model,
            "temperature": 0.1,
            "max_tokens": 180,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"}},
                    ],
                }
            ],
        }
        try:
            with httpx.Client(timeout=self.timeout_s) as client:
                resp = client.post(self.endpoint, json=body)
                resp.raise_for_status()
                data = resp.json()
            content = data["choices"][0]["message"]["content"]
            directive = _parse_vlm_json(content, fallback)
        except Exception as exc:
            # Offline / server-down: mark unavailable so poll_latest leaves flags unchanged.
            directive = VLMDirective(
                is_menu_or_gameover=False,
                control_mode="active_play",
                allowed_keys=[],
                subgoal_text=fallback,
                raw_text=f"unavailable:{type(exc).__name__}",
                available=False,
            )
        directive.latency_ms = (time.perf_counter() - t0) * 1000.0
        return directive

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                job = self._jobs.get(timeout=0.05)
            except queue.Empty:
                continue
            try:
                directive = self._call_vlm(job)
                try:
                    self._results.put_nowait(directive)
                except queue.Full:
                    pass
            finally:
                with self._busy_lock:
                    self._busy = False

    def close(self, timeout_s: float = 1.0) -> None:
        self._stop_event.set()
        self._worker.join(timeout=timeout_s)