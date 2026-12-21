"""Step 2 — per-episode telemetry.

Writes line-buffered JSONL step traces (`trace.jsonl`) and optional MP4
replays (`replay.mp4`) under `<trace_root>/<episode_tag>_<timestamp>/`.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def _normalize_last_action(last_action: Any) -> dict[str, Any] | None:
    """Convert prior-step action feedback into a JSON-friendly dict or None."""
    if last_action is None:
        return None
    if isinstance(last_action, dict):
        return dict(last_action) if last_action else None
    return {"value": last_action}


class PixelDeltaTracker:
    """Stateful normalized [0, 1] mean grayscale change between consecutive RGB frames.

    This is the single pixel-delta implementation: the controller owns one
    instance for stall detection and passes its value into TelemetryLogger; a
    standalone TelemetryLogger also owns one when the caller does not supply a
    precomputed delta.
    """

    def __init__(self) -> None:
        self._prev_gray: np.ndarray | None = None

    def reset(self) -> None:
        self._prev_gray = None

    def update(self, frame_rgb: np.ndarray) -> float:
        arr = np.asarray(frame_rgb)
        gray = (
            cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
            if arr.ndim == 3
            else arr.astype(np.uint8)
        )
        if self._prev_gray is None or self._prev_gray.shape != gray.shape:
            self._prev_gray = gray
            return 0.0
        diff = np.abs(gray.astype(np.float32) - self._prev_gray.astype(np.float32))
        delta = float(np.mean(diff) / 255.0)
        self._prev_gray = gray
        return delta


class TelemetryLogger:
    """Records per-step latency, pixel deltas, JSONL traces, and MP4 episode replays."""

    def __init__(
        self,
        trace_root: str | Path,
        episode_tag: str,
        save_video: bool = True,
        fps: float = 10.0,
    ) -> None:
        run_id = f"{episode_tag}_{int(time.time())}"
        self.ep_dir = Path(trace_root).expanduser().resolve() / run_id
        self.run_dir = self.ep_dir
        self.trace_dir = self.ep_dir
        self.ep_dir.mkdir(parents=True, exist_ok=True)

        self.trace_path = self.ep_dir / "trace.jsonl"
        self._jsonl_fp = open(self.trace_path, "w", encoding="utf-8", buffering=1)

        self.save_video = bool(save_video)
        self.fps = float(fps)
        self.replay_path = self.ep_dir / "replay.mp4"
        self._video_writer: cv2.VideoWriter | None = None
        self._video_warned = False
        self._delta_tracker = PixelDeltaTracker()
        self._closed = False

    def compute_pixel_delta(self, frame_rgb: np.ndarray) -> float:
        """Return normalized [0.0, 1.0] mean grayscale delta from the previous frame."""
        return self._delta_tracker.update(frame_rgb)

    def _append_video_frame(self, frame_rgb: np.ndarray) -> None:
        """Lazily initialize VideoWriter from frame dimensions and append BGR frame."""
        if not self.save_video or self._closed:
            return

        if frame_rgb.ndim != 3 or frame_rgb.shape[2] != 3:
            if not self._video_warned:
                logger.warning(
                    "Skipping video frame: expected (H, W, 3) RGB array, got %s",
                    frame_rgb.shape,
                )
                self._video_warned = True
            return

        h, w, _ = frame_rgb.shape
        if self._video_writer is None:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(self.replay_path), fourcc, self.fps, (w, h))
            if not writer.isOpened():
                writer.release()
                if not self._video_warned:
                    logger.warning(
                        "Failed to open VideoWriter at %s (%dx%d @ %.1f fps)",
                        self.replay_path,
                        w,
                        h,
                        self.fps,
                    )
                    self._video_warned = True
                self.save_video = False
                return
            self._video_writer = writer

        if self._video_writer is not None and self._video_writer.isOpened():
            self._video_writer.write(cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))

    def log_step(
        self,
        step: int,
        frame_rgb: np.ndarray,
        action_payload: Any,
        latency_ms: float,
        last_action: Any = None,
        flags_snapshot: dict[str, Any] | None = None,
        pixel_delta: float | None = None,
    ) -> float:
        """Append one step record, writing the MP4 frame and returning pixel delta.

        Pass the controller-computed ``pixel_delta`` to avoid recomputing it;
        when omitted (standalone logger use) the logger's own tracker computes it.
        """
        arr = np.asarray(frame_rgb)
        if pixel_delta is None:
            pixel_delta = self.compute_pixel_delta(arr)
        else:
            pixel_delta = float(pixel_delta)
        self._append_video_frame(arr)

        if not self._closed:
            record = {
                "step": int(step),
                "t_wall": round(time.time(), 4),
                "latency_ms": round(float(latency_ms), 2),
                "pixel_delta": round(pixel_delta, 5),
                "last_action": _normalize_last_action(last_action),
                "flags": flags_snapshot or {},
                "action": action_payload,
            }
            self._jsonl_fp.write(json.dumps(record, default=str) + "\n")

        return pixel_delta

    def close(self) -> None:
        """Release video writer and close JSONL trace file safely."""
        if self._closed:
            return
        self._closed = True

        if self._video_writer is not None:
            try:
                self._video_writer.release()
            finally:
                self._video_writer = None

        if not self._jsonl_fp.closed:
            self._jsonl_fp.close()

    def __enter__(self) -> "TelemetryLogger":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()