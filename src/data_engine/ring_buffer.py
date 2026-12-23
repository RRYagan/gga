"""Shared-memory ring buffer over system RAM (placeholder).

Planned behaviour
-----------------
- Pre-allocate shared-memory arrays sized from configs/*.yaml: resized frames
  (uint8), action vectors (float32), episode ids, validity flags, and per-step
  metadata.
- Writer stores at write_idx % capacity with no cross-process serialization
  copies; readers see ordered slices and a stable snapshot while the writer runs.
- Handle wrap-around: a slice crossing the end is split; readers never observe
  a partially written slot (published index lags the write index).
- On exit, close and unlink every shared-memory segment exactly once.

Budget note
-----------
The 64 GB host RAM budget covers the ring buffer, the Zarr flush queue, and the
OS page cache; capacity is a config value, not a constant.
"""

from __future__ import annotations

from dataclasses import dataclass
from multiprocessing import shared_memory
import threading
import uuid
import numpy as np


@dataclass(frozen=True)
class RingSnapshot:
    """Contiguous view of the most recent `count` entries in chronological order."""

    frames: np.ndarray   # (N, H, W, C) uint8
    actions: np.ndarray  # (N, A) float32
    meta: np.ndarray     # (N, 5) float32 -> [episode_id, valid, pixel_delta, reward, done]


class SharedTrajectoryRingBuffer:
    """
    Fixed-capacity shared-memory ring buffer in host RAM for zero-copy step capture.
    Metadata columns: [episode_id, valid (0.0 or 1.0), pixel_delta].
    """

    def __init__(
        self,
        capacity: int = 65536,
        img_shape: tuple[int, int, int] = (128, 128, 3),
        act_dim: int = 32,
        name_prefix: str | None = None,
    ) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        if act_dim <= 0:
            raise ValueError("act_dim must be positive")

        self.capacity = int(capacity)
        self.img_shape = (int(img_shape[0]), int(img_shape[1]), int(img_shape[2]))
        self.act_dim = int(act_dim)

        tag = name_prefix or f"gga_ring_{uuid.uuid4().hex[:8]}"
        self.shm_names = {
            "frames": f"{tag}_frames",
            "actions": f"{tag}_actions",
            "meta": f"{tag}_meta",
        }

        frame_bytes = self.capacity * int(np.prod(self.img_shape)) * np.dtype(np.uint8).itemsize
        action_bytes = self.capacity * self.act_dim * np.dtype(np.float32).itemsize
        meta_bytes = self.capacity * 5 * np.dtype(np.float32).itemsize

        self._lock = threading.Lock()
        self._closed = False
        self.write_idx = 0
        self.count = 0

        self._shm_frames = shared_memory.SharedMemory(name=self.shm_names["frames"], create=True, size=frame_bytes)
        self._shm_actions = shared_memory.SharedMemory(name=self.shm_names["actions"], create=True, size=action_bytes)
        self._shm_meta = shared_memory.SharedMemory(name=self.shm_names["meta"], create=True, size=meta_bytes)

        self.frames = np.ndarray((self.capacity, *self.img_shape), dtype=np.uint8, buffer=self._shm_frames.buf)
        self.actions = np.ndarray((self.capacity, self.act_dim), dtype=np.float32, buffer=self._shm_actions.buf)
        self.meta = np.ndarray((self.capacity, 5), dtype=np.float32, buffer=self._shm_meta.buf)

    def push(
        self,
        frame_rgb: np.ndarray,
        action_vec: np.ndarray,
        episode_id: int,
        valid: bool = True,
        pixel_delta: float = 0.0,
        reward: float = 0.0,
        done: bool = False,
    ) -> int:
        """Append one transition at write_idx % capacity and return its global step index."""
        frame_arr = np.asarray(frame_rgb, dtype=np.uint8)
        if frame_arr.shape != self.img_shape:
            raise ValueError(f"Expected frame shape {self.img_shape}, got {frame_arr.shape}")

        act_arr = np.asarray(action_vec, dtype=np.float32).reshape(-1)
        if act_arr.shape[0] != self.act_dim:
            raise ValueError(f"Expected action vector length {self.act_dim}, got {act_arr.shape[0]}")

        with self._lock:
            if self._closed:
                raise RuntimeError("Cannot push to a closed SharedTrajectoryRingBuffer")

            slot = self.write_idx % self.capacity
            self.frames[slot] = frame_arr
            self.actions[slot] = act_arr
            self.meta[slot, 0] = float(episode_id)
            self.meta[slot, 1] = 1.0 if valid else 0.0
            self.meta[slot, 2] = float(pixel_delta)
            self.meta[slot, 3] = float(reward)
            self.meta[slot, 4] = 1.0 if done else 0.0

            current_idx = self.write_idx
            self.write_idx += 1
            self.count = min(self.count + 1, self.capacity)
            return current_idx

    def read_range(self, start_global: int, end_global: int) -> RingSnapshot:
        """Return chronological arrays for global indices [start_global, end_global)."""
        with self._lock:
            earliest_global = max(0, self.write_idx - self.count)
            clamped_start = max(earliest_global, int(start_global))
            clamped_end = min(self.write_idx, int(end_global))
            if clamped_end <= clamped_start:
                empty_n = 0
                return RingSnapshot(
                    frames=np.empty((empty_n, *self.img_shape), dtype=np.uint8),
                    actions=np.empty((empty_n, self.act_dim), dtype=np.float32),
                    meta=np.empty((empty_n, 5), dtype=np.float32),
                )

            indices = np.arange(clamped_start, clamped_end, dtype=np.int64) % self.capacity
            return RingSnapshot(
                frames=self.frames[indices].copy(),
                actions=self.actions[indices].copy(),
                meta=self.meta[indices].copy(),
            )

    def read_latest(self, n_steps: int) -> RingSnapshot:
        """Return up to the most recent `n_steps` transitions in chronological order."""
        with self._lock:
            end = self.write_idx
            start = max(end - self.count, end - max(0, int(n_steps)))
        return self.read_range(start, end)

    def close(self) -> None:
        """Close and unlink all shared-memory segments safely."""
        with self._lock:
            if self._closed:
                return
            self._closed = True

            # Detach NumPy views before closing shared memory buffers
            self.frames = None  # type: ignore[assignment]
            self.actions = None  # type: ignore[assignment]
            self.meta = None  # type: ignore[assignment]

            for shm in (self._shm_frames, self._shm_actions, self._shm_meta):
                try:
                    shm.close()
                finally:
                    try:
                        shm.unlink()
                    except FileNotFoundError:
                        pass

    def __enter__(self) -> "SharedTrajectoryRingBuffer":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()