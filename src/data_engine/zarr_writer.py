"""Asynchronous Zarr v3 writer (placeholder).

Planned behaviour
-----------------
- Drain completed ring-buffer slices in order on a background thread while the
  real-time episode keeps writing.
- Write frames, actions, rewards/done flags, episode ids, and step metadata to
  chunked Zarr v3 arrays under work/zarr_store/<dataset>/.
- Chunk shapes must keep strided window sampling cheap (time-major chunks).
- Keep episode boundaries explicit so the sampler never crosses one.
- fsync and close cleanly on stop; report a manifest (games, episodes, steps,
  fps, seed) next to the store.
"""
from __future__ import annotations

from pathlib import Path
import threading
import zarr

from .ring_buffer import RingSnapshot, SharedTrajectoryRingBuffer


class ZarrTrajectoryWriter:
    """Appends trajectory windows into chunked Zarr v3 arrays (zarr_format=3) on disk."""

    def __init__(
        self,
        store_path: str | Path,
        img_shape: tuple[int, int, int] = (128, 128, 3),
        act_dim: int = 32,
        chunk_steps: int = 256,
    ) -> None:
        self.store_path = Path(store_path).resolve()
        self.store_path.mkdir(parents=True, exist_ok=True)
        self.img_shape = (int(img_shape[0]), int(img_shape[1]), int(img_shape[2]))
        self.act_dim = int(act_dim)
        self.chunk_steps = max(1, int(chunk_steps))
        self._io_lock = threading.Lock()
        self._root = zarr.open_group(str(self.store_path), mode="a", zarr_format=3)

    def _ensure_arrays(self, n_add: int) -> tuple[zarr.Array, zarr.Array, zarr.Array]:
        """Create Zarr v3 arrays if absent, or expand existing arrays along axis 0."""
        if "frames" not in self._root:
            frames_arr = self._root.create_array(
                "frames",
                shape=(n_add, *self.img_shape),
                chunks=(self.chunk_steps, *self.img_shape),
                dtype="uint8",
            )
            actions_arr = self._root.create_array(
                "actions",
                shape=(n_add, self.act_dim),
                chunks=(self.chunk_steps, self.act_dim),
                dtype="float32",
            )
            meta_arr = self._root.create_array(
                "meta",
                shape=(n_add, 3),
                chunks=(self.chunk_steps, 3),
                dtype="float32",
            )
            return frames_arr, actions_arr, meta_arr

        frames_arr = self._root["frames"]
        actions_arr = self._root["actions"]
        meta_arr = self._root["meta"]

        old_len = frames_arr.shape[0]
        new_len = old_len + n_add
        frames_arr.resize((new_len, *self.img_shape))
        actions_arr.resize((new_len, self.act_dim))
        meta_arr.resize((new_len, 3))
        return frames_arr, actions_arr, meta_arr

    def append_snapshot(self, snap: RingSnapshot) -> int:
        """Append a chronological RingSnapshot and return the number of written steps."""
        n_add = int(snap.frames.shape[0])
        if n_add == 0:
            return 0

        with self._io_lock:
            frames_arr, actions_arr, meta_arr = self._ensure_arrays(n_add)
            start = frames_arr.shape[0] - n_add
            end = frames_arr.shape[0]
            frames_arr[start:end] = snap.frames
            actions_arr[start:end] = snap.actions
            meta_arr[start:end] = snap.meta
            return n_add

    def flush_range(self, ring: SharedTrajectoryRingBuffer, start_global: int, end_global: int) -> int:
        """Read [start_global, end_global) from `ring` and append to the Zarr v3 store."""
        snap = ring.read_range(start_global, end_global)
        return self.append_snapshot(snap)

    @property
    def total_rows(self) -> int:
        with self._io_lock:
            if "frames" not in self._root:
                return 0
            return int(self._root["frames"].shape[0])

    def close(self) -> None:
        with self._io_lock:
            store = getattr(self._root, "store", None)
            if store is not None and hasattr(store, "close"):
                store.close()