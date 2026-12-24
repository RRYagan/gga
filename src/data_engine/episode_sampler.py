"""Episode-aware window sampler (placeholder).

Planned behaviour
-----------------
- Sample (s_t, a_t, s_{t+1:t+H}) windows with a configurable stride.
- Never cross an episode boundary; drop partial/invalid transitions.
- Return torch tensors (or numpy views for zero-copy reads) with deterministic
  shuffling seeded per epoch.
- Expose dataset statistics used by training: episode count, step count, action
  histogram, and latent-variance checks.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import zarr

from src.data_engine.ring_buffer import RingSnapshot
from src.data_engine.zarr_writer import ZarrTrajectoryWriter


def merge_zarr_stores(
    src_specs: list[tuple[Path, float]],
    dst_store: Path,
    img_shape: tuple[int, int, int] = (128, 128, 3),
    act_dim: int = 32,
    chunk_steps: int = 256,
) -> int:
    """Merge multiple Zarr v3 stores with non-overlapping episode_ids in meta[:, 0]."""
    writer = ZarrTrajectoryWriter(
        store_path=dst_store,
        img_shape=img_shape,
        act_dim=act_dim,
        chunk_steps=chunk_steps,
    )
    total_written = 0
    try:
        for store_path, ep_offset in src_specs:
            if not store_path.exists():
                continue
            try:
                root = zarr.open_group(str(store_path), mode="r", zarr_format=3)
            except Exception:
                root = zarr.open_group(str(store_path), mode="r")

            frames = np.asarray(root["frames"][:], dtype=np.uint8)
            actions = np.asarray(root["actions"][:], dtype=np.float32)
            meta = np.asarray(root["meta"][:], dtype=np.float32).copy()
            if frames.shape[0] == 0:
                continue

            meta[:, 0] = meta[:, 0] + float(ep_offset)
            for start in range(0, frames.shape[0], chunk_steps):
                end = min(start + chunk_steps, frames.shape[0])
                snap = RingSnapshot(
                    frames=frames[start:end],
                    actions=actions[start:end],
                    meta=meta[start:end],
                )
                total_written += writer.append_snapshot(snap)
    finally:
        writer.close()
    return total_written


@dataclass(frozen=True)
class TrajectoryWindow:
    """A single valid, non-leaky temporal window from a trajectory store."""

    start_idx: int
    episode_id: float
    survival_target: float
    frames: np.ndarray        # (T, H, W, C) uint8, where T = 1 + horizon
    actions: np.ndarray       # (T, A) float32
    meta: np.ndarray          # (T, 3) float32: [episode_id, valid, pixel_delta]
    s_t: np.ndarray           # (H, W, C) uint8 at start_idx
    a_t: np.ndarray           # (A,) float32 at start_idx
    s_future: np.ndarray      # (horizon, H, W, C) uint8: frames[1 : 1 + horizon]
    a_future: np.ndarray      # (horizon, A) float32: actions[1 : 1 + horizon]


class ZarrEpisodeSampler:
    """Samples strided (s_t, a_t, s_{t+1:t+H}) windows without crossing episodes."""

    def __init__(
        self,
        store_path: str | Path,
        horizon: int = 8,
        stride: int = 1,
        min_valid: float = 0.5,
        min_mean_delta: float = 0.0,
    ) -> None:
        if horizon < 1:
            raise ValueError("horizon must be >= 1")
        if stride < 1:
            raise ValueError("stride must be >= 1")

        self.store_path = Path(store_path).resolve()
        self.horizon = int(horizon)
        self.win_len = 1 + self.horizon
        self.stride = int(stride)
        self.min_valid = float(min_valid)
        self.min_mean_delta = float(min_mean_delta)

        try:
            self._root = zarr.open_group(str(self.store_path), mode="r", zarr_format=3)
        except Exception:
            self._root = zarr.open_group(str(self.store_path), mode="r")
        self._frames = self._root["frames"]
        self._actions = self._root["actions"]
        self._meta = self._root["meta"]

        meta_np = (
            np.asarray(self._meta[:], dtype=np.float32)
            if int(self._meta.shape[0]) > 0
            else np.empty((0, 5), dtype=np.float32)
        )
        # Stores collected before the 5-column schema fix carry only
        # [episode_id, valid, pixel_delta]. Pad reward/done with zeros so the
        # survival head still trains: there is no local reward signal, so the
        # targets remain heuristic proxies (motion/validity/flash/stall).
        if meta_np.shape[1] < 5:
            padded = np.zeros((meta_np.shape[0], 5), dtype=np.float32)
            padded[:, :meta_np.shape[1]] = meta_np
            meta_np = padded
        self.survival_targets: np.ndarray = self._compute_survival_targets(meta_np)
        self.valid_starts: np.ndarray = self._build_valid_starts(meta_np)

    def _compute_survival_targets(self, meta_np: np.ndarray) -> np.ndarray:
        """Compute a game-agnostic [0, 1] survival/progress score per step within episodes."""
        n_total = int(meta_np.shape[0])
        if n_total == 0:
            return np.empty((0,), dtype=np.float32)

        ep_ids = meta_np[:, 0]
        valid = meta_np[:, 1]
        deltas = np.maximum(0.0, meta_np[:, 2])
        reward = meta_np[:, 3]
        done = meta_np[:, 4]

        targets = np.ones((n_total,), dtype=np.float32)
        horizon_norm = float(max(1, self.horizon))

        # Split into contiguous episode blocks
        change_idx = np.flatnonzero(ep_ids[1:] != ep_ids[:-1]) + 1
        runs = np.split(np.arange(n_total, dtype=np.int64), change_idx)

        for run in runs:
            length = run.size
            if length == 0:
                continue
            r_valid = valid[run]
            r_deltas = deltas[run]

            pos_deltas = r_deltas[r_deltas > 1e-4]
            med_delta = float(np.median(pos_deltas)) if pos_deltas.size > 0 else 0.0

            # Zero-motion streak length within this episode
            zero_streak = 0
            stalled_mask = np.zeros((length,), dtype=bool)
            for idx in range(length):
                if r_deltas[idx] < 1e-4:
                    zero_streak += 1
                else:
                    zero_streak = 0
                if zero_streak >= 4:
                    stalled_mask[idx] = True

            # Sharp frame flash/reset spike relative to episode median motion
            flash_mask = (
                (r_deltas > max(0.25, 4.0 * med_delta))
                if med_delta > 0.0
                else np.zeros((length,), dtype=bool)
            )
            invalid_mask = r_valid < self.min_valid
            hazard = invalid_mask | stalled_mask | flash_mask

            # Distance to next hazard or episode end (end of episode is a terminal boundary)
            next_hazard_dist = np.full((length,), float(length), dtype=np.float32)
            next_dist = float(length)
            for idx in range(length - 1, -1, -1):
                if hazard[idx]:
                    next_dist = 0.0
                else:
                    next_dist = min(float(length - idx), next_dist + 1.0)
                next_hazard_dist[idx] = next_dist

            ep_scores = np.minimum(1.0, next_hazard_dist / horizon_norm)
            dead_step = r_deltas < 1e-4
            ep_scores = np.where(dead_step, ep_scores * 0.25, ep_scores)
            ep_scores = np.where(invalid_mask, 0.0, ep_scores)
            
            # Add reward contribution per-step
            r_reward = reward[run]
            ep_scores = ep_scores + r_reward * 0.5
            
            # Multiply by done factor (terminal steps get lower score)
            r_done = done[run]
            ep_scores = np.where(r_done > 0.5, ep_scores * 0.5, ep_scores)
            
            # Clip to [0,1] within the run
            ep_scores = np.clip(ep_scores, 0.0, 1.0)
            
            targets[run] = ep_scores.astype(np.float32)

        return np.clip(targets, 0.0, 1.0)

    def _build_valid_starts(self, meta_np: np.ndarray | None = None) -> np.ndarray:
        """Scan meta array and return valid strided window start indices."""
        if meta_np is None:
            meta_np = (
                np.asarray(self._meta[:], dtype=np.float32)
                if int(self._meta.shape[0]) > 0
                else np.empty((0, 5), dtype=np.float32)
            )
        n_total = int(meta_np.shape[0])
        if n_total < self.win_len:
            return np.empty((0,), dtype=np.int64)

        ep_ids = meta_np[:, 0]
        valid = meta_np[:, 1]
        deltas = meta_np[:, 2]

        step_ok = valid >= self.min_valid
        same_ep_next = (ep_ids[1:] == ep_ids[:-1]) & step_ok[1:] & step_ok[:-1]

        prefix = np.concatenate(([0], np.cumsum(same_ep_next.astype(np.int64))))
        max_start = n_total - self.win_len
        candidates = np.arange(0, max_start + 1, self.stride, dtype=np.int64)

        needed_links = self.win_len - 1
        actual_links = prefix[candidates + needed_links] - prefix[candidates]
        mask = (actual_links == needed_links) & step_ok[candidates]

        if self.min_mean_delta > 0.0 and candidates.size > 0:
            delta_prefix = np.concatenate(([0.0], np.cumsum(deltas, dtype=np.float64)))
            win_delta_sum = delta_prefix[candidates + self.win_len] - delta_prefix[candidates]
            mask &= (win_delta_sum / self.win_len) >= self.min_mean_delta

        return candidates[mask]

    def __len__(self) -> int:
        return int(self.valid_starts.shape[0])

    def get_window(self, index: int) -> TrajectoryWindow:
        """Fetch the i-th valid window as a TrajectoryWindow."""
        n_valid = len(self)
        if index < 0:
            index += n_valid
        if index < 0 or index >= n_valid:
            raise IndexError(f"Window index {index} out of range for {n_valid} valid windows")

        start = int(self.valid_starts[index])
        end = start + self.win_len

        frames = np.asarray(self._frames[start:end], dtype=np.uint8)
        actions = np.asarray(self._actions[start:end], dtype=np.float32)
        meta = np.asarray(self._meta[start:end], dtype=np.float32)
        surv_val = (
            float(self.survival_targets[start])
            if start < self.survival_targets.shape[0]
            else 1.0
        )

        return TrajectoryWindow(
            start_idx=start,
            episode_id=float(meta[0, 0]),
            survival_target=surv_val,
            frames=frames,
            actions=actions,
            meta=meta,
            s_t=frames[0],
            a_t=actions[0],
            s_future=frames[1:],
            a_future=actions[1:],
        )

    def sample_batch(self, batch_size: int, rng: np.random.Generator | None = None) -> dict[str, np.ndarray]:
        """Sample a random batch of windows stacked along axis 0."""
        if len(self) == 0:
            raise RuntimeError("No valid windows available in Zarr store")
        rng = rng or np.random.default_rng()
        replace = batch_size > len(self)
        chosen = rng.choice(len(self), size=batch_size, replace=replace)
        windows = [self.get_window(int(i)) for i in chosen]

        return {
            "start_idx": np.array([w.start_idx for w in windows], dtype=np.int64),
            "episode_id": np.array([w.episode_id for w in windows], dtype=np.float32),
            "survival_target": np.array([w.survival_target for w in windows], dtype=np.float32),
            "frames": np.stack([w.frames for w in windows], axis=0),          # (B, T, H, W, C)
            "actions": np.stack([w.actions for w in windows], axis=0),        # (B, T, A)
            "s_t": np.stack([w.s_t for w in windows], axis=0),                # (B, H, W, C)
            "a_t": np.stack([w.a_t for w in windows], axis=0),                # (B, A)
            "s_future": np.stack([w.s_future for w in windows], axis=0),      # (B, H_fut, H, W, C)
            "a_future": np.stack([w.a_future for w in windows], axis=0),      # (B, H_fut, A)
        }