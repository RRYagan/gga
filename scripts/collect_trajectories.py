from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np

from src.data_engine.ring_buffer import SharedTrajectoryRingBuffer
from src.data_engine.zarr_writer import ZarrTrajectoryWriter


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect trajectories into Zarr v3 store.")
    parser.add_argument("--store", type=Path, default=Path("work/zarr_store/trajectories.zarr"))
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--steps-per-episode", type=int, default=32)
    parser.add_argument("--img-h", type=int, default=128)
    parser.add_argument("--img-w", type=int, default=128)
    parser.add_argument("--act-dim", type=int, default=32)
    parser.add_argument("--chunk-steps", type=int, default=64)
    args = parser.parse_args()

    img_shape = (args.img_h, args.img_w, 3)
    capacity = max(1024, args.episodes * args.steps_per_episode + 64)

    args.store.parent.mkdir(parents=True, exist_ok=True)
    writer = ZarrTrajectoryWriter(
        store_path=args.store,
        img_shape=img_shape,
        act_dim=args.act_dim,
        chunk_steps=args.chunk_steps,
    )

    try:
        with SharedTrajectoryRingBuffer(capacity=capacity, img_shape=img_shape, act_dim=args.act_dim) as ring:
            for ep in range(args.episodes):
                start_idx = ring.write_idx
                prev: np.ndarray | None = None
                for step in range(args.steps_per_episode):
                    frame = np.full(img_shape, (ep * 50 + step * 7) % 255, dtype=np.uint8)
                    delta = (
                        0.0
                        if prev is None
                        else float(np.mean(np.abs(frame.astype(np.float32) - prev.astype(np.float32))) / 255.0)
                    )
                    prev = frame
                    act = np.zeros((args.act_dim,), dtype=np.float32)
                    act[step % args.act_dim] = 1.0
                    ring.push(
                        frame_rgb=frame,
                        action_vec=act,
                        episode_id=ep,
                        valid=True,
                        pixel_delta=delta,
                    )
                end_idx = ring.write_idx
                writer.flush_range(ring, start_idx, end_idx)

        print(f"Wrote {args.episodes} episodes ({writer.total_rows} rows) to {args.store}")
    finally:
        writer.close()


if __name__ == "__main__":
    main()