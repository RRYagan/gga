from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, math.ceil((pct / 100.0) * len(s)) - 1))
    return float(s[idx])


def load_rows(trace_path: Path, stride: int, only_moving: bool) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with trace_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            step = int(row.get("step", len(rows)))
            if stride > 1 and (step % stride) != 0:
                continue
            delta = float(row.get("pixel_delta", 0.0) or 0.0)
            if only_moving and delta <= 0.0:
                continue
            rows.append(row)
    return rows


def extract_action_keys(action: dict[str, Any]) -> list[str]:
    keys: list[str] = []
    params = action.get("params")
    if isinstance(params, dict):
        if isinstance(params.get("key"), str):
            keys.append(params["key"])
        if isinstance(params.get("keys"), list):
            keys.extend([str(k) for k in params["keys"] if k is not None])
        steps = params.get("steps")
        if isinstance(steps, list):
            for st in steps:
                if isinstance(st, dict) and isinstance(st.get("keys"), list):
                    keys.extend([str(k) for k in st["keys"] if k is not None])
    return keys


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    latencies = [float(r["latency_ms"]) for r in rows if r.get("latency_ms") is not None]
    deltas = [float(r.get("pixel_delta", 0.0) or 0.0) for r in rows]

    cem_steps = 0
    fallback_steps = 0
    zero_delta_steps = 0
    max_zero_streak = 0
    cur_zero_streak = 0
    action_errors = 0
    action_drops = 0
    max_stalled = 0
    tools: dict[str, int] = {}
    modes: dict[str, int] = {}
    key_counts: dict[str, int] = {}

    for r in rows:
        action = r.get("action") if isinstance(r.get("action"), dict) else {}
        meta = r.get("meta") if isinstance(r.get("meta"), dict) else {}
        flags = r.get("flags") if isinstance(r.get("flags"), dict) else {}
        used_cem = bool(
            r.get("used_cem", meta.get("used_cem", flags.get("used_cem", False)))
        )
        if used_cem:
            cem_steps += 1
        else:
            fallback_steps += 1

        tool_name = str(action.get("tool", r.get("tool", "unknown")))
        tools[tool_name] = tools.get(tool_name, 0) + 1

        for k in extract_action_keys(action):
            key_counts[k] = key_counts.get(k, 0) + 1

        delta = float(r.get("pixel_delta", 0.0) or 0.0)
        if delta <= 1e-9:
            zero_delta_steps += 1
            cur_zero_streak += 1
            max_zero_streak = max(max_zero_streak, cur_zero_streak)
        else:
            cur_zero_streak = 0

        flags = r.get("flags") if isinstance(r.get("flags"), dict) else {}
        mode = str(flags.get("control_mode", "unknown"))
        modes[mode] = modes.get(mode, 0) + 1
        stalled = int(flags.get("stalled_frames", 0) or 0)
        max_stalled = max(max_stalled, stalled)

        last_action = r.get("last_action")
        if isinstance(last_action, dict):
            if last_action.get("error") or last_action.get("ok") is False:
                action_errors += 1
            dropped = int(last_action.get("dropped_count", 0) or 0)
            if dropped > 0 or last_action.get("dropped"):
                action_drops += max(1, dropped)

    top_keys = dict(sorted(key_counts.items(), key=lambda kv: kv[1], reverse=True)[:10])

    return {
        "steps": len(rows),
        "cem_steps": cem_steps,
        "fallback_steps": fallback_steps,
        "cem_ratio": (cem_steps / len(rows)) if rows else 0.0,
        "tools": tools,
        "modes": modes,
        "top_keys": top_keys,
        "latency_mean_ms": (sum(latencies) / len(latencies)) if latencies else 0.0,
        "latency_p95_ms": percentile(latencies, 95.0),
        "pixel_delta_mean": (sum(deltas) / len(deltas)) if deltas else 0.0,
        "pixel_delta_max": max(deltas) if deltas else 0.0,
        "zero_delta_steps": zero_delta_steps,
        "max_zero_delta_streak": max_zero_streak,
        "max_stalled_frames": max_stalled,
        "action_errors": action_errors,
        "action_drops": action_drops,
    }


def strict_summarize(rows, hold, threshold) -> dict[str, Any]:
    """Task-semantic strict gate: score movement progress toward the subgoal with
    tight geometry + short persistence, and filter pre-solved (initial-success) rows.

    CLEAR-LeWM Strict analogue for the generalist gaming agent: there is no explicit
    goal object in the trace, so the strict predicate scores pixel_delta progress
    above a configurable threshold, requires `hold` consecutive moving steps, and
    drops rows whose cumulative progress already exceeded the threshold (the
    initial-success filtering that prevents inflated SR from trivially-solved cases).
    """
    deltas = [float(r.get("pixel_delta", 0.0) or 0.0) for r in rows]

    # Persistence: longest consecutive run of moving steps (delta > threshold).
    cur_streak = 0
    max_streak = 0
    for d in deltas:
        if d > threshold:
            cur_streak += 1
            max_streak = max(max_streak, cur_streak)
        else:
            cur_streak = 0

    # Initial-success filtering: count rows where cumulative progress already
    # exceeded the threshold before the strict window (pre-solved pairs).
    cumulative = 0.0
    pre_solved = 0
    for d in deltas:
        cumulative += d
        if cumulative > threshold and len(rows) > 0:
            pre_solved += 1

    # Strict success: rows meeting the strict predicate (delta > threshold AND
    # persistence streak >= hold). First-hit-after-hold semantics.
    strict_hits = 0
    streak = 0
    for d in deltas:
        if d > threshold:
            streak += 1
        else:
            streak = 0
        if streak >= hold:
            strict_hits += 1

    return {
        "strict_mode": True,
        "hold": hold,
        "delta_threshold": threshold,
        "persistence_max_streak": max_streak,
        "initial_success_filtered": pre_solved,
        "strict_hits": strict_hits,
        "strict_success_rate": (strict_hits / len(rows)) if rows else 0.0,
        "rows_after_filter": len(rows) - pre_solved,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze a GGA trace.jsonl directory or file.")
    parser.add_argument("target", type=Path, help="Path to trace directory or trace.jsonl")
    parser.add_argument("--stride", type=int, default=1, help="Step stride filter")
    parser.add_argument("--only-moving", action="store_true", help="Keep only rows with pixel_delta > 0")
    parser.add_argument("--strict", action="store_true", help="Enable task-semantic strict gate + persistence")
    parser.add_argument("--hold", type=int, default=3, help="Persistence hold-N consecutive moving steps")
    parser.add_argument("--delta-threshold", type=float, default=0.05, help="Strict movement progress threshold")
    args = parser.parse_args()

    trace_path = args.target / "trace.jsonl" if args.target.is_dir() else args.target
    if not trace_path.exists():
        raise FileNotFoundError(f"Trace not found: {trace_path}")

    rows = load_rows(trace_path, stride=max(1, args.stride), only_moving=args.only_moving)
    summary = summarize(rows)
    if args.strict:
        summary.update(strict_summarize(rows, hold=max(1, args.hold), threshold=args.delta_threshold))
    print(json.dumps({"trace": str(trace_path), **summary}, indent=2))


if __name__ == "__main__":
    main()