#!/usr/bin/env python3
"""Lightweight dashboard: view training/test/race data from work artifacts."""

import json
from pathlib import Path
from datetime import datetime

REPO_ROOT = Path(__file__).resolve().parents[1]

def load_race_episodes():
    """Load episode.json from work/runs/all/<game>."""
    episodes = {}
    for game in ["asteroid_capitalist", "blarglike", "cavebots", "off_line"]:
        ep_path = REPO_ROOT / "work/runs/all" / game / "episode.json"
        if ep_path.exists():
            episodes[game] = json.loads(ep_path.read_text())
    return episodes

def load_trace_summaries():
    """Load trace summaries from work/traces."""
    summaries = {}
    for trace_dir in sorted((REPO_ROOT / "work/traces").glob("*_ep*")):
        trace_path = trace_dir / "trace.jsonl"
        if trace_path.exists():
            rows = [json.loads(l) for l in trace_path.open() if l.strip()]
            # simple summary: steps, tools, latency mean/p95
            lat = [float(r.get("latency_ms", 0.0)) for r in rows]
            tools = {}
            for r in rows:
                a = r.get("action") or {}
                tool = str(a.get("tool", "?"))
                tools[tool] = tools.get(tool, 0) + 1
            latencies = sorted(lat)
            if latencies:
                p95 = latencies[min(len(latencies)-1, int(0.95*len(latencies)))]
            else:
                p95 = 0.0
            summaries[trace_dir.name] = {
                "steps": len(rows),
                "tools": tools,
                "latency_mean": sum(lat) / len(lat) if lat else 0.0,
                "latency_p95": p95,
            }
    return summaries

def load_checkpoints():
    """Load checkpoint info from work/checkpoints."""
    ckpts = {}
    for ckpt_path in (REPO_ROOT / "work/checkpoints").glob("*.pt"):
        ckpts[ckpt_path.name] = {
            "size_mb": ckpt_path.stat().st_size / (1024*1024),
            "mtime": datetime.fromtimestamp(ckpt_path.stat().st_mtime).strftime("%Y-%m-%d %H:%M"),
        }
    return ckpts

def generate_html_dashboard():
    """Generate a lightweight HTML dashboard page."""
    html = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>GGA Dashboard</title>
<style>
body { font-family: monospace; background: #000; color: #ccc; margin: 20px; }
table { border-collapse: collapse; margin: 10px 0; }
td, th { padding: 5px 10px; border: 1px solid #333; }
.section { margin: 20px 0; }
h2 { color: #8f0; }
</style>
</head>
<body>
<h1>GGA Agent Dashboard</h1>

<div class="section">
<h2>Race Episodes</h2>
<table>
"""
    # Add race episode data
    episodes = load_race_episodes()
    for game, ep in episodes.items():
        html += f"<tr><td>{game}</td><td>steps={ep.get('steps', 0)}</td><td>status={ep.get('status', '?')}</td><td>score={ep.get('score', 'null')}</td></tr>\n"
    html += "</table></div>\n"

    # Add trace summaries
    html += """<div class="section">
<h2>Trace Summaries</h2>
<table>
"""
    summaries = load_trace_summaries()
    for name, summary in list(summaries.items())[:10]:  # limit to 10
        html += f"<tr><td>{name}</td><td>steps={summary['steps']}</td><td>latency_mean={summary['latency_mean']:.2f}ms</td><td>latency_p95={summary['latency_p95']:.2f}ms</td></tr>\n"
    html += "</table></div>\n"

    # Add checkpoints
    html += """<div class="section">
<h2>Checkpoints</h2>
<table>
"""
    ckpts = load_checkpoints()
    for name, info in ckpts.items():
        html += f"<tr><td>{name}</td><td>size={info['size_mb']:.1f}MB</td><td>mtime={info['mtime']}</td></tr>\n"
    html += "</table></div>\n"

    html += """</body>
</html>
"""
    return html

def main():
    dashboard_html = generate_html_dashboard()
    out_path = REPO_ROOT / "work/dashboard.html"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(dashboard_html, encoding="utf-8")
    print(f"Dashboard written to {out_path}")
    print(f"Open in browser: file://{out_path}")

if __name__ == "__main__":
    main()