"""Root-level agent.py entrypoint expected by gga.runner / GGAInferenceServer.

The implementation lives in submission.py; this shim exposes the `Agent` class
for local runner calls such as:

    python -m gga.runner --game asteroid_capitalist --agent agent.py --minutes 1
"""
from __future__ import annotations

from submission import Agent, GGAAgentWrapper

__all__ = ["Agent", "GGAAgentWrapper"]
