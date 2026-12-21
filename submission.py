"""Competition entrypoint: config, world model loading, wrapper, and Agent.

This module is the single owner of:
- config loading and checkpoint resolution,
- LeWM encoder/predictor/survival-head construction, checkpoint loading, and
  the startup CEM warmup,
- the harness-facing ``GGAAgentWrapper`` around ``DualSpeedController``, and
- the competition ``Agent`` entrypoint loaded by the official
  ``kaggle_evaluation.gga.gga_inference_server.GGAInferenceServer``.

``scripts/run_local_games.py`` and ``scripts/profile_latency.py`` reuse this
module instead of rebuilding a parallel agent stack.

When executed as a script, ``main()`` starts the official inference server from
the competition kit. Evaluation is offline; only localhost model servers are
reachable.
"""
from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent
INPUT_DIR = REPO_ROOT / "input"
for p in (str(REPO_ROOT), str(INPUT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch

from gga.protocol import Action
from src.agent.controller import DualSpeedController
from src.agent.state_flags import AgentStateFlags
from src.agent.system1_reflex import System1Reflex
from src.agent.system2_planner import AsyncVLMPlanner
from src.env_setup import setup_environment
from src.world_model.cem_planner import LatentCEMPlanner
from src.world_model.encoder import LeWMEncoder
from src.world_model.predictor import CausalLatentPredictor, SurvivalValueHead


_ENVIRONMENT_READY = False


def _ensure_environment() -> None:
    """Bootstrap paths/browser/display env once, before the agent is built."""
    global _ENVIRONMENT_READY
    if _ENVIRONMENT_READY:
        return
    env_cfg = setup_environment()
    if env_cfg.xvfb_proc is not None and env_cfg.xvfb_proc.poll() is None:
        env_cfg.xvfb_proc.terminate()
    _ENVIRONMENT_READY = True


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    if config_path is not None:
        p = Path(config_path)
    elif os.environ.get("GGA_CONFIG"):
        p = Path(os.environ["GGA_CONFIG"])
    elif Path("/kaggle/input").exists():
        p = REPO_ROOT / "configs/kaggle_96gb.yaml"
    else:
        p = REPO_ROOT / "configs/local_12gb.yaml"

    if p.exists():
        with p.open("r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


def _resolve_checkpoint_path(cfg: dict[str, Any]) -> Path | None:
    wm_cfg = cfg.get("world_model", {}) or {}
    raw_candidates: list[Any] = [
        os.environ.get("GGA_LEWM_CHECKPOINT"),
        wm_cfg.get("checkpoint"),
        REPO_ROOT / "work/checkpoints/lewm_multigame_surv.pt",
        REPO_ROOT / "work/checkpoints/lewm_latest.pt",
        Path("/kaggle/working/checkpoints/lewm_multigame_surv.pt"),
        Path("/kaggle/working/checkpoints/lewm_latest.pt"),
    ]
    for raw in raw_candidates:
        if not raw:
            continue
        p = Path(str(raw)).expanduser()
        if not p.is_absolute():
            for base in (REPO_ROOT, Path.cwd()):
                candidate = base / p
                if candidate.is_file():
                    return candidate
        if p.is_file():
            return p
    return None


def _load_compatible_state(model: torch.nn.Module, state_dict: dict[str, Any]) -> int:
    target_state = model.state_dict()
    filtered = {
        k: v
        for k, v in state_dict.items()
        if k in target_state and hasattr(v, "shape") and tuple(v.shape) == tuple(target_state[k].shape)
    }
    model.load_state_dict(filtered, strict=False)
    return len(filtered)


def _build_world_model(
    cfg: dict[str, Any],
    device: torch.device,
) -> tuple[LeWMEncoder | None, CausalLatentPredictor | None, LatentCEMPlanner | None, bool]:
    """Build the world model from the single canonical config schema."""
    ckpt_path = _resolve_checkpoint_path(cfg)
    if ckpt_path is None:
        return None, None, None, False

    data_cfg = cfg.get("data_engine", {}) or {}
    wm_cfg = cfg.get("world_model", {}) or {}

    act_dim = int(data_cfg.get("act_dim", 32))
    latent_dim = int(wm_cfg.get("latent_dim", 256))
    # Encoder projector hidden dimension (512 in the trained checkpoint) is
    # separate from predictor hidden dimension (256, 4 layers, horizon >= 16).
    encoder_hidden_dim = int(wm_cfg.get("encoder_hidden_dim", 512))
    predictor_hidden_dim = int(wm_cfg.get("predictor_hidden_dim", latent_dim))
    num_layers = int(wm_cfg.get("predictor_layers", 4))
    backbone = str(wm_cfg.get("backbone", "resnet18"))

    horizon = int(wm_cfg.get("cem_horizon", 6))
    num_candidates = int(wm_cfg.get("cem_candidates", 128))
    num_elites = int(wm_cfg.get("cem_top_k", 16))
    num_iters = int(wm_cfg.get("cem_iters", 3))
    num_actions = int(wm_cfg.get("num_actions", 8))

    enc = LeWMEncoder(
        latent_dim=latent_dim,
        hidden_dim=encoder_hidden_dim,
        backbone_name=backbone,
        pretrained=False,
    ).to(device)
    pred = CausalLatentPredictor(
        latent_dim=latent_dim,
        act_dim=act_dim,
        hidden_dim=predictor_hidden_dim,
        num_layers=num_layers,
        max_horizon=max(16, horizon),
    ).to(device)

    state = torch.load(ckpt_path, map_location=device)
    survival_head: SurvivalValueHead | None = None
    if isinstance(state, dict):
        inner = state.get("state_dict") if isinstance(state.get("state_dict"), dict) else state
        if isinstance(inner.get("encoder"), dict):
            _load_compatible_state(enc, inner["encoder"])
        if isinstance(inner.get("predictor"), dict):
            _load_compatible_state(pred, inner["predictor"])
        if isinstance(inner.get("survival_head"), dict):
            surv_state = inner["survival_head"]
            hidden = 64
            first_weight = surv_state.get("net.0.weight")
            if hasattr(first_weight, "shape") and len(first_weight.shape) >= 1:
                hidden = int(first_weight.shape[0])
            candidate_head = SurvivalValueHead(latent_dim=latent_dim, hidden_dim=hidden).to(device)
            if _load_compatible_state(candidate_head, surv_state) > 0:
                candidate_head.eval()
                survival_head = candidate_head

    enc.eval()
    pred.eval()

    # Compile the fixed-shape encoder and CEM rollout path on CUDA to keep the
    # real production step comfortably inside the 15 ms reflex target. The
    # first invocation is part of startup warmup (~4-8 s); CPU and any compile
    # failure fall back to eager execution.
    if device.type == "cuda":
        compile_mode = str(wm_cfg.get("compile_mode", "reduce-overhead"))
        if bool(wm_cfg.get("compile_encoder", True)):
            try:
                enc = torch.compile(enc, mode=compile_mode)
            except Exception:
                pass
        if bool(wm_cfg.get("compile_predictor", True)):
            try:
                pred = torch.compile(pred, mode=compile_mode)
            except Exception:
                pass

    active_survival_weight = 0.0
    if survival_head is not None:
        active_survival_weight = float(wm_cfg.get("survival_weight", 0.25))

    planner = LatentCEMPlanner(
        num_actions=min(num_actions, act_dim),
        act_dim=act_dim,
        horizon=horizon,
        num_candidates=num_candidates,
        num_elites=num_elites,
        num_iters=num_iters,
        goal_weight=float(wm_cfg.get("goal_weight", 1.0)),
        novelty_weight=float(wm_cfg.get("novelty_weight", 0.25)),
        step_novelty_weight=float(wm_cfg.get("step_novelty_weight", 0.1)),
        survival_head=survival_head,
        survival_weight=active_survival_weight,
    )
    return enc, pred, planner, True


class GGAAgentWrapper:
    """Harness-facing wrapper around DualSpeedController.

    One instance serves every game in a run; ``DualSpeedController`` owns
    episode synchronization and subgoal seeding from the protocol observation.
    """

    def __init__(
        self,
        cfg: dict[str, Any] | None = None,
        *,
        telemetry: Any = None,
        ring_buffer: Any = None,
    ) -> None:
        _ensure_environment()
        self.cfg = cfg if cfg is not None else load_config()
        data_cfg = self.cfg.get("data_engine", {})
        planner_cfg = self.cfg.get("planner", {})
        hw_cfg = self.cfg.get("hardware", {})

        img_shape = tuple(data_cfg.get("img_shape", [128, 128, 3]))
        act_dim = int(data_cfg.get("act_dim", 32))

        requested_device = str(hw_cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
        if requested_device.startswith("cuda") and not torch.cuda.is_available():
            requested_device = "cpu"
        self.device = torch.device(requested_device)

        enc, pred, planner, loaded_wm = _build_world_model(self.cfg, self.device)
        self.loaded_wm = loaded_wm

        self.flags = AgentStateFlags()
        self.reflex = System1Reflex(
            act_dim=act_dim,
            encoder=enc,
            predictor=pred,
            planner=planner,
            device=str(self.device),
        )
        self.planner = AsyncVLMPlanner(
            flags=self.flags,
            endpoint=str(planner_cfg.get("vlm_endpoint", "http://127.0.0.1:8080/v1/chat/completions")),
            timeout_s=float(planner_cfg.get("vlm_timeout_s", 30.0)),
            refresh_interval_steps=int(planner_cfg.get("refresh_interval_steps", 50)),
            stall_threshold_steps=int(planner_cfg.get("stall_threshold_steps", 10)),
        )
        self.controller = DualSpeedController(
            flags=self.flags,
            reflex=self.reflex,
            planner=self.planner,
            telemetry=telemetry,
            ring_buffer=ring_buffer,
            img_shape=img_shape,  # type: ignore[arg-type]
            stall_epsilon=float(planner_cfg.get("stall_delta_epsilon", 0.002)),
            stall_trigger_steps=int(planner_cfg.get("stall_threshold_steps", 10)),
        )
        self._warmup_world_model(img_shape)
        self.controller.start_episode(episode_id=0)

    def _warmup_world_model(self, img_shape: tuple[int, ...]) -> None:
        """Run one encoder/CEM pass during startup so the first live step is not a cold CUDA call."""
        if not self.loaded_wm:
            return
        enc = getattr(self.reflex, "encoder", None)
        pred = getattr(self.reflex, "predictor", None)
        planner = getattr(self.reflex, "planner", None)
        if enc is None or pred is None or planner is None:
            return

        dummy = torch.zeros(
            (1, int(img_shape[0]), int(img_shape[1]), int(img_shape[2])),
            dtype=torch.uint8,
            device=self.device,
        )

        def run_warmup(encoder: Any, predictor: Any) -> None:
            with torch.no_grad():
                z_t = encoder(dummy).clone()
                # First call triggers torch.compile / CUDA-graph capture; a few
                # extra iterations ramp GPU clocks so live steps start warm.
                for _ in range(20):
                    planner.plan(predictor, z_t)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)

        try:
            run_warmup(enc, pred)
        except Exception:
            # If a compiled module cannot run, retry startup warmup on the eager
            # originals so the first live step is still warm.
            eager_enc = getattr(enc, "_orig_mod", enc)
            eager_pred = getattr(pred, "_orig_mod", pred)
            self.reflex.encoder = eager_enc
            self.reflex.predictor = eager_pred
            try:
                run_warmup(eager_enc, eager_pred)
            except Exception:
                pass

    def set_telemetry(self, telemetry: Any) -> None:
        """Attach or replace the controller's per-episode telemetry logger."""
        self.controller.telemetry = telemetry

    def step(self, obs: Any, tools: list[Any] | None = None) -> Action:
        """Return one protocol Action; never raise out to the harness."""
        allowed_names = {
            getattr(t, "name", t.get("name") if isinstance(t, dict) else None)
            for t in (tools or [])
        }
        allowed_names.discard(None)

        out = self.controller.step(obs)
        tool = out.tool
        params = dict(out.params) if isinstance(out.params, dict) else {}
        if allowed_names and tool not in allowed_names:
            tool = "skip" if "skip" in allowed_names else next(iter(allowed_names))
            params = {}

        return Action(
            tool=tool,
            params=params,
            meta={
                "latency_ms": round(float(out.latency_ms), 2),
                "used_cem": bool(out.used_cem),
                "wm_loaded": bool(self.loaded_wm),
            },
        )

    def close(self) -> None:
        self.planner.close()


class Agent(GGAAgentWrapper):
    """Competition submission entrypoint expected by gga_inference_server._load_agent."""


def main() -> None:
    """Start the official GGA inference server from the competition kit."""
    _ensure_environment()
    from kaggle_evaluation.gga import gga_inference_server as server_module

    # The official server loads /kaggle/working/agent.py on Kaggle. When run
    # from this workspace, point it at the repository's root agent.py shim.
    if not server_module.DEFAULT_SUBMISSION_DIR.is_dir():
        server_module.DEFAULT_SUBMISSION_DIR = REPO_ROOT
    server = server_module.GGAInferenceServer()
    server.run()


if __name__ == "__main__":
    main()
