"""Step 1 — environment bootstrap.

Resolves repository, input, work, and Playwright browser paths cleanly,
exports environment variables before importing competition harness modules,
stages bundled kit browsers when present, and optionally starts Xvfb.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


@dataclass(frozen=True)
class EnvConfig:
    """Resolved paths and runtime environment metadata."""

    repo_root: Path
    input_dir: Path
    work_dir: Path
    browsers_dir: Path
    display: str
    headless: bool
    xvfb_proc: subprocess.Popen | None = None


def _discover_repo_root() -> Path:
    explicit = os.environ.get("GGA_REPO_ROOT", "").strip()
    if explicit:
        return Path(explicit).expanduser().resolve()
    harness = os.environ.get("GGA_ROOT", "").strip()
    if harness:
        candidate = Path(harness).expanduser().resolve()
        # Official kit tools define GGA_ROOT as the harness root (it contains
        # gga/ and games.json). Keep accepting a legacy workspace-root value.
        if (candidate / "gga" / "protocol.py").is_file():
            if (candidate.parent / "src").is_dir() or (candidate.parent / "submission.py").is_file():
                return candidate.parent
        elif (candidate / "src").is_dir() or (candidate / "submission.py").is_file():
            return candidate
    here = Path(__file__).resolve()
    # Expected layout: <repo_root>/src/env_setup.py
    if len(here.parents) >= 3 and (here.parents[1] / "src").exists():
        return here.parents[1].resolve()
    return Path.cwd().resolve()


def _is_harness_root(path: Path) -> bool:
    return (path / "gga" / "protocol.py").is_file() and (path / "games.json").is_file()


def _discover_input_dir(repo_root: Path) -> Path:
    explicit = os.environ.get("GGA_INPUT_DIR", "").strip()
    harness = os.environ.get("GGA_ROOT", "").strip()
    candidates = [
        Path(explicit).expanduser() if explicit else None,
        Path(harness).expanduser() if harness else None,
        repo_root / "input",
        Path("/kaggle/input/generalist-gaming-agent"),
        Path("/kaggle/input"),
    ]
    for candidate in candidates:
        if candidate is not None and candidate.exists() and _is_harness_root(candidate):
            return candidate.resolve()
    return (repo_root / "input").resolve()


def _discover_work_dir(repo_root: Path) -> Path:
    explicit = os.environ.get("GGA_WORK_DIR", "").strip()
    if explicit:
        return Path(explicit).expanduser().resolve()
    if Path("/kaggle/working").exists() and str(repo_root).startswith("/kaggle"):
        return Path("/kaggle/working").resolve()
    return (repo_root / "work").resolve()


def _ensure_sys_paths(repo_root: Path, input_dir: Path) -> None:
    """Prepend input_dir (for gga/ and kaggle_evaluation/) and repo_root (for src/)."""
    for path in (repo_root.resolve(), input_dir.resolve()):
        s = str(path)
        if path.exists() and s not in sys.path:
            sys.path.insert(0, s)

    if not (input_dir / "gga").is_dir():
        for match in input_dir.rglob("protocol.py"):
            if match.parent.name == "gga":
                parent_str = str(match.parent.parent.resolve())
                if parent_str not in sys.path:
                    sys.path.insert(0, parent_str)
                break

    if not (input_dir / "kaggle_evaluation").is_dir():
        for match in input_dir.rglob("kaggle_evaluation"):
            if match.is_dir():
                parent_str = str(match.parent.resolve())
                if parent_str not in sys.path:
                    sys.path.insert(0, parent_str)
                break


def _has_staged_browsers(browsers_dir: Path) -> bool:
    if not browsers_dir.is_dir():
        return False
    return any(browsers_dir.glob("chromium*")) or any(browsers_dir.glob("ffmpeg*"))


def _stage_browsers(input_dir: Path, work_dir: Path) -> Path:
    """Copy bundled kit/browsers into writable work/browsers and restore +x bits."""
    target_dir = (work_dir / "browsers").resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    src_browsers = input_dir / "kit" / "browsers"
    if not src_browsers.exists() and (input_dir / "browsers").exists():
        src_browsers = input_dir / "browsers"

    if src_browsers.exists():
        marker = target_dir / ".copied_from_kit"
        if not marker.exists():
            shutil.copytree(src_browsers, target_dir, dirs_exist_ok=True)
            marker.write_text(str(src_browsers.resolve()), encoding="utf-8")

        for root, dirs, files in os.walk(target_dir):
            for name in files + dirs:
                p = Path(root) / name
                try:
                    mode = p.stat().st_mode
                    os.chmod(p, mode | 0o111)
                except OSError:
                    pass

    return target_dir


def _resolve_headless() -> bool:
    raw = os.environ.get("GGA_HEADLESS", "").strip().lower()
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    # Default to headless when no X11/Wayland display is attached
    has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    return not has_display


def _ensure_display(preferred_display: str = ":99") -> tuple[str, subprocess.Popen | None]:
    """Ensure DISPLAY is set; launch Xvfb if requested without an existing display."""
    existing = os.environ.get("DISPLAY", "").strip()
    if existing:
        return existing, None

    xvfb_bin = shutil.which("Xvfb")
    if not xvfb_bin:
        return preferred_display, None

    proc = subprocess.Popen(
        [xvfb_bin, preferred_display, "-screen", "0", "1280x720x24", "-ac", "+extension", "GLX"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    time.sleep(0.25)
    return preferred_display, proc


def setup_environment(preferred_display: str = ":99") -> EnvConfig:
    """Bootstrap paths, browser binaries, display, and environment variables."""
    repo_root = _discover_repo_root()
    input_dir = _discover_input_dir(repo_root)
    work_dir = _discover_work_dir(repo_root)

    for sub in ("browsers", "checkpoints", "zarr_store", "traces"):
        (work_dir / sub).mkdir(parents=True, exist_ok=True)

    browsers_dir = _stage_browsers(input_dir, work_dir)
    headless = _resolve_headless()
    display, xvfb_proc = _ensure_display(preferred_display)

    # Official gga_inference_server / gga_gateway resolve GGA_ROOT as the
    # harness root containing gga/ and games.json (e.g. <repo>/input).
    os.environ["GGA_ROOT"] = str(input_dir)
    os.environ["GGA_INPUT_DIR"] = str(input_dir)
    os.environ["GGA_WORK_DIR"] = str(work_dir)
    os.environ["GGA_HEADLESS"] = "1" if headless else "0"
    os.environ["DISPLAY"] = display

    # Always export an absolute path when work/browsers holds staged binaries;
    # otherwise preserve any caller-set PLAYWRIGHT_BROWSERS_PATH or ~/.cache/ms-playwright.
    if _has_staged_browsers(browsers_dir):
        os.environ["PLAYWRIGHT_BROWSERS_PATH"] = str(browsers_dir)
    else:
        existing_pbp = os.environ.get("PLAYWRIGHT_BROWSERS_PATH", "").strip()
        if existing_pbp:
            os.environ["PLAYWRIGHT_BROWSERS_PATH"] = str(Path(existing_pbp).expanduser().resolve())

    _ensure_sys_paths(repo_root, input_dir)

    return EnvConfig(
        repo_root=repo_root,
        input_dir=input_dir,
        work_dir=work_dir,
        browsers_dir=browsers_dir,
        display=display,
        headless=headless,
        xvfb_proc=xvfb_proc,
    )


def close_environment(cfg: EnvConfig | None) -> None:
    """Terminate any Xvfb process spawned by setup_environment."""
    if cfg is None or cfg.xvfb_proc is None:
        return
    if cfg.xvfb_proc.poll() is None:
        cfg.xvfb_proc.terminate()
        try:
            cfg.xvfb_proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            cfg.xvfb_proc.kill()