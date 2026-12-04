#!/usr/bin/env python3
"""Capture dependency versions and local Git revisions without private paths.

Run from the root of robust-quadrotor-rl inside the working Python venv.
The output should be reviewed before publishing.
"""
from __future__ import annotations

from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import json
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SIMULATOR = ROOT.parent / "gym-pybullet-drones"
PACKAGES = [
    "numpy", "scipy", "matplotlib", "gymnasium", "pybullet",
    "stable-baselines3", "torch", "gym-pybullet-drones", "setuptools",
]

def git_rev(directory: Path) -> str | None:
    if not directory.is_dir():
        return None
    try:
        return subprocess.check_output(
            ["git", "-C", str(directory), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL, text=True,
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None

def main() -> None:
    packages = {}
    for name in PACKAGES:
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    info = {
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform_system": platform.system(),
        "repo_git_commit": git_rev(ROOT),
        "simulator_git_commit": git_rev(SIMULATOR),
        "packages": packages,
        "note": "Version metadata only; does not validate scientific reproducibility.",
    }
    target = ROOT / "docs/reproducibility/environment.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(f"Created: {target.relative_to(ROOT)}")
    print(json.dumps(info, indent=2))
    if info["simulator_git_commit"] is None:
        print("WARNING: simulator Git commit not found in sibling directory")

if __name__ == "__main__":
    main()
