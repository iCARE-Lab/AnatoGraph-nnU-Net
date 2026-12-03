"""Run metadata and checksum helpers."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def git_commit(root: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "not-a-git-repository"


def environment_snapshot(root: Path) -> Dict[str, Any]:
    packages: Dict[str, str] = {}
    for name in ("torch", "nnunetv2", "numpy", "scipy", "nibabel", "pandas", "yaml"):
        try:
            module = __import__(name)
            packages[name] = str(getattr(module, "__version__", "unknown"))
        except ImportError:
            packages[name] = "not-installed"
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "hostname": platform.node(),
        "git_commit": git_commit(root),
        "packages": packages,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }


def write_run_metadata(run_dir: Path, root: Path, resolved_config: Dict[str, Any]) -> None:
    run_dir.mkdir(parents=True, exist_ok=False)
    with (run_dir / "environment.json").open("w", encoding="utf-8") as handle:
        json.dump(environment_snapshot(root), handle, indent=2, sort_keys=True)
        handle.write("\n")
    with (run_dir / "config_resolved.json").open("w", encoding="utf-8") as handle:
        json.dump(resolved_config, handle, indent=2, sort_keys=True)
        handle.write("\n")
    (run_dir / "git_commit.txt").write_text(git_commit(root) + "\n", encoding="utf-8")
