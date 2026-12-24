"""Reproducibility metadata: git commit, config hash, dataset hash, versions."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from typing import Any


def _git_commit(repo: Path) -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=repo,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def _pkg_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def hash_jsonable(payload: Any) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode(
        "utf-8"
    )
    return hashlib.sha256(blob).hexdigest()


def collect_metadata(
    repo_root: str | Path,
    config: dict[str, Any],
    dataset_hash: str,
) -> dict[str, Any]:
    root = Path(repo_root)
    return {
        "git_commit": _git_commit(root),
        "config_hash": hash_jsonable(config),
        "dataset_hash": dataset_hash,
        "python_version": sys.version,
        "platform": platform.platform(),
        "dependencies": {
            "numpy": _pkg_version("numpy"),
            "torch": _pkg_version("torch"),
            "PyYAML": _pkg_version("PyYAML"),
            "pytest": _pkg_version("pytest"),
            "psutil": _pkg_version("psutil"),
        },
    }
