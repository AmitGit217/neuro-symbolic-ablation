"""YAML loaders and frozen-schema checks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent
SCHEMA_PATH = ROOT / "schema.yaml"


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a mapping")
    return data


def hash_mapping(data: dict[str, Any]) -> str:
    blob = json.dumps(data, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _require_keys(data: dict[str, Any], keys: list[str], label: str) -> None:
    missing = [key for key in keys if key not in data]
    if missing:
        raise ValueError(f"{label} missing keys: {missing}")


def load_schema() -> dict[str, Any]:
    return load_yaml(SCHEMA_PATH)


def load_benchmark_config(path: str | Path | None = None) -> dict[str, Any]:
    schema = load_schema()
    data = load_yaml(path or (ROOT / "benchmark.yaml"))
    _require_keys(data, schema["required_benchmark_keys"], "benchmark config")
    if int(data["schema_version"]) != int(schema["schema_version"]):
        raise ValueError("benchmark schema_version mismatch")
    return data


def load_budgets(path: str | Path | None = None) -> dict[str, Any]:
    schema = load_schema()
    data = load_yaml(path or (ROOT / "budgets.yaml"))
    _require_keys(data, schema["required_budget_keys"], "budgets config")
    return data


def load_arm_config(arm_id: str, directory: str | Path | None = None) -> dict[str, Any]:
    schema = load_schema()
    folder = Path(directory) if directory is not None else ROOT / "arms"
    matches = {
        "A0": "a0_bfs.yaml",
        "A1": "a1_partial_credit.yaml",
        "A1_exact": "a1_exact_match_control.yaml",
        "A2": "a2_macros.yaml",
        "A2_support_only": "a2_support_only_macros.yaml",
        "A3": "a3_dedup.yaml",
        "A4": "a4_transducer.yaml",
        "A5": "a5_guidance.yaml",
        "A6": "a6_daydream.yaml",
        "A7": "a7_abstractions.yaml",
        "A8": "a8_memorization.yaml",
    }
    if arm_id not in matches:
        raise KeyError(f"unknown arm {arm_id}")
    data = load_yaml(folder / matches[arm_id])
    _require_keys(data, schema["required_arm_keys"], f"arm {arm_id}")
    if data["arm_id"] != arm_id:
        raise ValueError(f"arm file for {arm_id} has arm_id {data['arm_id']}")
    return data


def load_smoke_config(path: str | Path | None = None) -> dict[str, Any]:
    return load_yaml(path or (ROOT / "smoke.yaml"))
