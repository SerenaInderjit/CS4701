"""Shared helpers for CLI scripts."""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def add_repo_to_path() -> Path:
    root = str(ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    return ROOT


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def merge_eval_records(output_path: str | Path, new_results: dict, label_key: str = "policy") -> list[dict]:
    """Return existing raw episode records except those whose label was re-run."""
    path = Path(output_path)
    if not path.exists():
        return []
    try:
        existing = json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        return []
    if not isinstance(existing, list):
        return []
    rerun = set(new_results)
    return [row for row in existing if row.get(label_key) not in rerun]


def save_merged_eval(output_path: str | Path, all_results: dict) -> None:
    from src.evaluation.evaluation import save_evaluation

    keep = merge_eval_records(output_path, all_results)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_evaluation(str(path), all_results, raw=True, keep=keep)


def add_level_seed_args(parser, *, default_level: str = "1-1", default_seed: int = 0) -> None:
    parser.add_argument("--level", default=default_level,
                        help="Mario level like 1-1, 1-2, ..., 8-4 (default: %(default)s)")
    parser.add_argument("--env", dest="env_name", default=None,
                        help="explicit gym-super-mario-bros env id (overrides --level)")
    parser.add_argument("--seed", type=int, default=default_seed)


def resolve_env_name(args) -> str:
    """Return env name from --env or --level."""
    if getattr(args, "env_name", None):
        return str(args.env_name)
    level = getattr(args, "level", "1-1")
    # allow standard levels; fall back to formatted name for any W-L pattern
    try:
        from src.evaluation.evaluation import env_name_for_level
        return env_name_for_level(level)
    except Exception:
        return f"SuperMarioBros-{level}-v0"


def run_metadata(args, *, algorithm: str, env_name: str, checkpoint: str | None = None,
                 device: str | None = None) -> dict:
    from src.training.config import git_commit_hash

    meta = {
        "level": getattr(args, "level", None),
        "env_name": env_name,
        "seed": getattr(args, "seed", None),
        "algorithm": algorithm,
        "git_commit": git_commit_hash(),
    }
    if checkpoint is not None:
        meta["checkpoint"] = str(checkpoint)
    if device is not None:
        meta["device"] = str(device)
    return meta
