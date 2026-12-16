"""Push/pull training run artifacts to/from Hugging Face Hub."""
from __future__ import annotations

import json
import os
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

from src.paths import RUNS_DIR

RUN_METADATA = ("config.yaml", "run.json")


def best_distance_of(run_path: str | Path) -> float:
    metrics_file = Path(run_path) / "metrics.jsonl"
    best = float("-inf")
    if not metrics_file.exists():
        return best
    with metrics_file.open() as f:
        for line in f:
            try:
                value = json.loads(line).get("best_distance")
            except json.JSONDecodeError:
                continue
            if value is not None:
                best = max(best, float(value))
    return best


def select_run_ids(runs_dir: str | Path = RUNS_DIR, run_id: str | None = None, max_runs: int = 10) -> list[str]:
    runs_dir = Path(runs_dir)
    if run_id:
        return [run_id]
    candidates = []
    for child in runs_dir.iterdir() if runs_dir.exists() else []:
        if child.is_dir():
            candidates.append((best_distance_of(child), child.name))
    candidates.sort(key=lambda item: item[0], reverse=True)
    return [name for _, name in candidates[:max_runs]]


def _files_for_run(run_path: Path, include_top_k: bool) -> list[tuple[Path, str]]:
    uploads: list[tuple[Path, str]] = []
    run_id = run_path.name
    for meta in RUN_METADATA:
        meta_path = run_path / meta
        if meta_path.exists():
            uploads.append((meta_path, f"{run_id}/{meta}"))
    ckpt_dir = run_path / "checkpoints"
    if not ckpt_dir.is_dir():
        return uploads
    wanted = {"best.pt"}
    if (ckpt_dir / "latest.pt").exists():
        wanted.add("latest.pt")
    for path in sorted(ckpt_dir.iterdir()):
        if path.name in wanted or (include_top_k and path.name.startswith("checkpoint_")):
            uploads.append((path, f"{run_id}/checkpoints/{path.name}"))
    return uploads


def push_runs(repo_id: str, run_id: str | None = None, max_runs: int = 10,
              include_top_k: bool = False, private: bool = False,
              runs_dir: str | Path = RUNS_DIR) -> list[str]:
    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    uploaded: list[str] = []
    for rid in select_run_ids(runs_dir, run_id=run_id, max_runs=max_runs):
        for local, remote in _files_for_run(Path(runs_dir) / rid, include_top_k):
            api.upload_file(path_or_fileobj=str(local), path_in_repo=remote, repo_id=repo_id, repo_type="model")
            uploaded.append(remote)
    return uploaded


def pull_runs(repo_id: str, run_id: str | None = None, runs_dir: str | Path = RUNS_DIR) -> list[str]:
    runs_dir = Path(runs_dir)
    allow_patterns = [f"{run_id}/**"] if run_id else None
    local_dir = snapshot_download(repo_id=repo_id, allow_patterns=allow_patterns)
    moved: list[str] = []
    for root, _dirs, files in os.walk(local_dir):
        for name in files:
            src = Path(root) / name
            rel = src.relative_to(local_dir).parts
            rid = rel[0] if len(rel) > 1 else "latest"
            dst_dir = runs_dir / rid / ("checkpoints" if name.endswith((".pt", ".pth")) else "")
            dst_dir.mkdir(parents=True, exist_ok=True)
            dst = dst_dir / name
            os.replace(src, dst)
            moved.append(str(dst))
    return moved
