"""Grid search control + sweep plotting."""
import hashlib
import json
import os
import subprocess
import sys
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from .common import PLOTS_DIR, ROOT, RUNS_DIR

router = APIRouter()

SWEEP_FIELDS = (
    "learning_rate",
    "epsilon",
    "gamma",
    "gae_lambda",
    "epochs",
    "minibatch_size",
    "rollout_size",
    "ent_coef",
    "max_grad_norm",
)
DEFAULT_SWEEP_METRIC = "best_distance"
SWEEP_METRICS = (
    "best_distance",
    "mean_distance",
    "mean_reward",
    "mean_episode_length",
    "policy_loss",
    "value_loss",
)


def _final_metric_value(run_dir, metric: str):
    """Final value of `metric` from a run's metrics.jsonl (last non-null)."""
    metrics_file = run_dir / "metrics.jsonl"
    if not metrics_file.exists():
        return None
    value = None
    with open(metrics_file) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            m = json.loads(line)
            if m.get(metric) is not None:
                value = m.get(metric)
    return value


def _combo(run_dir) -> Dict[str, Any]:
    """Hyperparameters recorded in a run's resolved config.yaml."""
    combo: Dict[str, Any] = {}
    config_file = run_dir / "config.yaml"
    if config_file.exists():
        with open(config_file) as f:
            config = yaml.safe_load(f) or {}
        for key in SWEEP_FIELDS:
            if config.get(key) is not None:
                combo[key] = config[key]
    return combo


def _combo_label(combo: Dict[str, Any]) -> str:
    parts = []
    for key, value in sorted(combo.items()):
        rendered = f"{value:g}" if isinstance(value, float) else str(value)
        parts.append(f"{key}={rendered}")
    return ", ".join(parts)


def _sweep_combos(metric: str) -> List[Dict[str, Any]]:
    """Grid search runs grouped by hyperparameter combo, with final metric values."""
    combos: Dict[str, Dict[str, Any]] = {}
    if not RUNS_DIR.exists():
        return []
    for run_dir in sorted(RUNS_DIR.iterdir(), reverse=True):
        if not run_dir.is_dir():
            continue
        if not (run_dir / "metrics.jsonl").exists():
            continue
        combo = _combo(run_dir)
        if not combo:
            continue
        value = _final_metric_value(run_dir, metric)
        key = tuple(sorted((k, str(v)) for k, v in combo.items()))
        combos[key] = {"combo": combo, "value": value, "run_id": run_dir.name}
    results = []
    for key in sorted(combos):
        entry = combos[key]
        results.append({
            "label": _combo_label(entry["combo"]),
            "combo": entry["combo"],
            "value": entry["value"],
            "run_id": entry["run_id"],
        })
    return results


@router.get("/api/gridsearch/status")
async def api_gridsearch_status():
    status_file = ROOT / "data" / "grid_search_status.json"
    if not status_file.exists():
        return []
    with open(status_file) as f:
        return json.load(f)


@router.post("/api/gridsearch")
async def api_gridsearch(config: Dict[str, Any]):
    """API: launch a hyper-parameter grid search (n processes at a time)."""
    grid = config.get("grid")
    if not grid or not isinstance(grid, dict):
        raise HTTPException(status_code=400, detail="grid is required (JSON dict)")
    parallel = int(config.get("parallel", 4))
    updates = int(config.get("updates", 50))
    base_config = config.get("config", "configs/ppo.yaml")

    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    log_file = open(ROOT / "data" / "grid_search.log", "w")
    subprocess.Popen(
        [sys.executable, "scripts/grid_search.py", "--config", base_config,
         "--grid", json.dumps(grid), "--updates", str(updates),
         "--parallel", str(parallel)],
        cwd=ROOT, env=env, stdout=log_file, stderr=subprocess.STDOUT,
    )
    return {"status": "started", "parallel": parallel, "updates": updates}


@router.get("/api/gridsearch/runs")
async def api_gridsearch_runs():
    """API: grid search runs grouped by hyperparameter combo, with final metric values."""
    return _sweep_combos(DEFAULT_SWEEP_METRIC)


@router.get("/api/gridsearch/sweep_plot")
async def api_gridsearch_sweep_plot(metric: str = DEFAULT_SWEEP_METRIC):
    """API: bar chart (matplotlib) of the final sweep metric per hyperparameter combo."""
    if metric not in SWEEP_METRICS:
        raise HTTPException(status_code=400, detail=f"Unknown metric '{metric}'. Choose from {list(SWEEP_METRICS)}")

    combos = _sweep_combos(metric)
    if not combos:
        raise HTTPException(status_code=404, detail="No grid search runs with metrics found")

    labels = [c["label"] for c in combos]
    values = [float(c["value"]) if c["value"] is not None else 0.0 for c in combos]

    fig, ax = plt.subplots(figsize=(12, max(4.0, 0.9 * len(labels) + 1.5)))
    y = range(len(labels))
    ax.barh(list(y), values, color="#4C78A8")
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel(metric)
    ax.set_title(f"Grid Search Sweep: final {metric} per hyperparameter combo")
    ax.grid(True, alpha=0.3, axis="x")
    fig.tight_layout()

    digest = hashlib.md5(("|".join(labels) + metric).encode()).hexdigest()[:8]
    gridsearch_dir = PLOTS_DIR / "gridsearch"
    gridsearch_dir.mkdir(parents=True, exist_ok=True)
    plot_path = gridsearch_dir / f"sweep_{digest}.png"
    fig.savefig(plot_path, dpi=100)
    plt.close(fig)
    return FileResponse(plot_path)
