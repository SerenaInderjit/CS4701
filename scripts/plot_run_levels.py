"""Generate static per-level training-curve and episode-distribution plots."""
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.paths import PLOTS_DIR, RUNS_DIR
from src.training.levels import extract_levels, level_metric_name

TRAINING_METRICS = (
    ("mean_distance", "Mean distance"),
    ("completion_rate", "Completion rate"),
    ("mean_reward", "Mean reward"),
    ("mean_episode_length", "Mean episode length"),
)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _resolve_run_dir(run_arg: str) -> Path:
    path = Path(run_arg)
    if path.is_dir():
        return path
    candidate = Path(RUNS_DIR) / run_arg
    if candidate.is_dir():
        return candidate
    raise FileNotFoundError(f"Run directory not found: {run_arg}")


def read_metrics(run_dir: Path) -> List[Dict[str, Any]]:
    path = run_dir / "metrics.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"Metrics file not found: {path}")
    rows: List[Dict[str, Any]] = []
    with path.open() as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path} line {line_number}: {exc}") from exc
    return rows


def read_episodes(run_dir: Path) -> Optional[List[Dict[str, Any]]]:
    path = run_dir / "episodes.json"
    if not path.is_file():
        return None
    with path.open() as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON array in {path}")
    return data


def _x_value(row: Dict[str, Any], index: int) -> float:
    for key in ("update", "step"):
        value = row.get(key)
        if _is_number(value):
            return float(value)
    return float(index + 1)


def _x_label(rows: Sequence[Dict[str, Any]]) -> str:
    if any(_is_number(row.get("update")) for row in rows):
        return "Update"
    if any(_is_number(row.get("step")) for row in rows):
        return "Step"
    return "Row"


def _pad_single_x(ax, xs: Sequence[float]) -> None:
    unique = set(xs)
    if len(unique) == 1:
        value = next(iter(unique))
        ax.set_xlim(value - 0.5, value + 0.5)


def _metric_points(
    rows: Sequence[Dict[str, Any]], metric: str, level: str
) -> List[Tuple[float, float]]:
    key = level_metric_name(metric, level)
    points = []
    for index, row in enumerate(rows):
        value = row.get(key)
        if _is_number(value):
            points.append((_x_value(row, index), float(value)))
    return points


def plot_training_metric(
    rows: Sequence[Dict[str, Any]],
    levels: Sequence[str],
    metric: str,
    label: str,
    run_id: str,
    path: Path,
) -> bool:
    fig, ax = plt.subplots(figsize=(10, 4.5))
    colors = plt.get_cmap("tab10").colors
    all_x: List[float] = []
    for index, level in enumerate(levels):
        points = _metric_points(rows, metric, level)
        if not points:
            continue
        xs = [point[0] for point in points]
        ys = [point[1] for point in points]
        ax.plot(
            xs,
            ys,
            marker="o",
            markersize=3,
            linewidth=1.5,
            label=level,
            color=colors[index % len(colors)],
        )
        all_x.extend(xs)

    if not all_x:
        plt.close(fig)
        return False

    _pad_single_x(ax, all_x)
    ax.set_xlabel(_x_label(rows))
    ax.set_ylabel(label)
    ax.set_title(f"{label} by level - {run_id}")
    if metric == "completion_rate":
        ax.set_ylim(-0.02, 1.02)
    ax.grid(True, alpha=0.3)
    ax.legend(title="Level")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def _episode_values(
    episodes: Sequence[Dict[str, Any]], level: str, field: str
) -> List[float]:
    values = []
    for episode in episodes:
        if str(episode.get("level")) != level:
            continue
        value = episode.get(field)
        if _is_number(value):
            values.append(float(value))
    return values


def plot_episode_boxplot(
    episodes: Sequence[Dict[str, Any]],
    levels: Sequence[str],
    field: str,
    label: str,
    run_id: str,
    path: Path,
) -> bool:
    labels = []
    series = []
    for level in levels:
        values = _episode_values(episodes, level, field)
        if values:
            labels.append(level)
            series.append(values)
    if not series:
        return False

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.boxplot(series)
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels)
    ax.set_xlabel("Level")
    ax.set_ylabel(label)
    ax.set_title(f"{label} by level - {run_id}")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def plot_episode_completion(
    episodes: Sequence[Dict[str, Any]],
    levels: Sequence[str],
    run_id: str,
    path: Path,
) -> bool:
    labels = []
    rates = []
    counts = []
    for level in levels:
        level_episodes = [
            episode for episode in episodes if str(episode.get("level")) == level
        ]
        if not level_episodes:
            continue
        labels.append(level)
        counts.append(len(level_episodes))
        rates.append(
            sum(bool(episode.get("flag_get")) for episode in level_episodes)
            / len(level_episodes)
        )
    if not rates:
        return False

    fig, ax = plt.subplots(figsize=(10, 4.5))
    positions = list(range(len(labels)))
    bars = ax.bar(positions, rates, color="tab:blue")
    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Level")
    ax.set_ylabel("Completion rate")
    ax.set_ylim(0, 1.08)
    ax.set_title(f"Completion rate by level - {run_id}")
    ax.grid(True, axis="y", alpha=0.3)
    for bar, count in zip(bars, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"n={count}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def generate_plots(
    run_dir: Path, output_dir: Optional[Path] = None
) -> Tuple[List[Path], Path, Optional[List[Dict[str, Any]]]]:
    metrics = read_metrics(run_dir)
    levels = extract_levels(metrics)
    if not levels:
        raise ValueError(f"No per-level metrics found in {run_dir / 'metrics.jsonl'}")

    if output_dir is None:
        output_dir = Path(PLOTS_DIR) / f"{run_dir.name}_levels"
    output_dir.mkdir(parents=True, exist_ok=True)

    created: List[Path] = []
    for metric, label in TRAINING_METRICS:
        path = output_dir / f"{metric}_by_level.png"
        if plot_training_metric(metrics, levels, metric, label, run_dir.name, path):
            created.append(path)

    episodes = read_episodes(run_dir)
    if episodes is None:
        print(
            f"Warning: {run_dir / 'episodes.json'} not found; skipping episode plots.",
            file=sys.stderr,
        )
    elif not episodes:
        print("Warning: episodes.json is empty; skipping episode plots.", file=sys.stderr)
    else:
        distance_path = output_dir / "episode_distance_by_level.png"
        if plot_episode_boxplot(
            episodes,
            levels,
            "max_x_pos",
            "Max x position",
            run_dir.name,
            distance_path,
        ):
            created.append(distance_path)

        completion_path = output_dir / "episode_completion_by_level.png"
        if plot_episode_completion(episodes, levels, run_dir.name, completion_path):
            created.append(completion_path)

    return created, output_dir, episodes


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate static per-level plots for one training run."
    )
    parser.add_argument("--run", required=True, help="Run directory or run id")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (default: data/plots/<run_id>_levels)",
    )
    args = parser.parse_args(argv)

    try:
        run_dir = _resolve_run_dir(args.run)
        created, output_dir, _ = generate_plots(run_dir, args.output_dir)
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if not created:
        print("Error: no per-level plots were generated.", file=sys.stderr)
        return 1

    for path in created:
        print(path)
    print(f"Wrote {len(created)} plots to {output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
