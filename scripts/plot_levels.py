"""Per-level results table and plot for World 1.

Usage:
    python scripts/plot_levels.py

Reads data/results/levels.json (episodes of policies evaluated on 1-2, 1-3,
1-4: labels look like 'ppo_sampled@1-2') and, for 1-1, the matching policies
from data/results/baselines.json. Writes data/results/level_statistics.json
and data/plots/comparison/levels_{mean_distance,completion_rate}.png.

A label 'name@L' means: policy `name` evaluated on level L. Whether that
policy was *trained* on L is part of the name chosen at evaluation time (e.g.
'ppo_sampled@1-2' is the 1-1 agent zero-shot; 'ppo12_sampled@1-2' a run trained
on 1-2), so the plot never has to guess.
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def load(path):
    if not os.path.exists(path):
        return pd.DataFrame()
    with open(path) as f:
        return pd.DataFrame(json.load(f))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--levels", default="data/results/levels.json")
    parser.add_argument("--baselines", default="data/results/baselines.json")
    parser.add_argument("--output", default="data/results/level_statistics.json")
    parser.add_argument("--plots-dir", default="data/plots/comparison")
    args = parser.parse_args()

    other = load(args.levels)
    if other.empty:
        raise SystemExit(f"{args.levels} is empty; evaluate with --level first.")
    other[["name", "level"]] = other["policy"].str.split("@", n=1, expand=True)

    one_one = load(args.baselines)
    names = set(other["name"])
    one_one = one_one[one_one["policy"].isin(names)].copy()
    one_one["name"] = one_one["policy"]
    one_one["level"] = "1-1"

    df = pd.concat([one_one, other], ignore_index=True)
    stats = (
        df.groupby(["name", "level"])
        .agg(
            episodes=("episode", "count"),
            mean_distance=("max_x_pos", "mean"),
            best_distance=("max_x_pos", "max"),
            completion_rate=("flag_get", "mean"),
            mean_episode_length=("length", "mean"),
        )
        .reset_index()
        .sort_values(["level", "name"])
    )
    print(stats.to_string(index=False))
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    stats.to_json(args.output, orient="records", indent=2)

    os.makedirs(args.plots_dir, exist_ok=True)
    for metric, fmt in (("mean_distance", "{:.0f}"), ("completion_rate", "{:.0%}")):
        pivot = stats.pivot(index="level", columns="name", values=metric)
        colors = plt.get_cmap("tab20").colors
        ax = pivot.plot(kind="bar", figsize=(12, 5), rot=0, width=0.85,
                        color=[colors[i % len(colors)] for i in range(len(pivot.columns))])
        ax.set_ylabel(metric.replace("_", " "))
        ax.set_title(f"{metric.replace('_', ' ').capitalize()} by level (World 1)")
        for container in ax.containers:
            # Skip zero/missing bars: a row of "0%" labels is unreadable.
            ax.bar_label(container, labels=[fmt.format(v) if pd.notna(v) and v > 0 else ""
                                            for v in container.datavalues], fontsize=7)
        ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
        plt.tight_layout()
        plt.savefig(os.path.join(args.plots_dir, f"levels_{metric}.png"), dpi=120)
        plt.close()
    print(f"Saved {args.output} and plots in {args.plots_dir}/")


if __name__ == "__main__":
    main()
