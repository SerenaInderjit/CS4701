"""Plot a DQN run's training diagnostics on one figure.

Usage:
    python scripts/plot_dqn_diagnostics.py --run data/runs/dqn_20261215_130701

Panels (x axis = environment steps): mean distance (training, plus greedy
evaluation points), completion rate, loss, mean |TD error|, mean Q-value,
gradient norm, and epsilon. Rows before learning starts (loss = null) are
left out of the learning panels. Default output: data/plots/<run name>/training_diagnostics.png
"""
import argparse
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--smooth", type=int, default=10, help="rolling-mean window (rows)")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    metrics_file = os.path.join(args.run, "metrics.jsonl")
    if not os.path.exists(metrics_file):
        sys.exit(f"Error: {metrics_file} not found. Is --run a DQN run directory?")
    with open(metrics_file) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    df = pd.DataFrame(rows).drop_duplicates("step", keep="last").sort_values("step")

    panels = [
        ("mean_distance", "mean distance (last 10 episodes)"),
        ("completion_rate", "completion rate (training)"),
        ("loss", "Huber loss"),
        ("td_error", "mean |TD error|"),
        ("q_mean", "mean Q-value"),
        ("grad_norm", "gradient norm"),
        ("epsilon", "epsilon"),
    ]
    panels = [(k, t) for k, t in panels if k in df.columns]
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    axes = axes.ravel()
    for ax, (key, title) in zip(axes, panels):
        d = df.dropna(subset=[key])
        ax.plot(d["step"], d[key], color="tab:blue", alpha=0.25, lw=0.8)
        ax.plot(d["step"], d[key].rolling(args.smooth, min_periods=1).mean(), color="tab:blue", lw=1.5)
        if key == "mean_distance" and "eval_mean_distance" in df.columns:
            ev = df.dropna(subset=["eval_mean_distance"])
            ax.scatter(ev["step"], ev["eval_mean_distance"], color="tab:red", marker="x", s=30,
                       label="greedy eval")
            ax.legend(fontsize=8)
        ax.set_title(title)
        ax.set_xlabel("environment steps")
        ax.grid(alpha=0.3)
    for ax in axes[len(panels):]:
        ax.axis("off")
    fig.suptitle(f"DQN training diagnostics: {os.path.basename(args.run.rstrip('/'))}")
    fig.tight_layout()

    out = args.out or os.path.join("data", "plots", os.path.basename(args.run.rstrip("/")),
                                  "training_diagnostics.png")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out, dpi=110)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
