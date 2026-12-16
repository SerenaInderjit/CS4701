"""Overlay training curves of several runs (PPO and/or DQN) on one axis.

Usage:
    python scripts/plot_training_curves.py \
        --run data/runs/ppo_20261012_144448=PPO \
        --run data/runs/dqn_20261215_130701=DQN \
        --out data/plots/comparison/ppo_vs_dqn.png

The x axis is environment steps for both algorithms, so sample efficiency is
compared directly: a PPO update is `rollout_size` steps (read from the run's
config.yaml); a DQN row is already logged by step. Duplicate rows from resumed
runs are dropped (last one wins). The curve is the training `mean_distance`
(last-10-episode mean), smoothed with a rolling mean. Greedy evaluation rows of
DQN runs (`eval_mean_distance`) are drawn as markers.

A run that was started from another run's checkpoint (`--init-from`) restarts
its update count at 1; give `run_dir@OFFSET=label` to shift it right by OFFSET
environment steps so it is drawn as a continuation.
"""
import argparse
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml


def load_curve(run_dir):
    for name in ("config.yaml", "metrics.jsonl"):
        if not os.path.exists(os.path.join(run_dir, name)):
            sys.exit(f"Error: {os.path.join(run_dir, name)} not found. Is {run_dir} a run directory?")
    with open(os.path.join(run_dir, "config.yaml")) as f:
        config = yaml.safe_load(f) or {}
    rows = []
    with open(os.path.join(run_dir, "metrics.jsonl")) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    df = pd.DataFrame(rows)
    if "step" in df.columns:  # DQN
        df = df.drop_duplicates("step", keep="last").sort_values("step")
        df["env_steps"] = df["step"]
    else:  # PPO
        df = df.drop_duplicates("update", keep="last").sort_values("update")
        df["env_steps"] = df["update"] * int(config.get("rollout_size", 2048))
    return df, config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="append", required=True,
                        help="run_dir[@offset_steps][=label]; repeat for each run")
    parser.add_argument("--max-steps", type=int, default=None, help="clip the x axis")
    parser.add_argument("--smooth", type=int, default=10, help="rolling-mean window (rows)")
    parser.add_argument("--flag-x", type=float, default=None,
                        help="draw a dashed line at the flag position (3161 on 1-1)")
    parser.add_argument("--title", default="Training curves")
    parser.add_argument("--out", default="data/plots/comparison/training_curves.png",
                        help="default: data/plots/comparison/training_curves.png; "
                             "scripts/make_plots.py has the names of the committed plots")
    args = parser.parse_args()

    fig, ax = plt.subplots(figsize=(9, 5))
    for spec in args.run:
        run_dir, _, label = spec.partition("=")
        run_dir, _, offset = run_dir.partition("@")
        label = label or os.path.basename(run_dir.rstrip("/"))
        df, _ = load_curve(run_dir)
        df["env_steps"] += int(offset or 0)
        if args.max_steps:
            df = df[df["env_steps"] <= args.max_steps]
        smooth = df["mean_distance"].rolling(args.smooth, min_periods=1).mean()
        line, = ax.plot(df["env_steps"], smooth, label=label, lw=1.4)
        if "eval_mean_distance" in df.columns:
            ev = df.dropna(subset=["eval_mean_distance"])
            if not ev.empty:
                ax.scatter(ev["env_steps"], ev["eval_mean_distance"], color=line.get_color(),
                           marker="x", s=28, label=f"{label} (greedy eval)")
    if args.flag_x:
        ax.axhline(args.flag_x, color="grey", ls="--", lw=0.8)
        ax.annotate("flag", (ax.get_xlim()[0], args.flag_x), va="bottom", fontsize=8, color="grey")
    ax.set_xlabel("environment steps")
    ax.set_ylabel("mean distance (x position), last 10 episodes")
    ax.set_title(args.title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=120)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
