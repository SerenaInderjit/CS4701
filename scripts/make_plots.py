"""Regenerate every plot in data/plots/ from the saved runs and results.

Usage:
    python scripts/make_plots.py

This is the one place that records how each committed plot was made and
what it is called. It only reads finished runs and results files; it does not
train or evaluate anything (run the evaluation scripts first if the results
files are missing).

Output layout:
    data/plots/baseline_<timestamp>/   every policy in baselines.json (plot_results.py). The
                                       newest existing baseline_* folder is
                                       refreshed in place; a new timestamped
                                       folder is made only if none exists.
    data/plots/<run_id>/               plots of one run
        ppo_20261012_144448/ablations.png, confidence_vs_deaths.png
        dqn_20261215_130701/training_diagnostics.png
    data/plots/comparison/             plots across runs
        ppo_vs_dqn.png, ppo_1-2_transfer_vs_scratch.png,
        levels_mean_distance.png, levels_completion_rate.png

Pass --skip-failures to leave out the PPO failure analysis, the only step that
runs the emulator (one greedy episode, ~10 s).
"""
import argparse
import glob
import json
import os
import subprocess
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = "data/runs"
PLOTS = "data/plots"
COMPARISON = os.path.join(PLOTS, "comparison")

# The runs the plots are made from.
PPO = f"{RUNS}/ppo_20261012_144448"                       # main PPO run, 1-1
DQN = f"{RUNS}/dqn_20261215_130701"                       # main DQN run, 1-1
ABLATION_NO_NORM = f"{RUNS}/ppo_ablation_no_return_norm_20261212_191640"
ABLATION_NO_ENT = f"{RUNS}/ppo_ablation_no_entropy_20261212_191640"
SCRATCH_12 = f"{RUNS}/ppo12_scratch_20261212_174619"      # 1-2 from random weights
TRANSFER_12 = f"{RUNS}/ppo12_transfer_20261212_175645"    # 1-2 from the 1-1 agent
TRANSFER_12_LONG = f"{RUNS}/ppo12_transfer_long_20261212_205601"  # continues TRANSFER_12

FLAG_X = 3161


def run(*args):
    cmd = [sys.executable, *args]
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True, env={**os.environ, "PYTHONPATH": ROOT})


def env_steps(run_dir):
    """Environment steps a PPO run trained for (last update x rollout_size)."""
    with open(os.path.join(ROOT, run_dir, "config.yaml")) as f:
        rollout = int((yaml.safe_load(f) or {}).get("rollout_size", 2048))
    with open(os.path.join(ROOT, run_dir, "metrics.jsonl")) as f:
        last = max(json.loads(line)["update"] for line in f if line.strip())
    return last * rollout


def baseline_dir():
    existing = sorted(glob.glob(os.path.join(ROOT, PLOTS, "baseline_*")))
    return os.path.relpath(existing[-1], ROOT) if existing else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-failures", action="store_true")
    args = parser.parse_args()

    # 1-1: every policy against the baselines.
    out = baseline_dir()
    run("scripts/plot_results.py", *(["--plots-dir", out] if out else []))

    # One run each.
    run("scripts/plot_dqn_diagnostics.py", "--run", DQN)  # -> <run_id>/training_diagnostics.png
    run("scripts/plot_training_curves.py",
        "--run", f"{PPO}=full",
        "--run", f"{ABLATION_NO_NORM}=no return norm",
        "--run", f"{ABLATION_NO_ENT}=no entropy bonus",
        "--max-steps", str(env_steps(ABLATION_NO_ENT)),
        "--title", "PPO ablations on 1-1 (first 250 updates)",
        "--out", f"{PLOTS}/{os.path.basename(PPO)}/ablations.png")
    if not args.skip_failures:
        run("scripts/analyze_ppo_failures.py", "--run", PPO)  # -> <run_id>/confidence_vs_deaths.png

    # Across runs.
    run("scripts/plot_training_curves.py",
        "--run", f"{PPO}=PPO", "--run", f"{DQN}=DQN",
        "--flag-x", str(FLAG_X),
        "--title", "PPO vs DQN on 1-1",
        "--out", f"{COMPARISON}/ppo_vs_dqn.png")
    run("scripts/plot_training_curves.py",
        "--run", f"{SCRATCH_12}=scratch",
        "--run", f"{TRANSFER_12}=transfer from 1-1",
        # The continued run restarts its update count; shift it to start where
        # TRANSFER_12 stopped.
        "--run", f"{TRANSFER_12_LONG}@{env_steps(TRANSFER_12)}=transfer, continued",
        "--title", "PPO on 1-2: transfer from 1-1 vs scratch",
        "--out", f"{COMPARISON}/ppo_1-2_transfer_vs_scratch.png")
    run("scripts/plot_levels.py")  # -> comparison/levels_{mean_distance,completion_rate}.png

    print("All plots written under data/plots/")


if __name__ == "__main__":
    main()
