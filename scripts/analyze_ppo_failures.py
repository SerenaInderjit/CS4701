"""Why does sampled PPO finish 1-1 less often than greedy PPO?

Usage:
    python scripts/analyze_ppo_failures.py --run data/runs/ppo_20261012_144448

Two pieces of evidence, both written to data/plots/<run name>/ and
data/results/ppo_failures.json:

1. Where the sampled episodes die. Read from the `<name>_sampled` episodes
   in data/results/baselines.json (run scripts/evaluate_ppo.py first): the
   final x position of every episode that did not reach the flag, binned.

2. How confident the policy is along the greedy trajectory. One greedy
   episode is replayed and, at every step, the probability the policy puts on
   the greedy action is recorded together with Mario's x position. The
   product of those probabilities is the chance that a *sampling* agent
   reproduces the greedy run exactly. Low-confidence steps that line up with
   the sampled death positions are the steps where sampling goes wrong.

The emulator and the network are deterministic, so one greedy episode is the
greedy behaviour; there is nothing to average over.
"""
import argparse
import json
import math
import os
import sys
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.algorithms.cnn import ConvolutionalNeuralNetwork
from src.environment.mario_environment import make_training_environment
from src.environment.reward import reward_config_from_dict
from src.training.checkpoint import load_checkpoint
from src.training.config import load_config

BIN = 100  # px

# SIMPLE_MOVEMENT: 0 NOOP, 1 right, 2 right+A, 3 right+B, 4 right+A+B, 5 A, 6 left.
# Several actions are near-duplicates (right+A vs right+A+B both jump right),
# so the policy can be decisive about *what to do* while spreading probability
# over equivalent buttons. Grouping by "jump or not" measures that decision.
JUMP_ACTIONS = (2, 4, 5)


def greedy_trace(env, model, timeout):
    """One greedy episode: per-step x position, greedy-action probability, entropy."""
    trace = []
    observation = env.reset()["observation"]
    for _ in range(timeout):
        tensor = torch.as_tensor(np.asarray(observation), dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            probs = torch.softmax(model(tensor), dim=-1).squeeze(0).numpy()
        action = int(np.argmax(probs))
        p_jump = float(probs[list(JUMP_ACTIONS)].sum())
        p_same_group = p_jump if action in JUMP_ACTIONS else 1.0 - p_jump
        entropy = float(-(probs * np.log(probs + 1e-12)).sum())
        result = env.step(action)
        trace.append({
            "x_pos": int(result["info"].get("x_pos", 0)),
            "action": action,
            "p_greedy": float(probs[action]),
            "p_jump": p_jump,
            "p_same_group": p_same_group,
            "entropy": entropy,
        })
        observation = result["observation"]
        if result["episode_ended"]:
            trace[-1]["flag_get"] = bool(result["info"].get("flag_get", False))
            break
    return trace


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--results", default="data/results/baselines.json")
    parser.add_argument("--name", default="ppo", help="label prefix used by evaluate_ppo.py")
    parser.add_argument("--timeout", type=int, default=2000)
    parser.add_argument("--plots-dir", default=None,
                        help="default: data/plots/<run name>/")
    parser.add_argument("--output", default="data/results/ppo_failures.json")
    args = parser.parse_args()
    if args.plots_dir is None:
        args.plots_dir = os.path.join("data", "plots", os.path.basename(args.run.rstrip("/")))

    config = load_config(os.path.join(args.run, "config.yaml"))
    checkpoint = args.checkpoint or os.path.join(args.run, "checkpoints", "best.pt")

    # 1. Sampled deaths.
    if not os.path.exists(args.results):
        sys.exit(f"Error: {args.results} not found. Run `python scripts/evaluate_ppo.py --run {args.run}` first.")
    with open(args.results) as f:
        episodes = [e for e in json.load(f) if e.get("policy") == f"{args.name}_sampled"]
    if not episodes:
        sys.exit(f"Error: no '{args.name}_sampled' episodes in {args.results}. Run `python scripts/evaluate_ppo.py` first.")
    deaths = [e["final_x_pos"] for e in episodes if not e["flag_get"]]
    death_bins = Counter((x // BIN) * BIN for x in deaths)

    # 2. Greedy confidence.
    env = make_training_environment(
        frame_skip=config["frame_skip"],
        num_stack=config["num_stack"],
        frame_size=(config["frame_size"], config["frame_size"]),
        reward_config=reward_config_from_dict(config),
        level=config.get("level", "1-1"),
    )
    model = ConvolutionalNeuralNetwork(
        output_dim=env.num_actions,
        conv_channels=tuple(config.get("conv_channels", [64, 128, 128])),
        hidden_dim=config.get("hidden_dim", 1024),
        frame_size=config["frame_size"],
    )
    load_checkpoint(checkpoint, model)
    model.eval()
    try:
        trace = greedy_trace(env, model, args.timeout)
    finally:
        env.close()

    p = np.array([t["p_greedy"] for t in trace])
    xs = np.array([t["x_pos"] for t in trace])
    pg = np.array([t["p_same_group"] for t in trace])
    log_p_total = float(np.log(p).sum())
    log_pg_total = float(np.log(pg).sum())
    uncertain = [t for t in trace if t["p_greedy"] < 0.5]

    # Lowest-confidence step inside each death bin (if the greedy run passed it).
    per_bin = []
    for start, count in sorted(death_bins.items(), key=lambda kv: -kv[1]):
        in_bin = [t for t in trace if start <= t["x_pos"] < start + BIN]
        per_bin.append({
            "x_from": int(start),
            "x_to": int(start + BIN),
            "sampled_deaths": int(count),
            "greedy_steps_in_bin": len(in_bin),
            "min_p_greedy_in_bin": min((t["p_greedy"] for t in in_bin), default=None),
            "mean_p_greedy_in_bin": float(np.mean([t["p_greedy"] for t in in_bin])) if in_bin else None,
            "min_p_same_group_in_bin": min((t["p_same_group"] for t in in_bin), default=None),
        })

    in_death_bins = [t["p_greedy"] for t in trace if (t["x_pos"] // BIN) * BIN in death_bins]
    outside = [t["p_greedy"] for t in trace if (t["x_pos"] // BIN) * BIN not in death_bins]

    summary = {
        "checkpoint": checkpoint,
        "sampled_episodes": len(episodes),
        "sampled_completion_rate": sum(e["flag_get"] for e in episodes) / len(episodes),
        "sampled_failures": len(deaths),
        "greedy_steps": len(trace),
        "greedy_flag_get": bool(trace[-1].get("flag_get", False)),
        "mean_p_greedy": float(p.mean()),
        "median_p_greedy": float(np.median(p)),
        "steps_with_p_greedy_below_0.5": len(uncertain),
        "prob_sampling_reproduces_greedy_run": math.exp(log_p_total),
        "log10_prob_sampling_reproduces_greedy_run": log_p_total / math.log(10),
        "mean_p_same_group": float(pg.mean()),
        "steps_with_p_same_group_below_0.9": int((pg < 0.9).sum()),
        "log10_prob_sampling_reproduces_greedy_jump_pattern": log_pg_total / math.log(10),
        "mean_p_greedy_in_death_bins": float(np.mean(in_death_bins)) if in_death_bins else None,
        "mean_p_greedy_elsewhere": float(np.mean(outside)) if outside else None,
        "death_bins": per_bin,
    }
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        json.dump({"summary": summary, "greedy_trace": trace}, f, indent=2)

    # Plot: confidence along the greedy run on top, sampled deaths below.
    os.makedirs(args.plots_dir, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True,
                                   gridspec_kw={"height_ratios": [2, 1]})
    ax1.plot(xs, p, lw=0.8, color="#2b6cb0", label="P(greedy action)")
    ax1.plot(xs, pg, lw=0.8, color="#dd6b20", label="P(same jump/no-jump choice as greedy)")
    ax1.axhline(0.5, color="grey", lw=0.6, ls="--")
    ax1.legend(loc="lower left", fontsize=8)
    ax1.set_ylabel("probability")
    ax1.set_ylim(0, 1.02)
    ax1.set_title("PPO policy confidence along the greedy run (top) vs. where sampled runs die (bottom)")
    if death_bins:
        starts = sorted(death_bins)
        ax2.bar(starts, [death_bins[s] for s in starts], width=BIN * 0.9, align="edge", color="#c53030")
        for s in starts:
            ax1.axvspan(s, s + BIN, color="#c53030", alpha=0.08)
    ax2.set_ylabel(f"sampled deaths\n(per {BIN} px)")
    ax2.set_xlabel("Mario x position")
    fig.tight_layout()
    fig.savefig(os.path.join(args.plots_dir, "confidence_vs_deaths.png"), dpi=120)
    plt.close(fig)

    print(json.dumps(summary, indent=2))
    print(f"Wrote {args.output} and {args.plots_dir}/confidence_vs_deaths.png")


if __name__ == "__main__":
    main()
