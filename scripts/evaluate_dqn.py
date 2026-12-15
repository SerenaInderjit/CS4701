"""Evaluate a trained DQN checkpoint with the shared harness (greedy + eps)."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))
from helpers import add_repo_to_path, add_level_seed_args, resolve_env_name, run_metadata, save_merged_eval, wilson_interval

add_repo_to_path()

from src.algorithms.cnn import ConvolutionalNeuralNetwork
from src.environment.mario_environment import make_training_environment
from src.environment.reward import reward_config_from_dict
from src.evaluation.evaluation import env_name_for_level, evaluate, format_evaluation, policy_label
from src.policies.dqn_policy import DQNPolicy
from src.training.config import load_config, resolve_device, seed_everything

EVAL_EPSILON = 0.05


def main():
    parser = argparse.ArgumentParser(description="Evaluate a DQN checkpoint")
    parser.add_argument("--run", required=True, help="run directory, e.g. data/runs/dqn_...")
    parser.add_argument("--checkpoint", default=None, help="default: <run>/checkpoints/best.pt")
    parser.add_argument("--episodes", type=int, default=100, help="episodes for epsilon-greedy policy")
    parser.add_argument("--greedy-episodes", type=int, default=None, help="episodes for greedy policy")
    parser.add_argument("--timeout", type=int, default=2000)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", default="data/results/baselines.json")
    parser.add_argument("--name", default="dqn", help="policy label prefix")
    add_level_seed_args(parser)
    args = parser.parse_args()

    seed_everything(args.seed)
    checkpoint = args.checkpoint or os.path.join(args.run, "checkpoints", "best.pt")
    config = load_config(os.path.join(args.run, "config.yaml"))
    device = resolve_device(args.device)
    env_name = resolve_env_name(args)
    metadata = run_metadata(args, algorithm="dqn", env_name=env_name, checkpoint=checkpoint, device=device)
    env = make_training_environment(
        env_name=env_name, frame_skip=config["frame_skip"], num_stack=config["num_stack"],
        frame_size=(config["frame_size"], config["frame_size"]), reward_config=reward_config_from_dict(config),
    )

    greedy_n = args.greedy_episodes if args.greedy_episodes is not None else args.episodes
    variants = [
        (policy_label(f"{args.name}_greedy", args.level), 0.0, greedy_n),
        (policy_label(f"{args.name}_eps{int(EVAL_EPSILON * 100):03d}", args.level), EVAL_EPSILON, args.episodes),
    ]
    all_results = {}
    try:
        for label, epsilon, n in variants:
            model = ConvolutionalNeuralNetwork(
                output_dim=env.num_actions,
                conv_channels=tuple(config.get("conv_channels", [32, 64, 64])),
                hidden_dim=config.get("hidden_dim", 512),
                frame_size=config["frame_size"],
                in_channels=int(config.get("num_stack", 4)),
            )
            policy = DQNPolicy(model, checkpoint_path=checkpoint, device=device, epsilon=epsilon)
            results = evaluate(env, policy, num_episodes=n, timeout=args.timeout, metadata=metadata)
            all_results[label] = results
            print(format_evaluation(label, results))
            wins = sum(e["flag_get"] for e in results["episodes"])
            lo, hi = wilson_interval(wins, len(results["episodes"]))
            print(f"  completion {wins}/{len(results['episodes'])}  95% CI [{lo:.1%}, {hi:.1%}]")
    finally:
        env.close()

    save_merged_eval(args.output, all_results)
    print(f"Merged results into {args.output} (checkpoint: {checkpoint})")


if __name__ == "__main__":
    main()
