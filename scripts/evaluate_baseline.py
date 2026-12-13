"""Evaluate the baseline policies (random, always-right) with the shared harness.

Usage: ./run.sh eval  (or: python scripts/evaluate_baseline.py --episodes 5 --render)
"""
import argparse
import json
import os

import yaml

from src.environment.mario_environment import make_training_environment
from src.evaluation.evaluation import (
    env_name_for_level,
    evaluate,
    format_evaluation,
    policy_label,
    save_evaluation,
)
from src.policies.baselines import ConstantPolicy, RandomPolicy
from src.training.config import git_commit_hash


def build_policies(config_path, num_actions, seed=0):
    with open(config_path) as f:
        names = yaml.safe_load(f)["policies"]
    policies = {}
    for name in names:
        if name == "random":
            policies[name] = RandomPolicy(num_actions=num_actions, seed=seed)
        elif name == "always_right":
            policies[name] = ConstantPolicy(action=1)
        elif name == "zero":
            policies[name] = ConstantPolicy(action=0)
        else:
            raise ValueError(f"Unknown baseline policy: {name}")
    return policies


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--timeout", type=int, default=2000, help="max agent steps per episode")
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--output", default="data/results/baselines.json")
    parser.add_argument("--config", default="configs/baselines.yaml")
    parser.add_argument("--level", choices=["1-1", "1-2", "1-3", "1-4"], default="1-1")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    env_name = env_name_for_level(args.level)
    metadata = {
        "level": args.level,
        "env_name": env_name,
        "seed": args.seed,
        "algorithm": "baseline",
        "git_commit": git_commit_hash(),
    }

    environment = make_training_environment(env_name=env_name)
    policies = build_policies(args.config, environment.num_actions, seed=args.seed)

    all_results = {}
    try:
        for name, policy in policies.items():
            label = policy_label(name, args.level)
            results = evaluate(
                environment,
                policy,
                num_episodes=args.episodes,
                timeout=args.timeout,
                render=args.render,
                metadata=metadata,
            )
            all_results[label] = results
            print(format_evaluation(label, results))
    finally:
        environment.close()

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    merge_existing = []
    if os.path.exists(args.output):
        try:
            with open(args.output) as f:
                existing = json.load(f)
            if isinstance(existing, list):
                reran = set(all_results)
                merge_existing = [e for e in existing if e.get("policy") not in reran]
        except (json.JSONDecodeError, OSError):
            merge_existing = []
    save_evaluation(args.output, all_results, raw=True, keep=merge_existing)
    print(f"Saved results to {args.output}")


if __name__ == "__main__":
    main()
