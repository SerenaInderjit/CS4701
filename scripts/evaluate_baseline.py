"""Evaluate baseline policies (random/always_right/zero) with the shared harness."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import yaml

_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))
from helpers import add_repo_to_path, add_level_seed_args, resolve_env_name, run_metadata, save_merged_eval

add_repo_to_path()

from src.environment.mario_environment import make_training_environment
from src.evaluation.evaluation import env_name_for_level, evaluate, format_evaluation, policy_label
from src.policies.baselines import ConstantPolicy, RandomPolicy


def build_policies(config_path, num_actions, seed=0):
    with open(config_path) as f:
        names = yaml.safe_load(f)["policies"]
    mapping = {"random": lambda: RandomPolicy(num_actions=num_actions, seed=seed),
               "always_right": lambda: ConstantPolicy(action=1),
               "zero": lambda: ConstantPolicy(action=0)}
    policies = {}
    for name in names:
        if name not in mapping:
            raise ValueError(f"Unknown baseline policy: {name}")
        policies[name] = mapping[name]()
    return policies


def main():
    parser = argparse.ArgumentParser(description="Evaluate baseline policies")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--timeout", type=int, default=2000)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--output", default="data/results/baselines.json")
    parser.add_argument("--config", default="configs/baselines.yaml")
    add_level_seed_args(parser)
    args = parser.parse_args()

    env_name = resolve_env_name(args)
    metadata = run_metadata(args, algorithm="baseline", env_name=env_name)
    env = make_training_environment(env_name=env_name)
    policies = build_policies(args.config, env.num_actions, seed=args.seed)

    all_results = {}
    try:
        for name, policy in policies.items():
            label = policy_label(name, args.level)
            results = evaluate(env, policy, num_episodes=args.episodes, timeout=args.timeout,
                               render=args.render, metadata=metadata)
            all_results[label] = results
            print(format_evaluation(label, results))
    finally:
        env.close()

    save_merged_eval(args.output, all_results)
    print(f"Saved results to {args.output}")


if __name__ == "__main__":
    main()
