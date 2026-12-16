"""Evaluate a trained DQN checkpoint with the shared harness.

Three variants are merged into the output file:

  * 'dqn_greedy'  : always takes the argmax action (epsilon = 0).
  * 'dqn_eps005'  : epsilon-greedy with epsilon = 0.05 (--epsilon), the
                     standard DQN evaluation protocol. This is the honest
                     estimate, because the agent is trained with exploration.
  * 'dqn_greedy_noop' : greedy after 0, 1, ..., 30 no-op actions at the start
                     (Mnih et al. 2015 no-op starts), one episode per offset.
                     Greedy play and the emulator are deterministic, so plain
                     greedy repeats one trajectory; the offsets show whether
                     it finishes from every start, not from one memorized path.
"""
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


class NoopStartEnvironment:
    """Begin episode i with offsets[i] no-op actions; everything else passes through."""

    def __init__(self, environment, offsets):
        self.environment = environment
        self.offsets = iter(offsets)

    def reset(self):
        result = self.environment.reset()
        for _ in range(next(self.offsets)):
            result = self.environment.step(0)  # SIMPLE_MOVEMENT[0] is NOOP
        return result

    def __getattr__(self, name):
        return getattr(self.environment, name)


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
    parser.add_argument("--epsilon", type=float, default=EVAL_EPSILON,
                        help="epsilon of the epsilon-greedy variant (default: 0.05)")
    parser.add_argument("--noop-starts", type=int, default=31,
                        help="greedy episodes with 0..N-1 no-op starts, one per offset (0 to skip)")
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
        (policy_label(f"{args.name}_greedy", args.level), 0.0, env, greedy_n),
        (policy_label(f"{args.name}_eps{round(args.epsilon * 100):03d}", args.level), args.epsilon, env,
         args.episodes),
    ]
    if args.noop_starts > 0:
        noop_env = NoopStartEnvironment(env, range(args.noop_starts))
        variants.append((policy_label(f"{args.name}_greedy_noop", args.level), 0.0, noop_env, args.noop_starts))
    all_results = {}
    try:
        for label, epsilon, environment, n in variants:
            model = ConvolutionalNeuralNetwork(
                output_dim=env.num_actions,
                conv_channels=tuple(config.get("conv_channels", [32, 64, 64])),
                hidden_dim=config.get("hidden_dim", 512),
                frame_size=config["frame_size"],
                in_channels=int(config.get("num_stack", 4)),
                dueling=bool(config.get("dueling", False)),
            )
            policy = DQNPolicy(model, checkpoint_path=checkpoint, device=device, epsilon=epsilon)
            results = evaluate(environment, policy, num_episodes=n, timeout=args.timeout, metadata=metadata)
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
