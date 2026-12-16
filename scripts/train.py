"""Train PPO on Super Mario Bros (default 1-1).

Usage: ./run.sh train  (or: python scripts/train.py --config configs/ppo.yaml)

Hyperparameters come from the YAML config file; any of them can be overridden
from the command line, e.g. ./run.sh train --updates 500 --device cpu.
Each run writes its resolved config, per-update metrics and episode log to
runs/ppo_<timestamp>/ (gitignored).
"""
import argparse
import json
import logging
import os
from datetime import datetime

import torch

from src.algorithms.ppo import PPO
from src.environment.mario_environment import make_training_environment
from src.evaluation.evaluation import env_name_for_level
from src.paths import RUNS_DIR
from src.training.config import load_config, save_config
from src.training.config import git_commit_hash, resolve_device, seed_everything
from src.training.rollout_buffer import RolloutBuffer
from src.training.trainer import Trainer
from src.environment.reward import RewardConfig


def main():
    parser = argparse.ArgumentParser(description="Train a PPO agent on Super Mario Bros")
    parser.add_argument("--config", type=str, default="configs/ppo.yaml")

    # Defaults are None so an explicit CLI arg always wins over the config file.
    parser.add_argument("--updates", type=int, default=None)
    parser.add_argument("--rollout-size", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--gamma", type=float, default=None)
    parser.add_argument("--gae-lambda", type=float, default=None)
    parser.add_argument("--epsilon", type=float, default=None, help="PPO clip range")
    parser.add_argument("--ent-coef", type=float, default=None, help="entropy bonus coefficient")
    parser.add_argument("--epochs", type=int, default=None, help="optimization epochs per rollout")
    parser.add_argument("--minibatch-size", type=int, default=None)
    parser.add_argument("--frame-skip", type=int, default=None)
    parser.add_argument("--num-stack", type=int, default=None)
    parser.add_argument("--checkpoint-dir", type=str, default=None)
    parser.add_argument("--checkpoint-every", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--level", type=str, default=None,
                        help="Mario level like 1-1..8-4 (sets env_name to SuperMarioBros-<level>-v0)")
    parser.add_argument("--env", dest="env_name", type=str, default=None,
                        help="explicit gym-super-mario-bros env id (overrides --level)")
    parser.add_argument("--normalize-returns", type=lambda v: v.lower() in ("1", "true", "yes"),
                        default=None, help="ablation: false trains the critic on raw returns")
    parser.add_argument("--init-from", type=str, default=None,
                        help="start from this checkpoint's weights (fine-tuning / transfer); "
                             "optimizer and update counter start fresh")
    parser.add_argument("--resume", action="store_true",
                        help="continue from the latest checkpoint in --checkpoint-dir")
    parser.add_argument("--run-dir", type=str, default=None,
                        help="where to write config/metrics (default data/runs/ppo_<timestamp>)")
    args = parser.parse_args()

    config = load_config(args.config)
    overrides = {k: v for k, v in vars(args).items()
                 if v is not None and k not in ("config", "resume", "run_dir", "level")}
    config.update(overrides)
    if args.level and not args.env_name:
        level = str(args.level).strip()
        if level.lower() in ("world1", "all-world1", "world-1") or "," in level:
            # multi-level training: pass through to make_training_environment parser
            config["env_name"] = level
        else:
            config["env_name"] = env_name_for_level(level)
    elif config.get("level") and not args.env_name:
        # Configs saved before --env existed store the level instead of env_name.
        config["env_name"] = env_name_for_level(str(config["level"]))
    config.setdefault("env_name", "SuperMarioBros-1-1-v0")
    config["device"] = resolve_device(config.get("device", "auto"))

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    seed_everything(config["seed"])

    level_tag = str(config.get("env_name", "env")).replace("SuperMarioBros-", "").replace("-v0", "").replace(",", "+")
    run_dir = args.run_dir or os.path.join(RUNS_DIR, f"ppo_{level_tag}_{datetime.now():%Y%m%d_%H%M%S}")
    run_name = os.path.basename(run_dir)
    checkpoint_dir = (
        args.checkpoint_dir
        or os.path.join(run_dir, config.get("checkpoint_dir", "checkpoints"))
    )
    config["checkpoint_dir"] = checkpoint_dir
    os.makedirs(run_dir, exist_ok=True)
    save_config(config, os.path.join(run_dir, "config.yaml"))
    with open(os.path.join(run_dir, "run.json"), "w") as f:
        json.dump({
            "git_commit": git_commit_hash(),
            "seed": config["seed"],
            "env_name": config["env_name"],
            "started_at": datetime.now().isoformat(),
        }, f, indent=2)
    logging.info(f"Run directory: {run_dir} (env={config['env_name']})")

    base = RewardConfig()
    s = config.get("reward_scale", 1.0)
    reward_config = RewardConfig(
        x_progress_weight=config.get("x_progress_weight", base.x_progress_weight) * s,
        time_penalty_weight=config.get("time_penalty_weight", base.time_penalty_weight) * s,
        death_penalty=config.get("death_penalty", base.death_penalty) * s,
        flag_bonus=config.get("flag_bonus", base.flag_bonus) * s,
        reward_clip=config.get("reward_clip", base.reward_clip) * s,
    )

    env = make_training_environment(
        env_name=config["env_name"],
        frame_skip=config["frame_skip"],
        num_stack=config["num_stack"],
        frame_size=(config["frame_size"], config["frame_size"]),
        reward_config=reward_config,
        seed=config.get("seed"),
    )

    agent = PPO(
        observation_shape=env.observation_shape,
        num_actions=env.num_actions,
        learning_rate=config["learning_rate"],
        gamma=config["gamma"],
        gae_lambda=config["gae_lambda"],
        epsilon=config["epsilon"],
        epochs=config["epochs"],
        minibatch_size=config["minibatch_size"],
        device=config["device"],
        conv_channels=tuple(config.get("conv_channels", [64, 128, 128])),
        hidden_dim=config.get("hidden_dim", 1024),
        ent_coef=config.get("ent_coef", 0.01),
        max_grad_norm=config.get("max_grad_norm", 0.5),
        normalize_returns=bool(config.get("normalize_returns", True)),
    )

    buffer = RolloutBuffer(
        capacity=config["rollout_size"],
        observation_shape=env.observation_shape,
    )

    trainer = Trainer(
        env=env,
        agent=agent,
        buffer=buffer,
        checkpoint_dir=checkpoint_dir,
        checkpoint_every=config["checkpoint_every"],
        run_dir=run_dir,
        lr_anneal=bool(config.get("lr_anneal", False)),
    )

    if config.get("init_from") and not args.resume:
        # Transfer: copy the networks (and the critic's return statistics)
        # from another run's checkpoint; optimizers and LR schedule start fresh.
        payload = torch.load(config["init_from"], map_location="cpu", weights_only=False)
        state = dict(payload.get("additional_state") or {})
        state.pop("policy_optimizer", None)
        state.pop("value_optimizer", None)
        if "policy_model" not in state and "model_state_dict" in payload:
            state["policy_model"] = payload["model_state_dict"]
        agent.load_state_dicts(state)
        logging.info(f"Initialized networks from {config['init_from']}")

    try:
        start = 1
        if args.resume:
            start = trainer.resume() + 1
            if start > config["updates"]:
                logging.info("Already trained past --updates; nothing to do")
                return
        trainer.train(config["updates"], start=start)
    finally:
        env.close()


if __name__ == "__main__":
    main()
