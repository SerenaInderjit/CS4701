"""Export and load weights-only model artifacts.

The training checkpoint (.pt) is the full resume artifact. The exported
.safetensors file is the small, safe, serving/deploy artifact.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file

from src.algorithms.cnn import ConvolutionalNeuralNetwork
from src.training.config import git_commit_hash, load_config

ALGORITHM_DEFAULTS = {
    "ppo": {"conv_channels": (64, 128, 128), "hidden_dim": 1024},
    "dqn": {"conv_channels": (32, 64, 64), "hidden_dim": 512},
}


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def infer_algorithm(config: dict[str, Any], run_dir: str | Path) -> str:
    if str(config.get("algorithm", "")).lower() == "dqn":
        return "dqn"
    if Path(run_dir).name.startswith("dqn_"):
        return "dqn"
    return "ppo"


def resolve_architecture(config: dict[str, Any], algorithm: str) -> dict[str, Any]:
    defaults = ALGORITHM_DEFAULTS[algorithm]
    conv_channels = config.get("conv_channels", defaults["conv_channels"])
    return {
        "conv_channels": [int(c) for c in conv_channels],
        "hidden_dim": int(config.get("hidden_dim", defaults["hidden_dim"])),
        "frame_size": int(config.get("frame_size", 84)),
        "in_channels": int(config.get("in_channels", config.get("num_stack", 4))),
        "output_dim": int(config.get("output_dim", config.get("num_actions", 7))),
    }


def build_policy_cnn(architecture: dict[str, Any]) -> ConvolutionalNeuralNetwork:
    return ConvolutionalNeuralNetwork(
        output_dim=architecture["output_dim"],
        conv_channels=tuple(architecture["conv_channels"]),
        hidden_dim=architecture["hidden_dim"],
        frame_size=architecture["frame_size"],
        in_channels=architecture["in_channels"],
    )


def load_policy_state_dict(checkpoint_path: str | Path) -> dict[str, torch.Tensor]:
    # weights_only=False: trusted local training artifact (optimizer state
    # requires full unpickling). We extract model_state_dict only.
    payload = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "model_state_dict" not in payload:
        raise ValueError(
            f"checkpoint {checkpoint_path} has no 'model_state_dict' "
            f"(keys: {list(payload) if isinstance(payload, dict) else type(payload)})"
        )
    return payload["model_state_dict"]


def export_weights(
    run_dir: str | Path,
    checkpoint: str | Path | None = None,
    algorithm: str | None = None,
    output: str | Path | None = None,
    metadata: str | Path | None = None,
) -> dict[str, Any]:
    run_dir = Path(run_dir)
    config_path = run_dir / "config.yaml"
    config = load_config(str(config_path))
    resolved_algorithm = algorithm or infer_algorithm(config, run_dir)
    if resolved_algorithm not in ALGORITHM_DEFAULTS:
        raise ValueError(f"unknown algorithm {resolved_algorithm!r} (expected ppo|dqn)")
    architecture = resolve_architecture(config, resolved_algorithm)

    checkpoint_path = Path(checkpoint) if checkpoint else run_dir / "checkpoints" / "best.pt"
    output_path = Path(output) if output else Path("models") / f"{run_dir.name}.safetensors"
    metadata_path = Path(metadata) if metadata else output_path.with_suffix(".json")

    model = build_policy_cnn(architecture)
    model.load_state_dict(load_policy_state_dict(checkpoint_path), strict=True)

    tensors = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(output_path), metadata={"format": "cs4701-weights-v1", "algorithm": resolved_algorithm})

    sidecar = {
        "algorithm": resolved_algorithm,
        "architecture": architecture,
        "source_checkpoint": str(checkpoint_path),
        "source_checkpoint_sha256": sha256_file(checkpoint_path),
        "git_commit": git_commit_hash(),
        "config_path": str(config_path),
        "exported_weights_sha256": sha256_file(output_path),
        "num_parameters": int(sum(p.numel() for p in model.parameters())),
        "dtype": "float32",
    }
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(sidecar, indent=2, sort_keys=True) + "\n")
    return sidecar
