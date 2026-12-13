"""Export weights-only .safetensors artifact from a training run checkpoint."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# Re-exports for tests/compat.
from src.artifacts.weights import (  # noqa: E402
    export_weights,
    infer_algorithm,
    resolve_architecture,
    sha256_file as _sha256,
)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Export weights-only .safetensors from a training run checkpoint")
    parser.add_argument("--run", required=True, help="run directory containing config.yaml")
    parser.add_argument("--checkpoint", default=None, help="checkpoint path (default <run>/checkpoints/best.pt)")
    parser.add_argument("--algorithm", choices=["ppo", "dqn"], default=None,
                        help="default: inferred from config/run name")
    parser.add_argument("--output", default=None, help="output .safetensors (default models/<run>.safetensors)")
    parser.add_argument("--metadata", default=None, help="sidecar JSON (default output with .json suffix)")
    args = parser.parse_args(argv)

    sidecar = export_weights(
        run_dir=args.run, checkpoint=args.checkpoint, algorithm=args.algorithm,
        output=args.output, metadata=args.metadata,
    )
    output = Path(args.output) if args.output else Path("models") / f"{Path(args.run).name}.safetensors"
    checkpoint = Path(args.checkpoint) if args.checkpoint else Path(args.run) / "checkpoints" / "best.pt"
    meta = Path(args.metadata) if args.metadata else output.with_suffix(".json")
    print(f"Exported {sidecar['algorithm']} weights: {output} ({output.stat().st_size / 1e6:.2f} MB)")
    print(f"Source checkpoint: {checkpoint} ({checkpoint.stat().st_size / 1e6:.2f} MB)")
    print(f"Metadata: {meta}")
    print(f"Parameters: {sidecar['num_parameters']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
