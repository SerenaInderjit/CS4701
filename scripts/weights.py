"""Model weight artifact commands (export/push/pull)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))
from helpers import add_repo_to_path

add_repo_to_path()

# Re-exports for tests/compat.
from src.artifacts.weights import export_weights, infer_algorithm, resolve_architecture, sha256_file as _sha256  # noqa: E402
from src.artifacts.hub import pull_runs, push_runs  # noqa: E402
from src.paths import RUNS_DIR  # noqa: E402


def cmd_export(args) -> int:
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


def cmd_push(args) -> int:
    uploads = push_runs(repo_id=args.repo_id, run_id=args.run_id, max_runs=args.max_runs,
                        include_top_k=args.include_top_k, private=args.private)
    if not uploads:
        print(f"Nothing to upload — no runs with checkpoints in {RUNS_DIR}", file=sys.stderr)
        return 1
    print(f"Uploaded {len(uploads)} file(s) to https://huggingface.co/{args.repo_id}")
    for path in uploads:
        print(f"  {path}")
    return 0


def cmd_pull(args) -> int:
    moved = pull_runs(repo_id=args.repo_id, run_id=args.run_id)
    print(f"Restored {len(moved)} file(s) under {RUNS_DIR}")
    for path in moved:
        print(f"  {path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Model weight artifact commands")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("export", help="export weights-only safetensors from a training run")
    p.add_argument("--run", required=True)
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--algorithm", choices=["ppo", "dqn"], default=None)
    p.add_argument("--output", default=None)
    p.add_argument("--metadata", default=None)
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("push", help="upload checkpoints to Hugging Face Hub")
    p.add_argument("--repo-id", required=True)
    p.add_argument("--run-id", default=None)
    p.add_argument("--max-runs", type=int, default=10)
    p.add_argument("--include-top-k", action="store_true")
    p.add_argument("--private", action="store_true")
    p.set_defaults(func=cmd_push)

    p = sub.add_parser("pull", help="download checkpoints from Hugging Face Hub")
    p.add_argument("--repo-id", required=True)
    p.add_argument("--run-id", default=None)
    p.set_defaults(func=cmd_pull)
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
