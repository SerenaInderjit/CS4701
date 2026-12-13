"""Upload local run checkpoints to Hugging Face Hub (top runs by distance)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.artifacts.hub import push_runs  # noqa: E402
from src.paths import RUNS_DIR  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Upload checkpoints to Hugging Face Hub")
    parser.add_argument("--repo-id", required=True, help="e.g. username/mario-ppo")
    parser.add_argument("--run-id", default=None, help="only push this run (default: top runs)")
    parser.add_argument("--max-runs", type=int, default=10, help="top N runs by best distance")
    parser.add_argument("--include-top-k", action="store_true", help="also push periodic top-3 checkpoints")
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args(argv)

    uploads = push_runs(
        repo_id=args.repo_id, run_id=args.run_id, max_runs=args.max_runs,
        include_top_k=args.include_top_k, private=args.private,
    )
    if not uploads:
        print(f"Nothing to upload — no runs with checkpoints in {RUNS_DIR}", file=sys.stderr)
        return 1
    print(f"Uploaded {len(uploads)} file(s) to https://huggingface.co/{args.repo_id}")
    for path in uploads:
        print(f"  {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
