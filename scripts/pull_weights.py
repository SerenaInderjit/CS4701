"""Download run checkpoints from Hugging Face Hub into data/runs/."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.artifacts.hub import pull_runs  # noqa: E402
from src.paths import RUNS_DIR  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Download checkpoints from Hugging Face Hub")
    parser.add_argument("--repo-id", required=True, help="e.g. username/mario-ppo")
    parser.add_argument("--run-id", default=None, help="only download this run's files")
    args = parser.parse_args(argv)

    moved = pull_runs(repo_id=args.repo_id, run_id=args.run_id)
    print(f"Restored {len(moved)} file(s) under {RUNS_DIR}")
    for path in moved:
        print(f"  {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
