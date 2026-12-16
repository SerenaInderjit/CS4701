"""Serve an exported weights-only model over HTTP.

Usage:
    PYTHONPATH=$PWD .venv/bin/python scripts/serve_model.py \\
        --weights models/ppo_1-1.safetensors --metadata models/ppo_1-1.json \\
        --host 127.0.0.1 --port 8100
"""

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import uvicorn

from src.serving.app import DEFAULT_METADATA, DEFAULT_WEIGHTS, create_app
from src.serving.predictor import ModelPredictor


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Serve an exported model (safetensors weights)")
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS), help="path to .safetensors weights")
    parser.add_argument("--metadata", default=str(DEFAULT_METADATA), help="path to sidecar JSON")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8100)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    predictor = ModelPredictor(args.weights, args.metadata)
    uvicorn.run(create_app(predictor), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
