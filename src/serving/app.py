"""FastAPI service wrapping :class:`ModelPredictor`.

``create_app(predictor)`` is dependency-injectable for tests.
``create_default_app()`` builds the predictor from the ``MODEL_WEIGHTS``
/ ``MODEL_METADATA`` environment variables (defaults:
``models/ppo_1-1.safetensors`` / ``models/ppo_1-1.json`` relative to the
repo root) and only loads a predictor if the weights file exists, so
importing this module never crashes on a missing artifact: ``/health``
then reports ``model_loaded=false`` and ``/predict`` returns 503.
"""

import os
from pathlib import Path
from typing import Any, List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.serving.predictor import ModelPredictor

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WEIGHTS = REPO_ROOT / "models" / "ppo_1-1.safetensors"
DEFAULT_METADATA = REPO_ROOT / "models" / "ppo_1-1.json"


class PredictRequest(BaseModel):
    observation: List[Any]


class PredictBatchRequest(BaseModel):
    observations: List[Any]


def _resolve_env_path(value, default):
    path = Path(value) if value else default
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path


def create_app(predictor: Optional[ModelPredictor] = None) -> FastAPI:
    app = FastAPI(title="CS4701 model service")
    app.state.predictor = predictor

    def _require_predictor():
        if predictor is None:
            raise HTTPException(status_code=503, detail="model not loaded")
        return predictor

    @app.get("/health")
    def health():
        if predictor is None:
            return {"status": "degraded", "model_loaded": False}
        return predictor.health()

    @app.get("/metadata")
    def metadata():
        return _require_predictor().metadata

    @app.post("/predict")
    def predict(request: PredictRequest):
        try:
            return _require_predictor().predict(request.observation)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/predict/batch")
    def predict_batch(request: PredictBatchRequest):
        try:
            predictions = _require_predictor().predict_batch(request.observations)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"predictions": predictions}

    return app


def create_default_app() -> FastAPI:
    """Build the app with a predictor loaded from env/default paths if present."""
    weights_path = _resolve_env_path(os.environ.get("MODEL_WEIGHTS"), DEFAULT_WEIGHTS)
    metadata_path = _resolve_env_path(os.environ.get("MODEL_METADATA"), DEFAULT_METADATA)
    predictor = None
    if weights_path.exists() and metadata_path.exists():
        try:
            predictor = ModelPredictor(weights_path, metadata_path)
        except Exception:
            # Degraded service (see /health) rather than a crash on import/startup.
            predictor = None
    app = create_app(predictor)
    app.state.weights_path = str(weights_path)
    app.state.metadata_path = str(metadata_path)
    return app


app = create_default_app()
