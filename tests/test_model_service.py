import json
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from safetensors.torch import save_file

from src.algorithms.cnn import ConvolutionalNeuralNetwork
from src.serving.app import create_app, create_default_app
from src.serving.predictor import ModelPredictor

# frame_size>=36: conv8/4 -> 8x8, conv4/2 -> 3x3, conv3/1 -> 1x1.
TINY = dict(conv_channels=(8, 16, 16), hidden_dim=32, frame_size=36, in_channels=4, output_dim=7)
ZERO_OBS = np.zeros((TINY["in_channels"], TINY["frame_size"], TINY["frame_size"]))


def write_tiny_artifacts(tmp_path, algorithm="ppo", name="tiny", **arch_overrides):
    kwargs = dict(TINY)
    kwargs.update(arch_overrides)
    model = ConvolutionalNeuralNetwork(**kwargs)
    weights_path = tmp_path / f"{name}.safetensors"
    metadata_path = tmp_path / f"{name}.json"
    save_file(model.state_dict(), str(weights_path), metadata={"format": "cs4701-weights-v1"})
    sidecar = {
        "algorithm": algorithm,
        "architecture": {
            "conv_channels": list(kwargs["conv_channels"]), "hidden_dim": kwargs["hidden_dim"],
            "frame_size": kwargs["frame_size"], "in_channels": kwargs["in_channels"],
            "output_dim": kwargs["output_dim"],
        },
        "num_parameters": sum(p.numel() for p in model.parameters()),
        "dtype": "float32",
    }
    metadata_path.write_text(json.dumps(sidecar))
    return weights_path, metadata_path, sidecar


@pytest.fixture()
def tiny(tmp_path):
    weights_path, metadata_path, sidecar = write_tiny_artifacts(tmp_path)
    return {"predictor": ModelPredictor(weights_path, metadata_path), "sidecar": sidecar,
            "weights": weights_path, "metadata": metadata_path}


def test_predict_zeros_ppo(tiny):
    result = tiny["predictor"].predict(ZERO_OBS)
    assert set(result) == {"greedy_action", "logits", "probabilities"}
    assert sum(result["probabilities"]) == pytest.approx(1.0)
    assert result["greedy_action"] == int(np.argmax(result["logits"]))


def test_predict_accepts_list_and_rejects_bad_shape(tiny):
    single = tiny["predictor"].predict(ZERO_OBS)
    assert tiny["predictor"].predict(ZERO_OBS.tolist())["logits"] == pytest.approx(single["logits"])
    with pytest.raises(ValueError):
        tiny["predictor"].predict(np.zeros((4, 10, 10)))
    with pytest.raises(ValueError):
        tiny["predictor"].predict(np.zeros((36, 36)))


def test_predict_batch_and_dqn(tmp_path, tiny):
    results = tiny["predictor"].predict_batch([ZERO_OBS, ZERO_OBS])
    assert len(results) == 2
    assert results[0]["greedy_action"] == tiny["predictor"].predict(ZERO_OBS)["greedy_action"]
    w, m, _ = write_tiny_artifacts(tmp_path, algorithm="dqn", name="dqn")
    dqn = ModelPredictor(w, m).predict(ZERO_OBS)
    assert set(dqn) == {"greedy_action", "q_values", "probabilities"}
    assert dqn["probabilities"] is None and dqn["greedy_action"] == int(np.argmax(dqn["q_values"]))


def test_health_metadata_and_api(tiny):
    health = tiny["predictor"].health()
    assert health == {"status": "ok", "model_loaded": True, "algorithm": "ppo",
                      "num_parameters": tiny["sidecar"]["num_parameters"]}
    client = TestClient(create_app(tiny["predictor"]))
    assert client.get("/health").json()["model_loaded"] is True
    assert client.get("/metadata").json() == tiny["sidecar"]
    body = client.post("/predict", json={"observation": ZERO_OBS.tolist()}).json()
    assert sum(body["probabilities"]) == pytest.approx(1.0)
    assert client.post("/predict", json={"observation": [[[0.0]]]}).status_code == 422
    batch = client.post("/predict/batch", json={"observations": [ZERO_OBS.tolist(), ZERO_OBS.tolist()]})
    assert len(batch.json()["predictions"]) == 2


def test_degraded_and_default_app(tmp_path, monkeypatch, tiny):
    degraded = TestClient(create_app(None))
    assert degraded.get("/health").json() == {"status": "degraded", "model_loaded": False}
    assert degraded.get("/metadata").status_code == 503
    assert degraded.post("/predict", json={"observation": ZERO_OBS.tolist()}).status_code == 503
    monkeypatch.setenv("MODEL_WEIGHTS", str(tiny["weights"]))
    monkeypatch.setenv("MODEL_METADATA", str(tiny["metadata"]))
    assert TestClient(create_default_app()).get("/health").json()["model_loaded"] is True
    monkeypatch.setenv("MODEL_WEIGHTS", str(tmp_path / "missing.safetensors"))
    monkeypatch.setenv("MODEL_METADATA", str(tmp_path / "missing.json"))
    assert TestClient(create_default_app()).get("/health").json()["model_loaded"] is False
