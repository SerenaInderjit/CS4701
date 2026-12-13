import hashlib
import importlib.util
import json
from pathlib import Path

import pytest
import torch
import yaml
from safetensors.torch import load_file

from src.algorithms.cnn import ConvolutionalNeuralNetwork

REPO_ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("export_model_weights", REPO_ROOT / "scripts/export_model_weights.py")
exporter = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(exporter)


def make_fake_run(tmp_path, *, algorithm=None, num_stack=2, conv_channels=(8, 16, 16),
                  hidden_dim=32, frame_size=36, name="ppo_fake"):
    run_dir = tmp_path / name
    (run_dir / "checkpoints").mkdir(parents=True)
    config = {"conv_channels": list(conv_channels), "hidden_dim": hidden_dim,
              "frame_size": frame_size, "num_stack": num_stack, "num_actions": 7}
    if algorithm:
        config["algorithm"] = algorithm
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config))
    model = ConvolutionalNeuralNetwork(output_dim=7, conv_channels=conv_channels, hidden_dim=hidden_dim,
                                       frame_size=frame_size, in_channels=num_stack)
    payload = {"model_state_dict": model.state_dict(),
               "optimizer_state_dict": {"state": {}, "param_groups": [{"lr": 0.001}]},
               "additional_state": {"junk": "must be ignored"}}
    checkpoint = run_dir / "checkpoints" / "best.pt"
    torch.save(payload, str(checkpoint))
    return run_dir, checkpoint, model


def test_export_writes_weights_only_and_sidecar(tmp_path):
    run_dir, checkpoint, model = make_fake_run(tmp_path)
    output = tmp_path / "out" / "fake.safetensors"
    metadata = tmp_path / "out" / "fake.json"
    assert exporter.main(["--run", str(run_dir), "--output", str(output), "--metadata", str(metadata)]) == 0

    loaded = load_file(str(output))
    assert set(loaded) == set(model.state_dict())
    for key, tensor in model.state_dict().items():
        assert torch.equal(loaded[key], tensor)

    sidecar = json.loads(metadata.read_text())
    assert sidecar["algorithm"] == "ppo"
    assert sidecar["architecture"] == {"conv_channels": [8, 16, 16], "hidden_dim": 32,
                                       "frame_size": 36, "in_channels": 2, "output_dim": 7}
    assert sidecar["dtype"] == "float32"
    assert sidecar["num_parameters"] == sum(p.numel() for p in model.parameters())
    assert sidecar["source_checkpoint_sha256"] == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert sidecar["exported_weights_sha256"] == hashlib.sha256(output.read_bytes()).hexdigest()
    assert sidecar["source_checkpoint"] == str(checkpoint)
    assert "git_commit" in sidecar


def test_export_defaults_and_inference(tmp_path, monkeypatch):
    run_dir, _, _ = make_fake_run(tmp_path)
    monkeypatch.chdir(tmp_path)
    assert exporter.main(["--run", str(run_dir)]) == 0
    assert (tmp_path / "models" / "ppo_fake.safetensors").exists()
    assert exporter.infer_algorithm({}, "runs/dqn_x") == "dqn"
    assert exporter.infer_algorithm({"algorithm": "dqn"}, "runs/ppo_x") == "dqn"
    ppo = exporter.resolve_architecture({}, "ppo")
    dqn = exporter.resolve_architecture({"num_stack": 2, "num_actions": 4}, "dqn")
    assert ppo["conv_channels"] == [64, 128, 128] and ppo["hidden_dim"] == 1024
    assert dqn["conv_channels"] == [32, 64, 64] and dqn["in_channels"] == 2 and dqn["output_dim"] == 4


def test_export_fails_hard_on_architecture_mismatch(tmp_path):
    run_dir, _, _ = make_fake_run(tmp_path, hidden_dim=64)
    wrong = ConvolutionalNeuralNetwork(output_dim=7, conv_channels=(8, 16, 16), hidden_dim=32,
                                        frame_size=36, in_channels=2)
    torch.save({"model_state_dict": wrong.state_dict()}, str(run_dir / "checkpoints" / "best.pt"))
    with pytest.raises(RuntimeError):
        exporter.export_weights(str(run_dir), output=str(tmp_path / "x.safetensors"))
