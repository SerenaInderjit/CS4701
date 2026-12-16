"""Weights-only model predictor for exported CNN artifacts.

Loads a ``.safetensors`` weights file plus its sidecar JSON metadata,
rebuilds the :class:`ConvolutionalNeuralNetwork` described by the
sidecar's ``architecture`` block, and serves greedy predictions for a
single observation or a batch. Observation tensors are passed to the
CNN as-is: ``ConvolutionalNeuralNetwork.forward`` divides by 255
internally.
"""

import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from src.algorithms.cnn import ConvolutionalNeuralNetwork


class ModelPredictor:
    def __init__(self, weights_path, metadata_path, device="cpu"):
        self.weights_path = Path(weights_path)
        self.metadata_path = Path(metadata_path)
        self.device = device

        with open(self.metadata_path) as f:
            self._metadata = json.load(f)

        arch = self._metadata.get("architecture", {}) or {}
        self.algorithm = self._metadata.get("algorithm", "ppo")
        self.conv_channels = tuple(arch.get("conv_channels", (64, 128, 128)))
        self.hidden_dim = int(arch.get("hidden_dim", 1024))
        self.frame_size = int(arch.get("frame_size", 84))
        self.in_channels = int(arch.get("in_channels", 4))
        self.output_dim = int(arch.get("output_dim", 7))
        self._expected_shape = (self.in_channels, self.frame_size, self.frame_size)

        state_dict = load_file(str(self.weights_path), device=device)
        self.model = ConvolutionalNeuralNetwork(
            output_dim=self.output_dim,
            conv_channels=self.conv_channels,
            hidden_dim=self.hidden_dim,
            frame_size=self.frame_size,
            in_channels=self.in_channels,
        )
        self.model.load_state_dict(state_dict, strict=True)
        self.model.to(device)
        self.model.eval()

    @property
    def metadata(self):
        return dict(self._metadata)

    def health(self):
        num_parameters = self._metadata.get("num_parameters")
        if num_parameters is None:
            num_parameters = sum(p.numel() for p in self.model.parameters())
        return {
            "status": "ok",
            "model_loaded": True,
            "algorithm": self.algorithm,
            "num_parameters": int(num_parameters),
        }

    def _to_tensor(self, observation):
        """Validate one observation and return a float32 tensor (C, H, W)."""
        if isinstance(observation, torch.Tensor):
            arr = observation.detach().cpu().numpy()
        else:
            try:
                arr = np.asarray(observation, dtype=np.float32)
            except (ValueError, TypeError) as exc:
                raise ValueError(
                    f"observation must be a rectangular numeric array with "
                    f"shape {self._expected_shape}: {exc}"
                ) from exc
        if arr.dtype == object or arr.ndim != 3 or tuple(arr.shape) != self._expected_shape:
            raise ValueError(
                f"observation must have shape {self._expected_shape} "
                f"(in_channels, frame_size, frame_size), got shape {tuple(arr.shape)}"
            )
        return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).to(self.device)

    def _format(self, logits_row):
        values = [float(v) for v in logits_row]
        greedy = int(max(range(len(values)), key=lambda i: values[i]))
        if self.algorithm == "dqn":
            return {"greedy_action": greedy, "q_values": values, "probabilities": None}
        probs = torch.softmax(torch.tensor(values, dtype=torch.float32), dim=0)
        return {
            "greedy_action": greedy,
            "logits": values,
            "probabilities": [float(p) for p in probs.tolist()],
        }

    def predict(self, observation):
        tensor = self._to_tensor(observation).unsqueeze(0)
        with torch.no_grad():
            logits = self.model(tensor)
        return self._format(logits[0].cpu().tolist())

    def predict_batch(self, observations):
        observations = list(observations)
        if not observations:
            raise ValueError("observations must contain at least one observation")
        batch = torch.stack([self._to_tensor(obs) for obs in observations])
        with torch.no_grad():
            logits = self.model(batch)
        return [self._format(row) for row in logits.cpu().tolist()]
