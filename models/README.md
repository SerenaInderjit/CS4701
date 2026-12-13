# Model artifacts

Two artifact types, separated on purpose. The full training checkpoint is
for *resuming training*; the exported weights file is for *serving*.

| Artifact | Contents | Size | Tracked? |
| --- | --- | --- | --- |
| Training checkpoint (`*.pt`, e.g. `data/runs/<run>/checkpoints/best.pt`) | Policy/online CNN `model_state_dict` + optimizer state (+ value net and a second optimizer in newer full checkpoints) + training metrics / extra state | ~77 MB today (policy CNN + Adam); ~154 MB for full PPO checkpoints with value net + 2 optimizers | No — gitignored; share via Hugging Face if needed |
| Exported weights (`models/*.safetensors` + `models/*.json` sidecar) | CNN weights only (`model_state_dict`), plus a small JSON sidecar with architecture, sha256 hashes, git commit, and parameter count | 26.9 MB for the PPO CNN (6,725,959 params, fp32); 6.8 MB for the DQN CNN (1,687,719 params, fp32) | Yes — the committed serving artifact (if `models/` is gitignored in your checkout, force-add the pair) |

Safety: `.safetensors` stores raw tensors with a JSON header — loading it
never executes code (unlike pickle-based `.pt` files). That is why the
serving path only loads `.safetensors`; `torch.load(..., weights_only=False)`
is confined to the offline exporter reading trusted local training artifacts.

## Export weights from a run

```bash
PYTHONPATH=$PWD .venv/bin/python scripts/export_model_weights.py \
  --run data/runs/ppo_20261012_144448 \
  --output models/ppo_1-1.safetensors
# sidecar written next to it as models/ppo_1-1.json
# options: --checkpoint PATH (default <run>/checkpoints/best.pt),
#          --algorithm ppo|dqn (default: inferred), --metadata PATH
```

The exporter builds the CNN from the run's `config.yaml`, loads the
checkpoint's `model_state_dict` with `strict=True` (fails hard on any
architecture mismatch), drops optimizer/value-net state, and prints the
weights and source-checkpoint sizes.

## Serve

```bash
PYTHONPATH=$PWD .venv/bin/python scripts/serve_model.py \
  --weights models/ppo_1-1.safetensors --metadata models/ppo_1-1.json \
  --host 127.0.0.1 --port 8100
```

Or via uvicorn / environment variables (defaults are the files above):

```bash
MODEL_WEIGHTS=models/ppo_1-1.safetensors MODEL_METADATA=models/ppo_1-1.json \
  PYTHONPATH=$PWD .venv/bin/python -m uvicorn src.serving.app:app --port 8100
```

API surface:

- `GET /health` — `{"status": "ok", "model_loaded": true, "algorithm": ..., "num_parameters": ...}` (degraded `model_loaded: false` when no weights are loaded)
- `GET /metadata` — the sidecar JSON
- `POST /predict` — `{"observation": [...]}` → `{"greedy_action": int, "logits": [...], "probabilities": [...]}` for PPO; DQN returns `q_values` instead of `logits` and `probabilities: null`
- `POST /predict/batch` — `{"observations": [[...], ...]}` → `{"predictions": [...]}`

Observations are nested lists shaped `(in_channels, frame_size, frame_size)`
— `(4, 84, 84)` for the current PPO/DQN runs — with pixel values in
`[0, 255]` (the CNN divides by 255 internally). Wrong shapes return 422.

```bash
# Build a zero observation payload and predict:
.venv/bin/python - <<'EOF' > /tmp/payload.json
import json, numpy as np
print(json.dumps({"observation": np.zeros((4, 84, 84)).tolist()}))
EOF
curl -s -X POST http://127.0.0.1:8100/predict \
  -H 'Content-Type: application/json' -d @/tmp/payload.json
curl -s http://127.0.0.1:8100/health
```
