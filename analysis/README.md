# Analysis data export (for the R regression notebook)

`scripts/export_analysis_data.py` turns the raw experiment logs into three
tidy JSON files that a downstream R notebook can load and model. This
directory documents the input/output schemas so the R side never has to
guess what Python produced.

**Python does no statistics** beyond the simple per-group means and sample
standard deviations in `summary.json`. All regression modelling, hypothesis
testing, etc. belongs in R.

## Usage

```bash
# From the repo root, with the intended full runs:
python scripts/export_analysis_data.py

# Explicit inputs / output location:
python scripts/export_analysis_data.py \
    --baselines data/results/baselines.json \
    --output-dir analysis/data \
    --ppo-run data/runs/ppo_20261012_144448 \
    --dqn-run data/runs/dqn_YYYYMMDD_HHMMSS
```

All three outputs are written with `json.dump(..., indent=2)`.

### Defaults and run-selection whitelist (why only these runs?)

Defaults are deliberately a **whitelist, not a glob over every run**:

| Flag | Default |
|---|---|
| `--baselines` | `data/results/baselines.json` |
| `--output-dir` | `analysis/data` |
| `--ppo-run` | `data/runs/ppo_20261012_144448` **if it exists** |
| `--dqn-run` | the latest `data/runs/dqn_*` directory (lexicographically last timestamped name) **if any exists** |

Rationale: `data/runs/` accumulates throwaway and smoke-test runs (e.g. the
5-update `ppo_20261002_202045` run). Globbing in every run would silently mix
those into the analysis, making results depend on whatever happens to be on
disk. Whitelisting the intended full PPO run plus the newest DQN run keeps
the exported analysis reproducible and matched to the runs described in the
write-up. Pass `--ppo-run` / `--dqn-run` explicitly to override.

Relative default paths are resolved against the current working directory
(so run the exporter from the repo root, as above).

Behaviour when defaults or explicit runs are missing:

- Explicitly passed `--ppo-run` / `--dqn-run` directory that does not exist
  → **hard error** (non-zero exit, nothing written).
- Included run missing `metrics.jsonl` → **hard error** (for explicit runs in
  particular; malformed JSON lines or a non-mapping `config.yaml` also error).
- Missing `--baselines` file → **hard error**.
- No default PPO run → warning on stderr, that run is skipped.
- No DQN run found → warning on stderr; `training.json` then contains the
  PPO rows only. That is fine — episodes and summary are unaffected.
- Missing `config.yaml` in an included run → warning on stderr; rows are
  exported without `hyper_*` fields.
- Non-scalar hyperparameters skipped during flattening are listed in a
  warning on stderr (see below).

Outputs are only written after all inputs have loaded successfully, so a
failed export does not leave partial files behind.

## Inputs

### Episode records: `--baselines` (default `data/results/baselines.json`)

A JSON list of episode objects. The fields the exporter reads:

| Field | Type | Required? | Notes |
|---|---|---|---|
| `policy` | string | yes (in practice) | e.g. `random`, `always_right`, `ppo_greedy`, `dqn_eps005` |
| `episode` | int | yes (in practice) | index within its policy, as recorded |
| `total_reward` | number | yes (in practice) | → `reward` |
| `max_x_pos` | number | yes (in practice) | → `distance` |
| `final_x_pos` | number or null | yes (in practice) | → `final_distance`; may be null |
| `flag_get` | bool | yes (in practice) | → `completion` |
| `length` | int | yes (in practice) | episode length in steps |
| `duration_seconds` | number | yes (in practice) | → `duration_s` |
| `level` | string | **optional** | e.g. `"1-2"`; defaults to `"1-1"` when absent/null |
| `seed`, `env_name`, `git_commit`, `checkpoint`, `device` | any scalar | **optional** | passed through; null when absent |
| `algorithm`, `deterministic` | string / bool | **optional** | win over inference when present (see below) |

Optional/future fields are always read with `.get(...)` and a default —
never hard-required — so older `baselines.json` files (which lack
`level`/`seed`/…) and newer ones export through the same code path.

### Training runs: a run directory

Each included run directory provides:

- `metrics.jsonl` — one JSON object per line (per PPO update / DQN step).
  PPO rows carry e.g. `update`, `policy_loss`, `value_loss`, `entropy`,
  `approx_kl`, `clip_fraction`, `explained_variance`, `mean_reward`,
  `mean_distance`, `best_distance`, `timestamp`. DQN rows carry e.g.
  `step`, `update`, `loss`, `td_error`, `q_mean`, `grad_norm`, `epsilon`,
  `mean_reward`, `mean_distance`, `best_distance`, `completion_rate`,
  optionally `eval_mean_distance` / `eval_completion_rate`, and `timestamp`.
- `config.yaml` — the run's resolved hyperparameters as a top-level mapping.

## Outputs

Written to `--output-dir` (default `analysis/data/`).

### 1. `episodes.json` — one row per episode, input order preserved

| Field | Type | Source / rule |
|---|---|---|
| `policy` | string | as recorded |
| `level` | string | record's `level`, else `"1-1"` |
| `algorithm` | string | record's `algorithm` if present, else inferred: prefix `ppo_` → `"ppo"`, `dqn_` → `"dqn"`, otherwise `"baseline"` |
| `deterministic` | bool or null | record's `deterministic` if present, else inferred (below); null when the label is unknown |
| `completion` | bool | `flag_get` |
| `distance` | number | `max_x_pos` |
| `final_distance` | number or null | `final_x_pos` |
| `length` | int | as recorded |
| `reward` | number | `total_reward` |
| `duration_s` | number | `duration_seconds` |
| `episode` | int | index within policy, as recorded |
| `seed`, `env_name`, `git_commit`, `checkpoint`, `device` | scalar or null | from the record; null when absent |

`deterministic` inference (applied to the policy label after stripping a
trailing level suffix such as `_1-2`, so `ppo_greedy_1-2` counts as greedy
and `always_right_1-2` counts as a constant policy):

- `*_greedy` → `true` (e.g. `ppo_greedy`, `dqn_greedy`, `ppo_greedy_1-2`)
- `dqn_eps*` / `*_eps*` → `false` (e.g. `dqn_eps005`, epsilon-greedy)
- `*_sampled` → `false` (e.g. `ppo_sampled`)
- constant policies `zero` / `always_right` (incl. level-suffixed
  variants such as `always_right_1-2`) → `true`
- `random` (incl. `random_1-2`) → `false`
- anything else → `null` (unknown; deliberately not guessed)

### 2. `summary.json` — per-(policy, level) aggregates

One row per `(policy, level)` group, sorted by policy then level. Pure
aggregation, no inference:

| Field | Type | Rule |
|---|---|---|
| `policy`, `level` | string | group keys |
| `n` | int | number of episodes in the group |
| `mean_distance`, `sd_distance` | number or null | over `distance`; `sd` is the sample SD (n−1) and is null when n < 2 |
| `mean_length`, `sd_length` | number or null | over `length`; `sd` null when n < 2 |
| `mean_reward` | number or null | over `reward` |
| `completion_rate` | number | fraction of episodes with `completion` true |
| `mean_duration_s` | number or null | over `duration_s` |

Means/SDs ignore missing/non-numeric values; a mean is null only if a group
has no numeric values for that field at all.

### 3. `training.json` — one row per `metrics.jsonl` line

Rows appear in run order (PPO run first, then DQN run) and in file order
within a run. Each row contains:

| Field | Rule |
|---|---|
| `run_id` | run directory name, e.g. `ppo_20261012_144448` |
| `algorithm` | inferred from the `run_id` prefix (`ppo_*` → `"ppo"`, `dqn_*` → `"dqn"`); falls back to a string `algorithm` value in `config.yaml`, else null |
| metric fields | **every numeric field present in the row is copied through** under its original name — `update`/`step`, `mean_distance`, `mean_reward`, `best_distance`, `completion_rate`, `entropy`, `policy_loss`, `value_loss`, `loss`, `td_error`, `epsilon`, `explained_variance`, and any future numeric metric. Non-numeric fields (e.g. `timestamp`, booleans) are dropped. Copy-through (rather than a fixed name whitelist) is deliberate: PPO and DQN log different metric sets, and new metrics should export without exporter changes. Fields absent from a row are simply absent from its JSON object (R reads them as `NA`). |
| `hyper_<key>` | one field per scalar hyperparameter from the run's `config.yaml`, e.g. `hyper_learning_rate`, `hyper_seed`, `hyper_gamma`, `hyper_lr_anneal`, `hyper_device` |

Hyperparameter flattening rules (top level only, no recursion):

- only `str` / `int` / `float` / `bool` values are kept, as `hyper_<key>`;
- lists (e.g. `conv_channels`), dicts (nested config blocks) and `None`
  values are **skipped** — they are named in a stderr warning, and they do
  not appear in the output at all. This keeps `training.json` flat/tidy for
  R: every column is a scalar, so `jsonlite` can build a plain data frame
  without ragged list-columns. The skipped values remain available in the
  original `config.yaml` if the notebook needs them.

## Consuming in R

The outputs are plain JSON arrays of flat objects, which is exactly what
`jsonlite` turns into a data frame:

```r
library(jsonlite)

episodes <- jsonlite::fromJSON("analysis/data/episodes.json")
summary  <- jsonlite::fromJSON("analysis/data/summary.json")
training <- jsonlite::fromJSON("analysis/data/training.json")
```

Notes for the R side:

- `fromJSON` (with its default `simplifyVector = TRUE`) gives one atomic
  column per field. JSON `null` becomes `NA` (e.g. `sd_distance` for
  `n < 2` groups, `deterministic` for unknown labels, absent
  `seed`/`checkpoint`/… provenance fields).
- `training.json` mixes two runs with different metric/hyperparameter sets;
  columns that a row lacks become `NA` after import. Filter on
  `algorithm`/`run_id` before modelling a single algorithm's curve.
- `deterministic` and `completion` import as logical columns — convert with
  `as.integer()`/`factor()` as the model requires.
- Regenerate the exports with the command above whenever
  `baselines.json` or a training run changes; do not edit the JSONs by hand.

## R regression

R 4.6.2 + `jsonlite, ggplot2, dplyr, broom, sandwich, lmtest`. No pandoc required.

```bash
Rscript analysis/regression.R
```

Modular code (each <200 lines): `analysis/regression.R` (entrypoint) sources
`analysis/R/{utils,models,plots_tables,io,q1..q5,run_all}.R`. The notebook
`analysis/regression.Rmd` sources the same entrypoint and calls `run_all()`.

**Models (Q1-Q5):** Q1 logistic `completion ~ policy` + HC1-robust OLS
`distance ~ policy` (reference=random), Holm-adjusted planned contrasts + Wilson
CIs. Q2 sampled-vs-greedy PPO reported descriptively (greedy is deterministic).
Q3 PPO-vs-DQN contrast (activates when DQN rows exist). Q4 `policy * level`
logistic/HC1-OLS (activates when >1 level). Q5 binned (50-update) OLS trend on
PPO training (`bin_mean_distance ~ bin`), reported as descriptive (autocorrelated).

Outputs: `analysis/results/regression_results.json`, `analysis/results/provenance.json`,
`analysis/results/tables/*.csv`, `analysis/plots/*.png`.
