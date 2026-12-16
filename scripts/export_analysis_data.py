"""Export tidy JSONs for the downstream R regression notebook.

Reads episode records (``data/results/baselines.json``) and at most two
training runs (the pinned default PPO run and the latest DQN run, unless
runs are passed explicitly), then writes:

* ``episodes.json`` -- one tidy row per episode
* ``summary.json``  -- per-(policy, level) group aggregates
* ``training.json`` -- one row per ``metrics.jsonl`` line, with flattened
  scalar hyperparameters from ``config.yaml`` as ``hyper_<key>``

Python intentionally does no statistics beyond the simple group means /
sample standard deviations in ``summary.json``; regression modelling
happens in R. See ``analysis/README.md`` for the full schemas.

Usage:
    python scripts/export_analysis_data.py [--baselines PATH]
        [--output-dir analysis/data] [--ppo-run DIR] [--dqn-run DIR]
"""

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

import yaml

DEFAULT_BASELINES = "data/results/baselines.json"
DEFAULT_OUTPUT_DIR = "analysis/data"
DEFAULT_PPO_RUN = "data/runs/ppo_20261012_144448"
RUNS_DIR = "data/runs"

# Level suffixes appended to some policy labels, e.g. "_1-2" in
# "ppo_greedy_1-2" / "always_right_1-2" ("_1_2" is accepted as well).
_LEVEL_SUFFIX_RE = re.compile(r"_\d+[-_]\d+$")


class ExportError(Exception):
    """A fatal, user-facing export problem (bad input path or file)."""


def _strip_level_suffix(policy):
    return _LEVEL_SUFFIX_RE.sub("", policy)


def infer_algorithm(policy, record=None):
    """Algorithm for an episode row.

    The record's own ``algorithm`` wins when present; otherwise infer from
    the policy label prefix (``ppo_`` -> ``"ppo"``, ``dqn_`` -> ``"dqn"``,
    anything else -> ``"baseline"``).
    """
    if record is not None:
        algorithm = record.get("algorithm")
        if algorithm not in (None, ""):
            return str(algorithm)
    label = str(policy or "")
    if label.startswith("ppo_"):
        return "ppo"
    if label.startswith("dqn_"):
        return "dqn"
    return "baseline"


def infer_deterministic(policy, record=None):
    """Whether an episode row came from a deterministic policy.

    The record's own ``deterministic`` wins when present. Otherwise infer
    from the policy label after stripping a trailing level suffix such as
    ``_1-2`` (so ``ppo_greedy_1-2`` still counts as greedy):

    * ``*_greedy`` -> True
    * ``dqn_eps*`` / ``*_eps*`` (e.g. ``dqn_eps005``) -> False
    * ``*_sampled`` -> False
    * constant policies ``zero`` / ``always_right`` -> True
    * ``random`` -> False

    Unknown labels return None (unknown) rather than a guessed boolean.
    """
    if record is not None:
        deterministic = record.get("deterministic")
        if deterministic is not None:
            return bool(deterministic)
    if not policy:
        return None
    base = _strip_level_suffix(str(policy))
    if base == "greedy" or base.endswith("_greedy") or "_greedy_" in base:
        return True
    if base.startswith("dqn_eps") or "_eps" in base:
        return False
    if base == "sampled" or base.endswith("_sampled") or "_sampled_" in base:
        return False
    if (
        base in ("zero", "always_right")
        or base.startswith("zero_")
        or base.startswith("always_right_")
    ):
        return True
    if base == "random" or base.startswith("random_"):
        return False
    return None


def infer_run_algorithm(run_id, config=None):
    """Algorithm for a training run, from its ``dqn_*`` / ``ppo_*`` prefix.

    Falls back to a string ``algorithm`` value in ``config.yaml`` when the
    run directory name has neither prefix, else None.
    """
    if run_id.startswith("ppo_"):
        return "ppo"
    if run_id.startswith("dqn_"):
        return "dqn"
    if isinstance(config, dict):
        algorithm = config.get("algorithm")
        if isinstance(algorithm, str) and algorithm:
            return algorithm
    return None


def build_episode_row(record):
    """Map one raw baselines record to one tidy ``episodes.json`` row."""
    policy = record.get("policy")
    level = record.get("level")
    if level is None or level == "":
        level = "1-1"
    else:
        level = str(level)
    return {
        "policy": policy,
        "level": level,
        "algorithm": infer_algorithm(policy, record),
        "deterministic": infer_deterministic(policy, record),
        "completion": bool(record.get("flag_get", False)),
        "distance": record.get("max_x_pos"),
        "final_distance": record.get("final_x_pos"),
        "length": record.get("length"),
        "reward": record.get("total_reward"),
        "duration_s": record.get("duration_seconds"),
        "episode": record.get("episode"),
        "seed": record.get("seed"),
        "env_name": record.get("env_name"),
        "git_commit": record.get("git_commit"),
        "checkpoint": record.get("checkpoint"),
        "device": record.get("device"),
    }


def load_episodes(baselines_path):
    path = Path(baselines_path)
    if not path.is_file():
        raise ExportError(f"baselines file does not exist: {path}")
    try:
        with open(path) as f:
            records = json.load(f)
    except json.JSONDecodeError as exc:
        raise ExportError(f"invalid JSON in baselines file {path}: {exc}") from exc
    if not isinstance(records, list):
        raise ExportError(f"baselines file {path} must contain a JSON list of records")
    rows = []
    for i, record in enumerate(records):
        if not isinstance(record, dict):
            raise ExportError(f"baselines record {i} in {path} is not a JSON object")
        rows.append(build_episode_row(record))
    return rows


def _numeric_values(rows, key):
    return [
        row[key]
        for row in rows
        if isinstance(row.get(key), (int, float)) and not isinstance(row.get(key), bool)
    ]


def _mean(values):
    return sum(values) / len(values) if values else None


def _sd(values):
    # Sample standard deviation (n - 1); undefined (null) for n < 2.
    return statistics.stdev(values) if len(values) >= 2 else None


def summarize(episodes):
    """Group episode rows by (policy, level) with simple aggregates."""
    groups = {}
    for row in episodes:
        groups.setdefault((row["policy"], row["level"]), []).append(row)

    summary = []
    for (policy, level), rows in sorted(
        groups.items(), key=lambda item: (str(item[0][0]), str(item[0][1]))
    ):
        distances = _numeric_values(rows, "distance")
        lengths = _numeric_values(rows, "length")
        rewards = _numeric_values(rows, "reward")
        durations = _numeric_values(rows, "duration_s")
        summary.append(
            {
                "policy": policy,
                "level": level,
                "n": len(rows),
                "mean_distance": _mean(distances),
                "sd_distance": _sd(distances),
                "mean_length": _mean(lengths),
                "sd_length": _sd(lengths),
                "mean_reward": _mean(rewards),
                "completion_rate": (
                    sum(1 for row in rows if row["completion"]) / len(rows)
                    if rows
                    else None
                ),
                "mean_duration_s": _mean(durations),
            }
        )
    return summary


def flatten_hyperparameters(config):
    """Flatten scalar config values as ``hyper_<key>``.

    Only str/int/float/bool values are kept. Lists, dicts and None are
    skipped (their keys are returned in the skipped list so the caller can
    warn); nested mappings are not recursed into.
    """
    flat = {}
    skipped = []
    if not isinstance(config, dict):
        return flat, skipped
    for key, value in config.items():
        if isinstance(value, bool) or isinstance(value, (str, int, float)):
            flat[f"hyper_{key}"] = value
        else:
            skipped.append(str(key))
    return flat, skipped


def load_run_config(run_dir):
    path = Path(run_dir) / "config.yaml"
    if not path.is_file():
        print(f"warning: no config.yaml in training run {run_dir}; "
              "exporting metrics without hyper_* fields", file=sys.stderr)
        return {}
    try:
        with open(path) as f:
            config = yaml.safe_load(f)
    except yaml.YAMLError as exc:
        raise ExportError(f"invalid YAML in config {path}: {exc}") from exc
    if config is None:
        return {}
    if not isinstance(config, dict):
        raise ExportError(f"config {path} must contain a mapping at the top level")
    return config


def load_training_rows(run_dir):
    """Export rows for one training run directory.

    Each row carries ``run_id``/``algorithm``, every numeric metric field
    present in the ``metrics.jsonl`` line (non-numeric fields such as
    ``timestamp`` are dropped), and the run's scalar hyperparameters as
    ``hyper_<key>``.
    """
    run_dir = Path(run_dir)
    metrics_path = run_dir / "metrics.jsonl"
    if not metrics_path.is_file():
        raise ExportError(f"training run {run_dir} is missing metrics.jsonl")

    config = load_run_config(run_dir)
    hyper, skipped = flatten_hyperparameters(config)
    if skipped:
        print(f"warning: skipped non-scalar hyperparameters in {run_dir}/config.yaml: "
              f"{', '.join(skipped)}", file=sys.stderr)

    run_id = run_dir.name
    algorithm = infer_run_algorithm(run_id, config)

    rows = []
    with open(metrics_path) as f:
        for lineno, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ExportError(
                    f"invalid JSON in {metrics_path}:{lineno}: {exc}"
                ) from exc
            if not isinstance(record, dict):
                raise ExportError(f"metrics line {metrics_path}:{lineno} is not a JSON object")
            row = {"run_id": run_id, "algorithm": algorithm}
            for key, value in record.items():
                if key in row:
                    continue
                if isinstance(value, bool):
                    continue
                if isinstance(value, (int, float)):
                    row[key] = value
            for key, value in hyper.items():
                if key not in row:
                    row[key] = value
            rows.append(row)
    return rows


def resolve_run_dirs(ppo_run=None, dqn_run=None):
    """Decide which training runs to include.

    Explicitly passed runs must exist (hard error otherwise, handled by
    the caller via ExportError). Defaults are whitelisted, never a glob
    over all runs: the pinned PPO run if present, plus the latest
    ``data/runs/dqn_*`` directory (lexicographically last timestamped
    name) if any exists. A missing default PPO run or missing DQN run is
    a warning to stderr, not an error.
    """
    runs = []

    if ppo_run is not None:
        path = Path(ppo_run)
        if str(ppo_run) == "" or not path.is_dir():
            raise ExportError(f"--ppo-run directory does not exist: {ppo_run}")
        runs.append(path)
    else:
        default_ppo = Path(DEFAULT_PPO_RUN)
        if default_ppo.is_dir():
            runs.append(default_ppo)
        else:
            print(f"warning: default PPO run not found ({DEFAULT_PPO_RUN}); "
                  "skipping it", file=sys.stderr)

    if dqn_run is not None:
        path = Path(dqn_run)
        if str(dqn_run) == "" or not path.is_dir():
            raise ExportError(f"--dqn-run directory does not exist: {dqn_run}")
        runs.append(path)
    else:
        runs_root = Path(RUNS_DIR)
        candidates = []
        if runs_root.is_dir():
            candidates = sorted(p for p in runs_root.glob("dqn_*") if p.is_dir())
        if candidates:
            runs.append(candidates[-1])
        else:
            print("warning: no DQN run found under data/runs/dqn_*; "
                  "training.json will contain PPO rows only", file=sys.stderr)

    # Dedupe while preserving order (e.g. same dir passed for both flags).
    unique = []
    seen = set()
    for path in runs:
        key = str(path)
        if key not in seen:
            seen.add(key)
            unique.append(path)
    return unique


def _write_json(path, data):
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
        f.write("\n")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Export tidy episodes/summary/training JSONs for the R "
                    "regression notebook. See analysis/README.md."
    )
    parser.add_argument("--baselines", default=DEFAULT_BASELINES,
                        help=f"episode records JSON (default: {DEFAULT_BASELINES})")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR,
                        help=f"directory for episodes.json/summary.json/training.json "
                             f"(default: {DEFAULT_OUTPUT_DIR})")
    parser.add_argument("--ppo-run", default=None,
                        help=f"PPO run directory to include (default: {DEFAULT_PPO_RUN} "
                             "if it exists)")
    parser.add_argument("--dqn-run", default=None,
                        help="DQN run directory to include (default: latest "
                             "data/runs/dqn_* directory if any exists)")
    args = parser.parse_args(argv)

    try:
        episodes = load_episodes(args.baselines)
        summary = summarize(episodes)
        run_dirs = resolve_run_dirs(args.ppo_run, args.dqn_run)
        training = []
        for run_dir in run_dirs:
            training.extend(load_training_rows(run_dir))
    except ExportError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(output_dir / "episodes.json", episodes)
    _write_json(output_dir / "summary.json", summary)
    _write_json(output_dir / "training.json", training)

    print(f"Wrote {len(episodes)} episodes, {len(summary)} summary group(s) and "
          f"{len(training)} training row(s) from {len(run_dirs)} run(s) "
          f"to {output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
