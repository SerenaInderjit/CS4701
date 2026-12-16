import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "export_analysis_data.py"

_spec = importlib.util.spec_from_file_location("export_analysis_data", SCRIPT)
exporter = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(exporter)


def make_record(policy, episode=0, **extra):
    record = {
        "policy": policy,
        "episode": episode,
        "total_reward": 100.0,
        "max_x_pos": 500,
        "final_x_pos": 480,
        "flag_get": False,
        "length": 50,
        "duration_seconds": 1.5,
    }
    record.update(extra)
    return record


@pytest.fixture
def baselines_path(tmp_path):
    def _write(records, name="baselines.json"):
        path = tmp_path / name
        path.write_text(json.dumps(records))
        return path

    return _write


def write_run(tmp_path, run_id, metrics_rows, config=None, with_metrics=True):
    run_dir = tmp_path / run_id
    run_dir.mkdir(parents=True)
    if with_metrics:
        lines = "".join(json.dumps(row) + "\n" for row in metrics_rows)
        (run_dir / "metrics.jsonl").write_text(lines)
    if config is not None:
        (run_dir / "config.yaml").write_text(yaml.safe_dump(config))
    return run_dir


def run_cli(args, cwd):
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
    )


def read_json(path):
    return json.loads(Path(path).read_text())


# --- episodes: field mapping, defaults, inference ---------------------------


def test_episode_row_mapping_and_defaults():
    row = exporter.build_episode_row(make_record("random", episode=3))

    assert row["policy"] == "random"
    assert row["level"] == "1-1"  # default when record has no level
    assert row["algorithm"] == "baseline"
    assert row["deterministic"] is False  # random
    assert row["completion"] is False
    assert row["distance"] == 500
    assert row["final_distance"] == 480
    assert row["length"] == 50
    assert row["reward"] == 100.0
    assert row["duration_s"] == 1.5
    assert row["episode"] == 3
    # Future fields absent from the record become null, not errors.
    for key in ("seed", "env_name", "git_commit", "checkpoint", "device"):
        assert row[key] is None


def test_episode_row_future_fields_pass_through():
    record = make_record(
        "ppo_greedy_1-2",
        level="1-2",
        seed=42,
        env_name="SuperMarioBros-1-2-v0",
        git_commit="abc123",
        checkpoint="checkpoints/best.pt",
        device="cpu",
        flag_get=True,
        final_x_pos=None,
    )
    row = exporter.build_episode_row(record)

    assert row["level"] == "1-2"
    assert row["seed"] == 42
    assert row["env_name"] == "SuperMarioBros-1-2-v0"
    assert row["git_commit"] == "abc123"
    assert row["checkpoint"] == "checkpoints/best.pt"
    assert row["device"] == "cpu"
    assert row["completion"] is True
    assert row["final_distance"] is None


def test_record_fields_win_over_inference():
    record = make_record(
        "ppo_greedy",
        level="1-3",
        algorithm="custom_algo",
        deterministic=False,
    )
    row = exporter.build_episode_row(record)

    assert row["level"] == "1-3"
    assert row["algorithm"] == "custom_algo"
    assert row["deterministic"] is False


@pytest.mark.parametrize(
    "policy,expected",
    [
        ("ppo_greedy", "ppo"),
        ("ppo_greedy_1-2", "ppo"),
        ("ppo_sampled", "ppo"),
        ("dqn_greedy", "dqn"),
        ("dqn_eps005", "dqn"),
        ("random", "baseline"),
        ("zero", "baseline"),
        ("always_right", "baseline"),
        ("always_right_1-2", "baseline"),
    ],
)
def test_algorithm_inference(policy, expected):
    assert exporter.infer_algorithm(policy) == expected
    assert exporter.build_episode_row(make_record(policy))["algorithm"] == expected


@pytest.mark.parametrize(
    "policy,expected",
    [
        ("ppo_greedy", True),
        ("ppo_greedy_1-2", True),
        ("dqn_greedy", True),
        ("dqn_greedy_1-2", True),
        ("dqn_eps005", False),
        ("dqn_eps005_1-2", False),
        ("ppo_sampled", False),
        ("ppo_sampled_1-2", False),
        ("always_right", True),
        ("always_right_1-2", True),
        ("zero", True),
        ("zero_1-2", True),
        ("random", False),
        ("random_1-2", False),
        ("some_unknown_policy", None),
    ],
)
def test_deterministic_inference(policy, expected):
    assert exporter.infer_deterministic(policy) == expected
    assert exporter.build_episode_row(make_record(policy))["deterministic"] == expected


# --- summary ---------------------------------------------------------------


def test_summary_grouping_and_n1_sd_null(tmp_path, baselines_path):
    records = [
        make_record("ppo_greedy", episode=0, max_x_pos=100, length=10,
                    total_reward=10.0, flag_get=True, duration_seconds=1.0),
        make_record("ppo_greedy", episode=1, max_x_pos=300, length=30,
                    total_reward=30.0, flag_get=False, duration_seconds=3.0),
        # Singleton group (and a non-default level): sd must be null.
        make_record("always_right_1-2", episode=0, level="1-2",
                    max_x_pos=296, length=40, total_reward=240.2,
                    flag_get=False, duration_seconds=0.25),
    ]
    out_dir = tmp_path / "out"
    result = run_cli(
        ["--baselines", str(baselines_path(records)),
         "--output-dir", str(out_dir)],
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr

    summary = read_json(out_dir / "summary.json")
    by_policy = {row["policy"]: row for row in summary}

    greedy = by_policy["ppo_greedy"]
    assert greedy["level"] == "1-1"
    assert greedy["n"] == 2
    assert greedy["mean_distance"] == 200.0
    assert greedy["sd_distance"] == pytest.approx(141.4213562373095)  # sample sd
    assert greedy["mean_length"] == 20.0
    assert greedy["sd_length"] == pytest.approx(14.142135623730951)
    assert greedy["mean_reward"] == 20.0
    assert greedy["completion_rate"] == 0.5
    assert greedy["mean_duration_s"] == 2.0

    solo = by_policy["always_right_1-2"]
    assert solo["level"] == "1-2"
    assert solo["n"] == 1
    assert solo["mean_distance"] == 296
    assert solo["sd_distance"] is None
    assert solo["sd_length"] is None
    assert solo["completion_rate"] == 0.0


# --- training export -------------------------------------------------------


def test_training_export_hyper_flattening_and_numeric_passthrough(tmp_path, baselines_path):
    ppo_run = write_run(
        tmp_path,
        "ppo_20260101_000000",
        metrics_rows=[
            {"update": 1, "mean_distance": 100.0, "mean_reward": 50.0,
             "policy_loss": 0.1, "entropy": 1.5, "explained_variance": 0.2,
             "custom_metric": 7, "timestamp": "2026-01-01T00:00:00"},
            {"update": 2, "mean_distance": 150.0, "mean_reward": 60.0,
             "policy_loss": 0.05, "entropy": 1.4, "explained_variance": 0.3,
             "custom_metric": 8, "timestamp": "2026-01-01T00:01:00"},
        ],
        config={
            "learning_rate": 0.00025,
            "seed": 0,
            "lr_anneal": True,
            "device": "cpu",
            "conv_channels": [64, 128, 128],  # list -> skipped
            "nested": {"hidden": 512},        # dict -> skipped
            "checkpoint_dir": None,           # None -> skipped
        },
    )
    out_dir = tmp_path / "out"
    result = run_cli(
        ["--baselines", str(baselines_path([make_record("random")])),
         "--output-dir", str(out_dir),
         "--ppo-run", str(ppo_run)],
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr

    rows = read_json(out_dir / "training.json")
    assert len(rows) == 2
    first = rows[0]
    assert first["run_id"] == "ppo_20260101_000000"
    assert first["algorithm"] == "ppo"
    assert first["update"] == 1
    assert first["mean_distance"] == 100.0
    assert first["custom_metric"] == 7  # novel numeric fields pass through
    assert "timestamp" not in first     # non-numeric fields are dropped
    assert first["hyper_learning_rate"] == 0.00025
    assert first["hyper_seed"] == 0
    assert first["hyper_lr_anneal"] is True
    assert first["hyper_device"] == "cpu"
    assert "hyper_conv_channels" not in first
    assert "hyper_nested" not in first
    assert "hyper_checkpoint_dir" not in first
    # Skipped hyperparameter keys are reported on stderr.
    assert "conv_channels" in result.stderr
    assert "nested" in result.stderr


def test_training_export_includes_explicit_dqn_run(tmp_path, baselines_path):
    ppo_run = write_run(
        tmp_path, "ppo_20260101_000000",
        metrics_rows=[{"update": 1, "mean_distance": 10.0}],
        config={"seed": 0},
    )
    dqn_run = write_run(
        tmp_path, "dqn_20260102_000000",
        metrics_rows=[{"step": 100, "update": 5, "loss": 1.2, "td_error": 0.3,
                       "epsilon": 0.5, "completion_rate": 0.1,
                       "q_mean": 2.0, "timestamp": "2026-01-02T00:00:00"}],
        config={"algorithm": "dqn", "epsilon_start": 1.0, "conv_channels": [32, 64]},
    )
    out_dir = tmp_path / "out"
    result = run_cli(
        ["--baselines", str(baselines_path([make_record("dqn_eps005", flag_get=True)])),
         "--output-dir", str(out_dir),
         "--ppo-run", str(ppo_run),
         "--dqn-run", str(dqn_run)],
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr

    rows = read_json(out_dir / "training.json")
    assert [row["algorithm"] for row in rows] == ["ppo", "dqn"]
    dqn_row = rows[1]
    assert dqn_row["run_id"] == "dqn_20260102_000000"
    assert dqn_row["step"] == 100
    assert dqn_row["epsilon"] == 0.5
    assert dqn_row["hyper_algorithm"] == "dqn"
    assert dqn_row["hyper_epsilon_start"] == 1.0
    assert "hyper_conv_channels" not in dqn_row

    episodes = read_json(out_dir / "episodes.json")
    assert episodes[0]["algorithm"] == "dqn"
    assert episodes[0]["deterministic"] is False
    assert episodes[0]["completion"] is True


# --- run selection: explicit errors and defaults ---------------------------


def test_explicit_missing_ppo_run_errors(tmp_path, baselines_path):
    out_dir = tmp_path / "out"
    result = run_cli(
        ["--baselines", str(baselines_path([make_record("random")])),
         "--output-dir", str(out_dir),
         "--ppo-run", str(tmp_path / "ppo_does_not_exist")],
        cwd=tmp_path,
    )
    assert result.returncode != 0
    assert "ppo_does_not_exist" in result.stderr
    assert not (out_dir / "episodes.json").exists()


def test_explicit_missing_dqn_run_errors(tmp_path, baselines_path):
    ppo_run = write_run(tmp_path, "ppo_20260101_000000",
                        metrics_rows=[{"update": 1, "mean_distance": 1.0}],
                        config={"seed": 0})
    result = run_cli(
        ["--baselines", str(baselines_path([make_record("random")])),
         "--output-dir", str(tmp_path / "out"),
         "--ppo-run", str(ppo_run),
         "--dqn-run", str(tmp_path / "dqn_does_not_exist")],
        cwd=tmp_path,
    )
    assert result.returncode != 0
    assert "dqn_does_not_exist" in result.stderr


def test_explicit_run_missing_metrics_errors(tmp_path, baselines_path):
    ppo_run = write_run(tmp_path, "ppo_20260101_000000", metrics_rows=[],
                        config={"seed": 0}, with_metrics=False)
    result = run_cli(
        ["--baselines", str(baselines_path([make_record("random")])),
         "--output-dir", str(tmp_path / "out"),
         "--ppo-run", str(ppo_run)],
        cwd=tmp_path,
    )
    assert result.returncode != 0
    assert "metrics.jsonl" in result.stderr


def test_missing_baselines_errors(tmp_path):
    result = run_cli(
        ["--baselines", str(tmp_path / "nope.json"),
         "--output-dir", str(tmp_path / "out")],
        cwd=tmp_path,
    )
    assert result.returncode != 0
    assert "nope.json" in result.stderr


def test_no_dqn_default_still_exports_episodes_and_ppo_training(tmp_path, baselines_path):
    # Hermetic defaults: run with cwd=tmp_path, where the pinned default
    # PPO run lives under tmp_path/data/runs/... and no dqn_* dir exists.
    # A second, smoke-sized PPO run is present and must NOT be globbed in.
    pinned = write_run(
        tmp_path / "data" / "runs", "ppo_20261012_144448",
        metrics_rows=[{"update": 1, "mean_distance": 700.0},
                      {"update": 2, "mean_distance": 800.0}],
        config={"seed": 0, "updates": 1000},
    )
    write_run(
        tmp_path / "data" / "runs", "ppo_20261002_202045",
        metrics_rows=[{"update": 1, "mean_distance": 1.0}],
        config={"seed": 0, "updates": 5},
    )
    records = [make_record("random", episode=0), make_record("random", episode=1)]
    out_dir = tmp_path / "analysis" / "data"

    result = run_cli(
        ["--baselines", str(baselines_path(records)),
         "--output-dir", str(out_dir)],
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr
    # No DQN run by default: warn on stderr, but PPO-only training is fine.
    assert "dqn" in result.stderr.lower()

    assert len(read_json(out_dir / "episodes.json")) == 2
    assert len(read_json(out_dir / "summary.json")) == 1

    training = read_json(out_dir / "training.json")
    assert [row["run_id"] for row in training] == [pinned.name, pinned.name]
    assert all(row["algorithm"] == "ppo" for row in training)
    assert [row["update"] for row in training] == [1, 2]


def test_default_dqn_run_is_latest_only(tmp_path, baselines_path):
    write_run(
        tmp_path / "data" / "runs", "ppo_20261012_144448",
        metrics_rows=[{"update": 1, "mean_distance": 700.0}],
        config={"seed": 0},
    )
    write_run(
        tmp_path / "data" / "runs", "dqn_20260101_000000",
        metrics_rows=[{"step": 1, "mean_distance": 10.0}],
        config={"seed": 0},
    )
    latest = write_run(
        tmp_path / "data" / "runs", "dqn_20260202_000000",
        metrics_rows=[{"step": 1, "mean_distance": 20.0}],
        config={"seed": 1},
    )
    out_dir = tmp_path / "out"
    result = run_cli(
        ["--baselines", str(baselines_path([make_record("random")])),
         "--output-dir", str(out_dir)],
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr

    training = read_json(out_dir / "training.json")
    run_ids = {row["run_id"] for row in training}
    assert run_ids == {"ppo_20261012_144448", latest.name}
