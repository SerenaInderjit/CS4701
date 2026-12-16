import importlib.util
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "plot_run_levels.py"

_spec = importlib.util.spec_from_file_location("plot_run_levels", SCRIPT)
plotter = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(plotter)

EXPECTED_TRAINING_PLOTS = {
    "mean_distance_by_level.png",
    "completion_rate_by_level.png",
    "mean_reward_by_level.png",
    "mean_episode_length_by_level.png",
}
EXPECTED_EPISODE_PLOTS = {
    "episode_distance_by_level.png",
    "episode_completion_by_level.png",
}


def make_row(update, distance_1_1, distance_1_2, completion_1_1=0.0, completion_1_2=0.0):
    return {
        "update": update,
        "mean_distance_1_1": distance_1_1,
        "completion_rate_1_1": completion_1_1,
        "mean_reward_1_1": 10.0 * distance_1_1,
        "mean_episode_length_1_1": 100.0,
        "mean_distance_1_2": distance_1_2,
        "completion_rate_1_2": completion_1_2,
        "mean_reward_1_2": 10.0 * distance_1_2,
        "mean_episode_length_1_2": 120.0,
    }


def write_run(tmp_path, metrics_rows, episodes=None, run_id="ppo_world1_test"):
    run_dir = tmp_path / run_id
    run_dir.mkdir(parents=True)
    lines = "".join(json.dumps(row) + "\n" for row in metrics_rows)
    (run_dir / "metrics.jsonl").write_text(lines)
    if episodes is not None:
        (run_dir / "episodes.json").write_text(json.dumps(episodes))
    return run_dir


def assert_nonempty(path):
    assert path.is_file(), f"missing plot: {path}"
    assert path.stat().st_size > 0, f"empty plot: {path}"


def test_generate_plots_creates_training_and_episode_plots(tmp_path):
    run_dir = write_run(
        tmp_path,
        [
            make_row(1, 100.0, 80.0),
            make_row(2, 200.0, 160.0, completion_1_1=0.5, completion_1_2=0.25),
        ],
        episodes=[
            {"level": "1-1", "max_x_pos": 100, "flag_get": False},
            {"level": "1-1", "max_x_pos": 200, "flag_get": True},
            {"level": "1-2", "max_x_pos": 80, "flag_get": False},
        ],
    )
    output_dir = tmp_path / "plots"

    result = plotter.main(["--run", str(run_dir), "--output-dir", str(output_dir)])

    assert result == 0
    for name in EXPECTED_TRAINING_PLOTS | EXPECTED_EPISODE_PLOTS:
        assert_nonempty(output_dir / name)


def test_one_row_metrics_still_writes_plot(tmp_path):
    run_dir = write_run(tmp_path, [make_row(1, 100.0, 80.0)])
    output_dir = tmp_path / "plots"

    result = plotter.main(["--run", str(run_dir), "--output-dir", str(output_dir)])

    assert result == 0
    for name in EXPECTED_TRAINING_PLOTS:
        assert_nonempty(output_dir / name)


def test_missing_episodes_still_writes_training_plots(tmp_path, capsys):
    run_dir = write_run(
        tmp_path,
        [
            make_row(1, 100.0, 80.0),
            make_row(2, 200.0, 160.0),
        ],
    )
    output_dir = tmp_path / "plots"

    result = plotter.main(["--run", str(run_dir), "--output-dir", str(output_dir)])

    assert result == 0
    for name in EXPECTED_TRAINING_PLOTS:
        assert_nonempty(output_dir / name)
    for name in EXPECTED_EPISODE_PLOTS:
        assert not (output_dir / name).exists()
    assert "skipping episode plots" in capsys.readouterr().err


def test_no_per_level_metrics_returns_error(tmp_path, capsys):
    run_dir = write_run(tmp_path, [{"update": 1, "mean_distance": 100.0}])

    result = plotter.main(["--run", str(run_dir)])

    assert result == 1
    assert "No per-level metrics" in capsys.readouterr().err


def test_run_id_resolves_against_runs_dir(tmp_path, monkeypatch):
    run_dir = write_run(tmp_path, [make_row(1, 100.0, 80.0)], run_id="ppo_named")
    output_dir = tmp_path / "plots"
    monkeypatch.setattr(plotter, "RUNS_DIR", str(tmp_path))

    result = plotter.main(
        ["--run", "ppo_named", "--output-dir", str(output_dir)]
    )

    assert result == 0
    assert_nonempty(output_dir / "mean_distance_by_level.png")
