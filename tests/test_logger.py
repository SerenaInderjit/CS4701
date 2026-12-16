import json

import pytest

from src.training.logger import Logger


def test_logger():
    logger = Logger()

    logger.log_step(
        action=1,
        reward=10.0,
        info={"x_pos": 50},
    )

    assert len(logger.records) == 1
    assert logger.records[0]["action"] == 1
    assert logger.records[0]["reward"] == 10.0
    assert logger.records[0]["info"]["x_pos"] == 50


def test_episode_statistics():
    logger = Logger()
    logger.log_step(1, 1.0, {"x_pos": 50})
    logger.log_step(1, 2.0, {"x_pos": 90})
    logger.log_step(1, -1.0, {"x_pos": 80, "flag_get": True})
    stats = logger.end_episode()

    assert stats["length"] == 3
    assert stats["total_reward"] == 2.0
    assert stats["max_x_pos"] == 90
    assert stats["final_x_pos"] == 80
    assert stats["flag_get"] is True

    logger.log_step(1, 0.0, {"x_pos": 10})
    second = logger.end_episode()
    assert second["length"] == 1
    assert second["flag_get"] is False
    assert len(logger.episodes) == 2


def test_end_episode_with_no_steps_returns_none():
    assert Logger().end_episode() is None


def test_summary():
    logger = Logger()
    for x, flag in [(100, False), (300, True)]:
        logger.log_step(1, 1.0, {"x_pos": x, "flag_get": flag})
        logger.end_episode()

    summary = logger.summary()
    assert summary["num_episodes"] == 2
    assert summary["mean_distance"] == 200
    assert summary["best_distance"] == 300
    assert summary["completion_rate"] == 0.5
    assert Logger().summary() == {"num_episodes": 0}


def test_keep_step_records_false_clears_after_episode():
    logger = Logger(keep_step_records=False)
    logger.log_step(1, 1.0, {"x_pos": 10})
    logger.end_episode()
    assert logger.records == []
    assert len(logger.episodes) == 1


def test_save_episodes(tmp_path):
    logger = Logger()
    logger.log_step(1, 1.0, {"x_pos": 10})
    logger.end_episode()
    path = tmp_path / "episodes.json"
    logger.save_episodes(str(path))
    assert json.loads(path.read_text())[0]["max_x_pos"] == 10


def test_load_episodes_restores_history(tmp_path):
    logger = Logger()
    path = tmp_path / "episodes.json"
    assert logger.load_episodes(str(path)) == 0

    history = [
        {"episode": 0, "level": "1-1", "max_x_pos": 100},
        {"episode": 1, "level": "1-2", "max_x_pos": 200},
    ]
    path.write_text(json.dumps(history))

    assert logger.load_episodes(str(path)) == 2
    assert logger.episodes == history


def test_load_episodes_rejects_non_list_json(tmp_path):
    logger = Logger()
    path = tmp_path / "episodes.json"
    path.write_text(json.dumps({"episode": 0}))

    with pytest.raises(ValueError):
        logger.load_episodes(str(path))


def test_logger_records_level_from_env_name():
    logger = Logger()
    logger.log_step(
        1,
        1.0,
        {"x_pos": 50, "env_name": "SuperMarioBros-1-2-v0"},
    )
    stats = logger.end_episode()

    assert stats["env_name"] == "SuperMarioBros-1-2-v0"
    assert stats["level"] == "1-2"


def test_summary_by_level_and_per_level_metrics():
    logger = Logger()
    for level, x_pos in [("1-1", 100), ("1-2", 300), ("1-1", 200)]:
        logger.log_step(
            1,
            1.0,
            {"x_pos": x_pos, "env_name": f"SuperMarioBros-{level}-v0"},
        )
        logger.end_episode()

    by_level = logger.summary_by_level()
    assert by_level["1-1"]["mean_distance"] == 150.0
    assert by_level["1-1"]["num_episodes"] == 2
    assert by_level["1-2"]["mean_distance"] == 300.0
    assert by_level["1-2"]["num_episodes"] == 1

    metrics = logger.per_level_metrics(last_n=1)
    assert metrics["mean_distance_1_1"] == 200.0
    assert metrics["mean_distance_1_2"] == 300.0
    assert metrics["num_episodes_1_1"] == 1
    assert metrics["num_episodes_1_2"] == 1
