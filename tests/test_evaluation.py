import json

import pytest

from src.evaluation.evaluation import (
    env_name_for_level,
    evaluate,
    format_evaluation,
    policy_label,
    save_evaluation,
)
from src.policies.baselines import ConstantPolicy, RandomPolicy
from tests.fakes import FakeEnvironment


def test_evaluate_completing_agent():
    environment = FakeEnvironment(episode_length=10, flag_at_end=True, x_step=5)
    results = evaluate(environment, ConstantPolicy(1), num_episodes=3)

    assert results["num_episodes"] == 3
    assert results["completion_rate"] == 1.0
    assert results["mean_distance"] == 90  # 40 + 5 * 10
    assert results["mean_episode_length"] == 10
    assert results["steps_per_second"] > 0
    assert len(results["episodes"]) == 3


def test_evaluate_failing_agent_and_timeout():
    environment = FakeEnvironment(episode_length=100, flag_at_end=False)
    results = evaluate(environment, ConstantPolicy(1), num_episodes=2, timeout=7)

    assert results["completion_rate"] == 0.0
    assert results["mean_episode_length"] == 7


def test_format_and_save(tmp_path):
    environment = FakeEnvironment()
    results = evaluate(environment, RandomPolicy(seed=0), num_episodes=2)
    assert "completion_rate" in format_evaluation("random", results)

    path = tmp_path / "results.json"
    save_evaluation(str(path), {"random": results})
    assert json.loads(path.read_text())["random"]["num_episodes"] == 2


def test_random_policy_is_seedable_and_in_range():
    a, b = RandomPolicy(seed=1), RandomPolicy(seed=1)
    actions = [a.act(None) for _ in range(50)]
    assert actions == [b.act(None) for _ in range(50)]
    assert all(0 <= x < 7 for x in actions)


def test_env_name_for_level():
    assert env_name_for_level("1-1") == "SuperMarioBros-1-1-v0"
    assert env_name_for_level("1-2") == "SuperMarioBros-1-2-v0"
    assert env_name_for_level("1-3") == "SuperMarioBros-1-3-v0"
    assert env_name_for_level("1-4") == "SuperMarioBros-1-4-v0"
    for invalid in ("1-5", "2-1", "11", "", "1-1-v0"):
        with pytest.raises(ValueError):
            env_name_for_level(invalid)


def test_policy_label():
    assert policy_label("random", "1-1") == "random"
    assert policy_label("ppo_greedy", "1-1") == "ppo_greedy"
    assert policy_label("random", "1-2") == "random_1-2"
    assert policy_label("ppo_greedy", "1-3") == "ppo_greedy_1-3"
    assert policy_label("dqn_eps005", "1-4") == "dqn_eps005_1-4"


def test_evaluate_with_metadata_merges_into_episodes():
    environment = FakeEnvironment(episode_length=5)
    metadata = {
        "level": "1-2",
        "env_name": "SuperMarioBros-1-2-v0",
        "seed": 7,
        "algorithm": "baseline",
        "git_commit": "abc123",
    }
    results = evaluate(environment, ConstantPolicy(1), num_episodes=2, metadata=metadata)

    assert len(results["episodes"]) == 2
    for episode in results["episodes"]:
        for key, value in metadata.items():
            assert episode[key] == value
    # metadata stays out of the summary proper
    for key in metadata:
        assert key not in results


def test_evaluate_without_metadata_unchanged():
    environment = FakeEnvironment(episode_length=5)
    results = evaluate(environment, ConstantPolicy(1), num_episodes=1)
    assert "level" not in results["episodes"][0]
    assert "env_name" not in results["episodes"][0]


def test_save_evaluation_atomic_and_overwrites(tmp_path):
    environment = FakeEnvironment(episode_length=3)
    results = evaluate(environment, ConstantPolicy(1), num_episodes=2, metadata={"level": "1-1"})
    path = tmp_path / "results.json"

    save_evaluation(str(path), {"random": results})
    assert path.exists()
    assert list(tmp_path.glob("*.tmp")) == []
    loaded = json.loads(path.read_text())
    assert loaded["random"]["num_episodes"] == 2
    assert loaded["random"]["episodes"][0]["level"] == "1-1"

    # overwriting works and round-trips the new content
    results2 = evaluate(FakeEnvironment(episode_length=3), ConstantPolicy(1), num_episodes=1)
    save_evaluation(str(path), {"random": results2})
    assert path.exists()
    assert list(tmp_path.glob("*.tmp")) == []
    loaded2 = json.loads(path.read_text())
    assert loaded2["random"]["num_episodes"] == 1


def test_save_evaluation_raw_atomic_and_overwrites(tmp_path):
    environment = FakeEnvironment(episode_length=3)
    results = evaluate(environment, ConstantPolicy(1), num_episodes=2)
    path = tmp_path / "raw.json"

    save_evaluation(str(path), {"random": results}, raw=True)
    assert path.exists()
    assert list(tmp_path.glob("*.tmp")) == []
    loaded = json.loads(path.read_text())
    assert len(loaded) == 2
    assert {e["policy"] for e in loaded} == {"random"}

    save_evaluation(str(path), {"random": results}, raw=True, keep=[{"policy": "other", "episode": 0}])
    assert list(tmp_path.glob("*.tmp")) == []
    loaded2 = json.loads(path.read_text())
    assert len(loaded2) == 3
    assert {e["policy"] for e in loaded2} == {"random", "other"}
