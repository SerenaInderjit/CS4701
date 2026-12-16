import numpy as np
import pytest
from src.environment.mario_environment import MarioEnvironment, make_training_environment

def test_mario_environment():
    env = MarioEnvironment()

    try:
        reset_result = env.reset()

        assert "observation" in reset_result
        assert reset_result["observation"] is not None

        step_result = env.step(0)

        assert "observation" in step_result
        assert step_result["observation"] is not None

        assert "reward" in step_result
        assert isinstance(step_result["reward"], (int, float))

        assert "episode_ended" in step_result
        assert isinstance(step_result["episode_ended"], bool)

        assert "info" in step_result
        assert isinstance(step_result["info"], dict)

        env.render()
    finally:
        env.close()


def test_training_environment():
    env = make_training_environment(frame_skip=4, num_stack=4)

    try:
        reset_result = env.reset()
        assert reset_result["observation"].shape == (4, 84, 84)
        assert reset_result["observation"].shape == env.observation_shape

        for _ in range(15):  # Mario needs a few frames to start moving
            step_result = env.step(1)  # 'right'
        assert step_result["observation"].shape == (4, 84, 84)
        assert step_result["observation"].dtype.name == "uint8"
        assert "raw_reward" in step_result
        assert isinstance(step_result["reward"], float)
        assert step_result["info"]["x_pos"] > 40
    finally:
        env.close()


def test_frame_skip_advances_multiple_frames():
    skip1, skip4 = MarioEnvironment(frame_skip=1), MarioEnvironment(frame_skip=4)

    try:
        skip1.reset()
        skip4.reset()
        for _ in range(15):  # same number of agent steps; skip4 covers 4x the frames
            x1 = skip1.step(1)["info"]["x_pos"]
            x4 = skip4.step(1)["info"]["x_pos"]
        assert x4 > x1
    finally:
        skip1.close()
        skip4.close()
        

def test_env_name_for_level():
    from src.environment.mario_environment import env_name_for_level

    assert env_name_for_level(None) == "SuperMarioBros-1-1-v0"
    assert env_name_for_level("1-3") == "SuperMarioBros-1-3-v0"
    with pytest.raises(ValueError):
        env_name_for_level("9-1")


class _StuckEmulator:
    """Inner gym env whose Mario walks right for `walk` steps, then stands still."""

    def __init__(self, walk=3):
        self.walk = walk
        self.t = 0

    def reset(self):
        self.t = 0
        return np.zeros((240, 256, 3), dtype=np.uint8)

    def step(self, action):
        self.t += 1
        x = 40 + 10 * min(self.t, self.walk)
        info = {"x_pos": x, "time": 400, "flag_get": False}
        return np.zeros((240, 256, 3), dtype=np.uint8), 0.0, False, info


def _env_with_fake_emulator(stall_limit):
    env = make_training_environment(frame_skip=1, stall_limit=stall_limit)
    env.env.close()
    env.env = _StuckEmulator(walk=3)
    return env


def test_stall_limit_ends_an_episode_without_progress_as_a_failure():
    env = _env_with_fake_emulator(stall_limit=5)
    env.reset()
    results = [env.step(1) for _ in range(8)]
    ended = [r["episode_ended"] for r in results]

    # 3 steps of progress, then the 5th step without a new best x ends it.
    assert ended == [False] * 7 + [True]
    assert results[-1]["info"]["stalled"] is True
    # The reward shaper treats it like a death.
    assert results[-1]["reward"] < 0

    env.reset()
    assert env.step(1)["episode_ended"] is False


def test_stall_limit_off_by_default():
    env = _env_with_fake_emulator(stall_limit=0)
    env.reset()
    assert not any(env.step(1)["episode_ended"] for _ in range(50))
