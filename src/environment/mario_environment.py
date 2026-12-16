from collections import deque
from typing import Any, Dict, Optional, Tuple, cast

import numpy as np
import gym_super_mario_bros
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
from nes_py.wrappers import JoypadSpace

from src.environment.preprocessing import ObservationPreprocessor
from src.environment.reward import RewardConfig, RewardShaper


class MarioEnvironment:
    """Thin wrapper around gym-super-mario-bros with a dict-based interface.

    With the defaults (frame_skip=1, no preprocessor, no reward shaper) this
    behaves exactly like the Milestone #0 environment: raw frames and the
    built-in reward. Use `make_training_environment()` for the RL setup.

    Args:
        frame_skip: repeat each action this many emulator frames, summing the
            raw reward. With frame_skip > 1 the returned frame is the pixel-wise
            max of the last two frames, which removes NES sprite flicker.
        preprocessor: optional ObservationPreprocessor (grayscale/resize/stack).
        reward_shaper: optional RewardShaper replacing the built-in reward.
            The original reward is still returned as `raw_reward`.
        stall_limit: if > 0, end the episode when Mario's furthest x position
            has not increased for this many steps. The episode counts as a
            failure (the reward shaper adds the death penalty) and `info` gets
            `stalled=True`. For training only: without it, a greedy agent that
            walks into a wall at zero reward can value standing there as highly
            as moving on, because nothing ever ends or penalizes it.
    """

    def __init__(
        self,
        env_name: str = "SuperMarioBros-1-1-v0",
        frame_skip: int = 1,
        preprocessor: Optional[ObservationPreprocessor] = None,
        reward_shaper: Optional[RewardShaper] = None,
        stall_limit: int = 0,
    ):
        if frame_skip < 1:
            raise ValueError("frame_skip must be >= 1")

        env = gym_super_mario_bros.make(env_name)
        self.env = JoypadSpace(env, SIMPLE_MOVEMENT)
        self.frame_skip = frame_skip
        self.preprocessor = preprocessor
        self.reward_shaper = reward_shaper
        self.stall_limit = max(0, int(stall_limit))
        self._best_x = None
        self._steps_since_progress = 0

    @property
    def num_actions(self) -> int:
        return len(SIMPLE_MOVEMENT)

    @property
    def observation_shape(self) -> Tuple[int, ...]:
        if self.preprocessor is not None:
            return self.preprocessor.observation_shape
        return tuple(self.env.observation_space.shape)

    def _process(self, frame: np.ndarray, first: bool) -> Any:
        if self.preprocessor is None:
            return frame
        return self.preprocessor.reset(frame) if first else self.preprocessor.step(frame)

    def reset(self) -> Dict[str, Any]:
        frame = np.array(self.env.reset())  # copy: nes-py reuses its screen buffer
        if self.reward_shaper is not None:
            self.reward_shaper.reset()
        self._best_x = None
        self._steps_since_progress = 0

        return {
            "observation": self._process(frame, first=True),
            "episode_ended": False,
            "info": {},
        }

    def step(self, action: int) -> Dict[str, Any]:
        raw_reward = 0.0
        episode_ended = False
        info: Dict[Any, Any] = {}
        frames = deque(maxlen=2)

        for _ in range(self.frame_skip):
            observation, reward, episode_ended, info = cast(
                Tuple[Any, float, bool, Dict[Any, Any]],
                self.env.step(action),
            )
            raw_reward += reward
            frames.append(np.array(observation))  # copy: nes-py reuses its screen buffer
            if episode_ended:
                break

        frame = frames[0] if len(frames) == 1 else np.maximum(frames[0], frames[1])
        episode_ended = bool(episode_ended)

        if self.stall_limit and not episode_ended:
            x_pos = info.get("x_pos")
            if x_pos is not None and (self._best_x is None or x_pos > self._best_x):
                self._best_x = x_pos
                self._steps_since_progress = 0
            else:
                self._steps_since_progress += 1
            if self._steps_since_progress >= self.stall_limit:
                episode_ended = True
                info = {**info, "stalled": True}

        if self.reward_shaper is not None:
            reward = self.reward_shaper(info, episode_ended)
        else:
            reward = raw_reward

        return {
            "observation": self._process(frame, first=False),
            "reward": reward,
            "raw_reward": raw_reward,
            "episode_ended": episode_ended,
            "info": info,
        }

    def render(self) -> None:
        self.env.render()

    def close(self) -> None:
        self.env.close()


DEFAULT_LEVEL = "1-1"


def env_name_for_level(level: Optional[str]) -> str:
    """'1-2' -> 'SuperMarioBros-1-2-v0'. None means the default level, 1-1."""
    level = level or DEFAULT_LEVEL
    world, stage = (int(part) for part in str(level).split("-"))
    if not (1 <= world <= 8 and 1 <= stage <= 4):
        raise ValueError(f"level must be world-stage with world 1-8 and stage 1-4, got {level!r}")
    return f"SuperMarioBros-{world}-{stage}-v0"


def make_training_environment(
    env_name: str = "SuperMarioBros-1-1-v0",
    frame_skip: int = 4,
    num_stack: int = 4,
    frame_size: Tuple[int, int] = (84, 84),
    reward_config: Optional[RewardConfig] = None,
    level: Optional[str] = None,
    stall_limit: int = 0,
) -> MarioEnvironment:
    """The standard RL setup: frame skip + grayscale/resize/stack + shaped reward.

    `level` ('1-2', '1-3', ...) overrides `env_name` when given. `stall_limit`
    (0 = off) ends an episode with no forward progress; see MarioEnvironment.
    """
    if level is not None:
        env_name = env_name_for_level(level)
    return MarioEnvironment(
        env_name=env_name,
        frame_skip=frame_skip,
        preprocessor=ObservationPreprocessor(frame_size=frame_size, num_stack=num_stack),
        reward_shaper=RewardShaper(reward_config),
        stall_limit=stall_limit,
    )
