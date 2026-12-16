from collections import deque
from typing import Any, Dict, List, Optional, Sequence, Tuple, cast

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


class MultiLevelMarioEnvironment:
    """Mario env that randomly selects among levels on each reset.

    This enables training a single policy across multiple levels (e.g. all of
    World 1). The action space and preprocessing must be compatible across
    levels (true for standard SMB levels with SIMPLE_MOVEMENT).
    """

    def __init__(
        self,
        env_names: Sequence[str],
        frame_skip: int = 1,
        preprocessor: Optional[ObservationPreprocessor] = None,
        reward_shaper: Optional[RewardShaper] = None,
        seed: Optional[int] = None,
        stall_limit: int = 0,
    ):
        if not env_names:
            raise ValueError("env_names must not be empty")
        self.env_names = list(env_names)
        self.frame_skip = frame_skip
        self.reward_shaper = reward_shaper
        self.stall_limit = stall_limit
        self._frame_size = preprocessor.frame_size if preprocessor is not None else None
        self._num_stack = preprocessor.num_stack if preprocessor is not None else None
        self._rng = np.random.default_rng(seed)
        self._current: Optional[MarioEnvironment] = None
        self._current_env_name: Optional[str] = None
        # Build one env to expose shape/action metadata.
        self._current_env_name = self.env_names[0]
        self._current = self._make(self._current_env_name)

    def _make(self, env_name: str) -> MarioEnvironment:
        pre = None
        if self._frame_size is not None and self._num_stack is not None:
            pre = ObservationPreprocessor(frame_size=self._frame_size, num_stack=self._num_stack)
        return MarioEnvironment(
            env_name=env_name,
            frame_skip=self.frame_skip,
            preprocessor=pre,
            reward_shaper=self.reward_shaper,
            stall_limit=self.stall_limit,
        )

    @property
    def num_actions(self) -> int:
        assert self._current is not None
        return self._current.num_actions

    @property
    def observation_shape(self) -> Tuple[int, ...]:
        assert self._current is not None
        return self._current.observation_shape

    @property
    def current_env_name(self) -> Optional[str]:
        return self._current_env_name

    def reset(self) -> Dict[str, Any]:
        env_name = str(self._rng.choice(self.env_names))
        if self._current is None or env_name != self._current_env_name:
            if self._current is not None:
                self._current.close()
            self._current_env_name = env_name
            self._current = self._make(env_name)
        result = self._current.reset()
        info = dict(result.get("info") or {})
        info["env_name"] = env_name
        result["info"] = info
        return result

    def step(self, action: int) -> Dict[str, Any]:
        assert self._current is not None
        result = self._current.step(action)
        info = dict(result.get("info") or {})
        info["env_name"] = self._current_env_name
        result["info"] = info
        return result

    def render(self) -> None:
        if self._current is not None:
            self._current.render()

    def close(self) -> None:
        if self._current is not None:
            self._current.close()
            self._current = None


def _parse_env_names(env_name: str) -> List[str]:
    """Support single env id, comma-separated ids/levels, or 'world1'."""
    raw = str(env_name).strip()
    lower = raw.lower()
    world1 = [f"SuperMarioBros-1-{i}-v0" for i in range(1, 5)]
    if lower in ("world1", "all-world1", "world-1"):
        return world1
    if "," in raw:
        parts = [p.strip() for p in raw.split(",") if p.strip()]
    else:
        parts = [raw]
    names: List[str] = []
    for p in parts:
        if p.lower() in ("world1", "all-world1", "world-1"):
            names.extend(world1)
            continue
        if "-" in p and not p.startswith("SuperMarioBros"):
            try:
                from src.evaluation.evaluation import env_name_for_level
                names.append(env_name_for_level(p))
                continue
            except Exception:
                pass
        names.append(p)
    seen = set()
    out = []
    for n in names:
        if n not in seen:
            seen.add(n)
            out.append(n)
    return out


def make_training_environment(
    env_name: str = "SuperMarioBros-1-1-v0",
    frame_skip: int = 4,
    num_stack: int = 4,
    frame_size: Tuple[int, int] = (84, 84),
    reward_config: Optional[RewardConfig] = None,
    seed: Optional[int] = None,
    level: Optional[str] = None,
    stall_limit: int = 0,
):
    """The standard RL setup: frame skip + grayscale/resize/stack + shaped reward.

    `env_name` may be a single env id, a comma-separated list of levels/env ids,
    or 'world1' to train across all World 1 levels (1-1..1-4) with random
    per-episode level selection. `level` ('1-2', ...) overrides `env_name` when
    given. `stall_limit` (0 = off) ends an episode with no forward progress;
    see MarioEnvironment.
    """
    if level is not None:
        env_name = level
    env_names = _parse_env_names(env_name)
    reward_shaper = RewardShaper(reward_config)
    pre = ObservationPreprocessor(frame_size=frame_size, num_stack=num_stack)
    if len(env_names) == 1:
        return MarioEnvironment(
            env_name=env_names[0],
            frame_skip=frame_skip,
            preprocessor=pre,
            reward_shaper=reward_shaper,
            stall_limit=stall_limit,
        )
    return MultiLevelMarioEnvironment(
        env_names=env_names,
        frame_skip=frame_skip,
        preprocessor=pre,
        reward_shaper=reward_shaper,
        seed=seed,
        stall_limit=stall_limit,
    )
