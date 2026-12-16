import json
import logging
import os
import time
from typing import Any, Dict, List, Optional


def _json_default(value: Any) -> Any:
    # numpy scalars and similar
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def _parse_level(env_name: Any) -> Optional[str]:
    if not env_name:
        return None
    text = str(env_name)
    prefix = "SuperMarioBros-"
    if text.startswith(prefix):
        text = text[len(prefix):]
    if text.endswith("-v0"):
        text = text[:-3]
    return text or None


class Logger:
    """Records per-step data and per-episode statistics.

    Call `log_step` after every environment step and `end_episode` when an
    episode finishes (Runner does both). Per-episode stats are kept in
    `self.episodes`. Set keep_step_records=False for long training runs so
    per-step records don't accumulate in memory.
    """

    def __init__(self, keep_step_records: bool = True):
        self.records: List[Dict[str, Any]] = []
        self.episodes: List[Dict[str, Any]] = []
        self.keep_step_records = keep_step_records
        self.logger = logging.getLogger(__name__)
        self._episode_start = 0  # index into self.records where the current episode began
        self._episode_start_time = time.time()

    def log_step(self, action, reward, info):
        self.records.append({
            "action": action,
            "reward": reward,
            "info": info,
        })

    def end_episode(self) -> Optional[Dict[str, Any]]:
        """Summarise the steps since the last call and store them as one episode."""
        steps = self.records[self._episode_start:]
        now = time.time()
        if not steps:
            self._episode_start_time = now
            return None

        x_positions = [s["info"].get("x_pos", 0) for s in steps]
        env_name = next(
            (s["info"].get("env_name") for s in reversed(steps) if s["info"].get("env_name")),
            None,
        )
        stats = {
            "episode": len(self.episodes),
            "length": len(steps),
            "total_reward": float(sum(s["reward"] for s in steps)),
            "max_x_pos": max(x_positions),
            "final_x_pos": x_positions[-1],
            "flag_get": any(bool(s["info"].get("flag_get", False)) for s in steps),
            "duration_seconds": now - self._episode_start_time,
        }
        if env_name is not None:
            stats["env_name"] = env_name
            level = _parse_level(env_name)
            if level is not None:
                stats["level"] = level
        self.episodes.append(stats)

        if self.keep_step_records:
            self._episode_start = len(self.records)
        else:
            self.records.clear()
            self._episode_start = 0
        self._episode_start_time = now
        return stats

    @staticmethod
    def _summarize_episodes(episodes: List[Dict[str, Any]]) -> Dict[str, float]:
        n = len(episodes)
        if n == 0:
            return {"num_episodes": 0}
        return {
            "num_episodes": n,
            "mean_reward": float(sum(e["total_reward"] for e in episodes) / n),
            "mean_distance": float(sum(e["max_x_pos"] for e in episodes) / n),
            "best_distance": int(max(e["max_x_pos"] for e in episodes)),
            "completion_rate": float(sum(e["flag_get"] for e in episodes) / n),
            "mean_episode_length": float(sum(e["length"] for e in episodes) / n),
        }

    def summary(self, last_n: Optional[int] = None) -> Dict[str, float]:
        """Mean statistics over all (or the last `last_n`) finished episodes.

        Values are coerced to native Python types so the result is JSON-serializable
        (episode stats can contain numpy scalars from the emulator info dict).
        """
        episodes = self.episodes[-last_n:] if last_n else self.episodes
        return self._summarize_episodes(episodes)

    def summary_by_level(self, last_n: Optional[int] = None) -> Dict[str, Dict[str, float]]:
        grouped: Dict[str, List[Dict[str, Any]]] = {}
        for episode in self.episodes:
            level = episode.get("level")
            if level is None:
                continue
            grouped.setdefault(str(level), []).append(episode)
        return {
            level: self._summarize_episodes(
                episodes[-last_n:] if last_n else episodes
            )
            for level, episodes in grouped.items()
        }

    def per_level_metrics(self, last_n: Optional[int] = None) -> Dict[str, float]:
        metrics: Dict[str, float] = {}
        for level, summary in self.summary_by_level(last_n).items():
            suffix = str(level).replace("-", "_")
            for key, value in summary.items():
                metrics[f"{key}_{suffix}"] = value
        return metrics

    def save_episodes(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(self.episodes, f, indent=2, default=_json_default)

    def load_episodes(self, path: str) -> int:
        """Restore episode history from disk. Missing files are a no-op."""
        if not os.path.exists(path):
            return 0
        with open(path) as f:
            episodes = json.load(f)
        if not isinstance(episodes, list) or not all(
            isinstance(episode, dict) for episode in episodes
        ):
            raise ValueError(f"Expected a JSON array of episode objects in {path}")
        self.episodes = episodes
        return len(episodes)

    def info(self, message):
        self.logger.info(message)
