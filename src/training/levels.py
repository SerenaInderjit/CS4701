"""Per-level metric key parsing shared by the dashboard and static plots."""
import re
from typing import Any, Dict, List

PER_LEVEL_METRIC_RE = re.compile(
    r"^(?:mean_distance|completion_rate|mean_reward|mean_episode_length|best_distance|num_episodes)_(\d+)_(\d+)$"
)


def level_sort_key(level: str) -> tuple:
    try:
        return tuple(int(part) for part in str(level).split("-"))
    except ValueError:
        return (str(level),)


def level_metric_name(metric: str, level: str) -> str:
    return f"{metric}_{str(level).replace('-', '_')}"


def extract_levels(metrics: List[Dict[str, Any]]) -> List[str]:
    if not metrics:
        return []
    levels = set()
    for key in metrics[-1]:
        match = PER_LEVEL_METRIC_RE.match(str(key))
        if match:
            levels.add(f"{match.group(1)}-{match.group(2)}")
    return sorted(levels, key=level_sort_key)
