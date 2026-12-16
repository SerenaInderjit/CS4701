from src.training.levels import extract_levels


def test_extract_levels_from_latest_metrics_row():
    metrics = [
        {"mean_distance_1_1": 100.0},
        {
            "mean_distance_1_2": 200.0,
            "completion_rate_1_2": 0.5,
            "mean_distance_8_4": 300.0,
            "mean_distance": 150.0,
        },
    ]

    assert extract_levels(metrics) == ["1-2", "8-4"]


def test_extract_levels_sorts_numerically():
    metrics = [{"mean_distance_1_10": 1.0, "mean_distance_1_2": 2.0, "mean_distance_1_1": 3.0}]

    assert extract_levels(metrics) == ["1-1", "1-2", "1-10"]


def test_extract_levels_returns_empty_without_per_level_metrics():
    assert extract_levels([]) == []
    assert extract_levels([{"mean_distance": 100.0, "best_distance": 200.0}]) == []
