from __future__ import annotations

import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from haze_portfolio.metrics import evaluate_predictions, leave_one_season_out  # noqa: E402


def row(day, season, target, episode, probability, warning, current=50):
    return {
        "cutoff_timestamp": f"{season}-06-{day:02d} 06:00:00",
        "season_year": season,
        "current_psi": current,
        "target_psi_ge_101_within_24h": target,
        "episode_id": episode,
        "predicted_probability": probability,
        "warning": warning,
    }


class MetricTests(unittest.TestCase):
    def test_episode_coverage_and_false_alerts_are_distinct(self):
        rows = [
            row(1, 2024, 1, "A", 0.9, 1),
            row(2, 2024, 1, "A", 0.8, 1),
            row(3, 2024, 0, "", 0.7, 1),
            row(4, 2024, 0, "", 0.1, 0),
        ]
        metrics = evaluate_predictions(rows)
        self.assertEqual(metrics["episodes_covered"], 1)
        self.assertEqual(metrics["episode_count"], 1)
        self.assertEqual(metrics["false_alerts"], 1)
        self.assertAlmostEqual(metrics["false_alert_rate"], 0.5)

    def test_current_unhealthy_cutoff_is_not_early_warning_eligible(self):
        rows = [
            row(1, 2024, 1, "A", 0.9, 1),
            row(2, 2024, 1, "B", 0.9, 1, current=110),
        ]
        metrics = evaluate_predictions(rows)
        self.assertEqual(metrics["eligible_cutoffs"], 1)
        self.assertEqual(metrics["episode_count"], 1)

    def test_leave_one_season_out(self):
        rows = [row(1, 2024, 0, "", 0.1, 0), row(1, 2025, 0, "", 0.1, 0)]
        folds = leave_one_season_out(rows)
        self.assertEqual([fold[0] for fold in folds], [2024, 2025])
        self.assertEqual([(len(train), len(test)) for _, train, test in folds], [(1, 1), (1, 1)])


if __name__ == "__main__":
    unittest.main()
