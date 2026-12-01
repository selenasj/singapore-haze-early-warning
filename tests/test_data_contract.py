from __future__ import annotations

import sys
import unittest
from datetime import datetime, timedelta
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from haze_portfolio.data_contract import (  # noqa: E402
    DataContractError,
    build_cutoff_targets,
    validate_cutoff_rows,
    validate_feature_names,
)


class DataContractTests(unittest.TestCase):
    def test_future_window_excludes_cutoff_and_uses_next_24_hours(self):
        cutoff = datetime(2026, 6, 1, 6)
        rows = [{"timestamp_sgt": cutoff.isoformat(), "national_psi": 180}]
        rows.extend(
            {
                "timestamp_sgt": (cutoff + timedelta(hours=hour)).isoformat(),
                "national_psi": 101 if hour == 24 else 55,
            }
            for hour in range(1, 25)
        )
        target = build_cutoff_targets(rows)[0]
        self.assertEqual(target["future_psi_observations_24h"], 24)
        self.assertEqual(target["target_psi_ge_101_within_24h"], 1)

    def test_rejects_non_0600_cutoff(self):
        with self.assertRaises(DataContractError):
            validate_cutoff_rows(
                [
                    {
                        "cutoff_timestamp": "2026-06-01 07:00:00",
                        "season_year": 2026,
                        "current_psi": 50,
                        "target_psi_ge_101_within_24h": 0,
                        "episode_id": "",
                        "predicted_probability": 0.1,
                        "warning": 0,
                    }
                ]
            )

    def test_rejects_future_fields_as_features(self):
        with self.assertRaises(DataContractError):
            validate_feature_names(["current_psi", "future_max_national_psi_24h"])


if __name__ == "__main__":
    unittest.main()
