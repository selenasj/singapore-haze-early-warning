#!/usr/bin/env python3
"""Validate synthetic cutoff rows and recalculate transparent metrics."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from haze_portfolio import evaluate_predictions, leave_one_season_out  # noqa: E402


def main() -> None:
    input_path = ROOT / "examples" / "synthetic_cutoffs.csv"
    output_path = ROOT / "examples" / "synthetic_metrics.json"
    with input_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    folds = leave_one_season_out(rows)
    result = {
        "data_status": "synthetic portfolio demonstration",
        "season_folds": [
            {"held_out_season": season, "train_rows": len(train), "test_rows": len(test)}
            for season, train, test in folds
        ],
        "metrics": evaluate_predictions(rows),
        "interpretation": (
            "Metrics describe the synthetic predictions only. They are not the original team results "
            "and do not establish real-world forecasting performance."
        ),
    }
    output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
