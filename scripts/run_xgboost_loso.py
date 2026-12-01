#!/usr/bin/env python3
"""Optional XGBoost leave-one-season-out run on the synthetic dataset."""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

try:
    import pandas as pd
    from xgboost import XGBClassifier
except ImportError as exc:
    raise SystemExit("Install optional dependencies: python3 -m pip install -r requirements-ml.txt") from exc

from haze_portfolio import evaluate_predictions  # noqa: E402


FEATURES = [
    "current_psi",
    "psi_lag_24h",
    "psi_lag_48h",
    "psi_lag_72h",
    "hotspot_count_24h",
    "hotspot_count_72h",
]
TARGET = "target_psi_ge_101_within_24h"


def main() -> None:
    frame = pd.read_csv(ROOT / "examples" / "synthetic_cutoffs.csv")
    predictions = pd.Series(index=frame.index, dtype=float)
    for season in sorted(frame["season_year"].unique()):
        train = frame[frame["season_year"] != season]
        test = frame[frame["season_year"] == season]
        positives = int(train[TARGET].sum())
        negatives = len(train) - positives
        model = XGBClassifier(
            n_estimators=80,
            max_depth=2,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=negatives / positives,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            random_state=611,
            n_jobs=1,
        )
        model.fit(train[FEATURES], train[TARGET])
        predictions.loc[test.index] = model.predict_proba(test[FEATURES])[:, 1]

    evaluated = frame.copy()
    evaluated["predicted_probability"] = predictions
    evaluated["warning"] = (evaluated["predicted_probability"] >= 0.5).astype(int)
    metrics = evaluate_predictions(evaluated.to_dict(orient="records"))
    print("Synthetic season-held-out XGBoost demonstration")
    for key, value in metrics.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
