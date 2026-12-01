#!/usr/bin/env python3
"""Create deterministic synthetic cutoff rows; no original project data is used."""

from __future__ import annotations

import csv
import random
from datetime import datetime, timedelta
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "examples" / "synthetic_cutoffs.csv"


def main() -> None:
    random.seed(611)
    fields = [
        "cutoff_timestamp",
        "season_year",
        "current_psi",
        "psi_lag_24h",
        "psi_lag_48h",
        "psi_lag_72h",
        "hotspot_count_24h",
        "hotspot_count_72h",
        "target_psi_ge_101_within_24h",
        "episode_id",
        "predicted_probability",
        "warning",
    ]
    rows = []
    for season in (2023, 2024, 2025):
        start = datetime(season, 6, 1, 6)
        event_days = {12: f"{season}-A", 13: f"{season}-A", 31: f"{season}-B"}
        history = [42.0, 44.0, 43.0]
        for day in range(40):
            is_event = day in event_days
            current = round(max(25.0, min(98.0, 46 + random.gauss(0, 8) + (28 if is_event else 0))), 1)
            hotspots = max(0, int(random.gauss(18, 7) + (45 if is_event else 0)))
            score = 0.05 + hotspots / 150 + max(current - 55, 0) / 110 + random.gauss(0, 0.035)
            # Deliberate synthetic mistakes keep the example useful for metric interpretation.
            if not is_event and day in (8, 27):
                score += 0.42
            if is_event and day == 31:
                score -= 0.30
            score = max(0.01, min(0.98, score))
            rows.append(
                {
                    "cutoff_timestamp": (start + timedelta(days=day)).isoformat(sep=" "),
                    "season_year": season,
                    "current_psi": current,
                    "psi_lag_24h": history[-1],
                    "psi_lag_48h": history[-2],
                    "psi_lag_72h": history[-3],
                    "hotspot_count_24h": hotspots,
                    "hotspot_count_72h": hotspots + random.randint(10, 70),
                    "target_psi_ge_101_within_24h": int(is_event),
                    "episode_id": event_days.get(day, ""),
                    "predicted_probability": round(score, 6),
                    "warning": int(score >= 0.5),
                }
            )
            history.append(current)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} synthetic rows to {OUTPUT}")


if __name__ == "__main__":
    main()
