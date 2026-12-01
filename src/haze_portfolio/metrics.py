"""Transparent rare-event metrics for checked prediction rows."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from .data_contract import TARGET, validate_cutoff_rows


def average_precision(labels: list[int], probabilities: list[float]) -> float:
    positives = sum(labels)
    if positives == 0:
        return 0.0
    ranked = sorted(zip(probabilities, labels), key=lambda item: item[0], reverse=True)
    true_positives = 0
    precision_sum = 0.0
    for rank, (_, label) in enumerate(ranked, start=1):
        if label:
            true_positives += 1
            precision_sum += true_positives / rank
    return precision_sum / positives


def evaluate_predictions(rows: Iterable[Mapping[str, object]]) -> dict[str, float | int]:
    checked = validate_cutoff_rows(rows)
    early = [row for row in checked if float(row["current_psi"]) < 101.0]
    labels = [int(row[TARGET]) for row in early]
    warnings = [int(row["warning"]) for row in early]
    probabilities = [float(row["predicted_probability"]) for row in early]

    positives = sum(labels)
    negatives = len(labels) - positives
    true_positives = sum(label == 1 and warning == 1 for label, warning in zip(labels, warnings))
    false_positives = sum(label == 0 and warning == 1 for label, warning in zip(labels, warnings))

    episode_ids = {str(row["episode_id"]) for row in early if int(row[TARGET]) == 1 and row["episode_id"]}
    warned_episode_ids = {
        str(row["episode_id"])
        for row in early
        if int(row[TARGET]) == 1 and int(row["warning"]) == 1 and row["episode_id"]
    }

    return {
        "eligible_cutoffs": len(early),
        "positive_cutoffs": positives,
        "episode_count": len(episode_ids),
        "episodes_covered": len(warned_episode_ids),
        "episode_coverage": len(warned_episode_ids) / len(episode_ids) if episode_ids else 0.0,
        "cutoff_recall": true_positives / positives if positives else 0.0,
        "false_alerts": false_positives,
        "false_alert_rate": false_positives / negatives if negatives else 0.0,
        "average_precision": average_precision(labels, probabilities),
    }


def leave_one_season_out(rows: Iterable[Mapping[str, object]]) -> list[tuple[int, list[dict], list[dict]]]:
    checked = validate_cutoff_rows(rows)
    seasons = sorted({int(row["season_year"]) for row in checked})
    if len(seasons) < 2:
        raise ValueError("Season-held-out validation requires at least two seasons")
    return [
        (
            season,
            [row for row in checked if int(row["season_year"]) != season],
            [row for row in checked if int(row["season_year"]) == season],
        )
        for season in seasons
    ]
