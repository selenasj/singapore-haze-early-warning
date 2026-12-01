"""Cutoff, target, and quality rules for the public synthetic demonstration."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Iterable, Mapping


TARGET = "target_psi_ge_101_within_24h"
REQUIRED_FIELDS = {
    "cutoff_timestamp",
    "season_year",
    "current_psi",
    TARGET,
    "episode_id",
    "predicted_probability",
    "warning",
}
FORBIDDEN_FEATURE_FIELDS = {
    "future_max_national_psi_24h",
    "future_psi_observations_24h",
    TARGET,
}


class DataContractError(ValueError):
    """Raised when a row violates the public modelling contract."""


def parse_timestamp(value: str) -> datetime:
    try:
        return datetime.fromisoformat(value)
    except (TypeError, ValueError) as exc:
        raise DataContractError(f"Invalid ISO timestamp: {value!r}") from exc


def validate_feature_names(feature_names: Iterable[str]) -> None:
    leaked = sorted(set(feature_names) & FORBIDDEN_FEATURE_FIELDS)
    if leaked:
        raise DataContractError(f"Future or target fields cannot be features: {leaked}")


def validate_cutoff_rows(rows: Iterable[Mapping[str, object]]) -> list[dict[str, object]]:
    checked: list[dict[str, object]] = []
    seen: set[datetime] = set()
    for row_number, source in enumerate(rows, start=2):
        row = dict(source)
        missing = REQUIRED_FIELDS - row.keys()
        if missing:
            raise DataContractError(f"Row {row_number} missing fields: {sorted(missing)}")

        cutoff = parse_timestamp(str(row["cutoff_timestamp"]))
        if cutoff.hour != 6 or cutoff.minute != 0 or cutoff.second != 0:
            raise DataContractError(f"Row {row_number} is not aligned to 06:00: {cutoff}")
        if cutoff in seen:
            raise DataContractError(f"Duplicate cutoff: {cutoff.isoformat()}")
        seen.add(cutoff)

        target = int(row[TARGET])
        warning = int(row["warning"])
        probability = float(row["predicted_probability"])
        current_psi = float(row["current_psi"])
        if target not in (0, 1) or warning not in (0, 1):
            raise DataContractError(f"Row {row_number} target and warning must be binary")
        if not 0.0 <= probability <= 1.0:
            raise DataContractError(f"Row {row_number} probability must be between 0 and 1")
        if current_psi < 0:
            raise DataContractError(f"Row {row_number} PSI cannot be negative")

        row.update(
            cutoff_timestamp=cutoff,
            season_year=int(row["season_year"]),
            current_psi=current_psi,
            target_psi_ge_101_within_24h=target,
            predicted_probability=probability,
            warning=warning,
        )
        checked.append(row)

    if not checked:
        raise DataContractError("No cutoff rows supplied")
    return checked


def build_cutoff_targets(
    hourly_rows: Iterable[Mapping[str, object]],
    unhealthy_threshold: float = 101.0,
) -> list[dict[str, object]]:
    """Build targets from hourly PSI values in (06:00, 06:00 + 24h]."""
    parsed: dict[datetime, float] = {}
    for source in hourly_rows:
        timestamp = parse_timestamp(str(source["timestamp_sgt"]))
        if timestamp in parsed:
            raise DataContractError(f"Duplicate hourly timestamp: {timestamp.isoformat()}")
        parsed[timestamp] = float(source["national_psi"])

    targets: list[dict[str, object]] = []
    for cutoff in sorted(ts for ts in parsed if ts.hour == 6 and ts.minute == 0 and ts.second == 0):
        future_times = [cutoff + timedelta(hours=hour) for hour in range(1, 25)]
        if not all(ts in parsed for ts in future_times):
            continue
        future_values = [parsed[ts] for ts in future_times]
        targets.append(
            {
                "cutoff_timestamp": cutoff.isoformat(sep=" "),
                "current_psi": parsed[cutoff],
                "future_max_national_psi_24h": max(future_values),
                "future_psi_observations_24h": len(future_values),
                TARGET: int(max(future_values) >= unhealthy_threshold),
            }
        )
    return targets
