from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class StructuralResult:
    garment_id: str
    failed_measurements: tuple[str, ...]
    maximum_absolute_z: float
    severity: str


def assess_structural_quality(measurements: pd.DataFrame, z_threshold: float = 2.0) -> list[StructuralResult]:
    """Assess calibrated measurements against training-only reference profiles."""
    results: list[StructuralResult] = []
    for garment_id, group in measurements.groupby("garment_id"):
        failed = group[(group["result"] == "fail") | (group["deviation_z"].abs() >= z_threshold)]
        max_z = float(group["deviation_z"].abs().max())
        severity = "none" if failed.empty else ("critical" if max_z >= 3 else "major")
        results.append(StructuralResult(garment_id, tuple(failed["measurement_name"]), max_z, severity))
    return results

