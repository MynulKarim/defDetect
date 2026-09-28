from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Decision:
    decision: str
    severity: str
    rationale: str


def make_decision(surface_defects: list[dict], structural_severity: str, critical_classes: set[str]) -> Decision:
    """Transparent baseline; replace thresholds only after validation with QC experts."""
    classes = {item["defect_class"] for item in surface_defects}
    if classes & critical_classes or structural_severity == "critical":
        return Decision("Reject", "critical", "Critical surface or structural non-conformance.")
    if surface_defects or structural_severity == "major":
        return Decision("Rework", "major", "Visible surface defect or tolerance-exceeding geometry.")
    return Decision("Accept", "none", "No defect exceeds the configured acceptance threshold.")

