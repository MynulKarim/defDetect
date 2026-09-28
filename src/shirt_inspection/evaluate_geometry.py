from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from .config import load_config
from .database import InspectionDatabase
from .geometry import assess_structural_quality


def evaluate(config_path: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    config = load_config(config_path)
    db = InspectionDatabase(config["data"]["database_path"])
    predicted = assess_structural_quality(db.measurements(), config["geometry"]["default_z_threshold"])
    prediction_frame = pd.DataFrame([{"garment_id": x.garment_id, "predicted_structural_severity": x.severity} for x in predicted])
    actual = db.qc_decisions()[["garment_id", "structural_severity"]]
    merged = actual.merge(prediction_frame, on="garment_id")
    labels = ["none", "major", "critical"]
    matrix = pd.DataFrame(confusion_matrix(merged.structural_severity, merged.predicted_structural_severity, labels=labels), index=labels, columns=labels)
    print(classification_report(merged.structural_severity, merged.predicted_structural_severity, labels=labels, zero_division=0))
    return merged, matrix


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate structural rules against QC labels.")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    _, matrix = evaluate(args.config)
    print("Confusion matrix:\n", matrix)


if __name__ == "__main__":
    main()

