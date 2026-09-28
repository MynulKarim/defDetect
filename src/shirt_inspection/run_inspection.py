from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .config import load_config
from .database import InspectionDatabase
from .decision import make_decision
from .geometry import assess_structural_quality


def _predict_surface(model_path: str, image_paths: list[Path], confidence: float) -> list[dict[str, Any]]:
    """Run a trained YOLO detector and return database-friendly defect records."""
    from ultralytics import YOLO

    model = YOLO(model_path)
    detections: list[dict[str, Any]] = []
    for image_path, result in zip(image_paths, model.predict([str(path) for path in image_paths], conf=confidence, verbose=False)):
        names = result.names
        for box in result.boxes:
            class_id = int(box.cls.item())
            x_min, y_min, x_max, y_max = [round(float(value), 2) for value in box.xyxy[0].tolist()]
            detections.append({
                "image_path": str(image_path),
                "defect_class": names[class_id],
                "confidence": round(float(box.conf.item()), 4),
                "bbox_xyxy": [x_min, y_min, x_max, y_max],
            })
    return detections


def inspect_garment(config_path: str | Path, garment_id: str, model_path: str) -> dict[str, Any]:
    """Fuse YOLO surface detections with stored/predicted structural measurements.

    The sample uses the database measurements as geometry input. In production,
    replace that adapter with outputs of the segmentation and landmark models.
    """
    config = load_config(config_path)
    db = InspectionDatabase(config["data"]["database_path"])
    image_rows = db.images(config["data"]["views"])
    image_rows = image_rows[image_rows.garment_id == garment_id]
    if image_rows.empty:
        raise ValueError(f"Unknown garment ID: {garment_id}")
    image_paths = [Path(config["data"]["image_root"]) / item.file_path for item in image_rows.itertuples(index=False)]
    surface = _predict_surface(model_path, image_paths, config["decision"]["confidence_threshold"])
    measurements = db.measurements()
    structural = next(
        result for result in assess_structural_quality(measurements, config["geometry"]["default_z_threshold"])
        if result.garment_id == garment_id
    )
    decision = make_decision(surface, structural.severity, set(config["decision"]["critical_surface_classes"]))
    return {
        "garment_id": garment_id,
        "surface_defects": surface,
        "structural": {
            "severity": structural.severity,
            "failed_measurements": structural.failed_measurements,
            "maximum_absolute_z": structural.maximum_absolute_z,
        },
        "quality_decision": decision.__dict__,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run hybrid inspection for one finished shirt.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--garment-id", required=True)
    parser.add_argument("--weights", required=True, help="Trained YOLO .pt checkpoint")
    parser.add_argument("--output", default="outputs/inspection_result.json")
    args = parser.parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    result = inspect_garment(args.config, args.garment_id, args.weights)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Inspection result: {output}")


if __name__ == "__main__":
    main()
