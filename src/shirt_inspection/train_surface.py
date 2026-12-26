from __future__ import annotations

import argparse
from pathlib import Path

from .config import load_config
from .prepare_dataset import prepare_yolo_dataset


def train(config_path: str | Path) -> Path:
    from ultralytics import YOLO

    config = load_config(config_path)
    dataset_yaml = prepare_yolo_dataset(config_path)
    settings = config["surface_model"]
    model = YOLO(settings["weights"])
    device = None if settings["device"] == "auto" else settings["device"]
    result = model.train(
        data=str(dataset_yaml),
        epochs=settings["epochs"],
        imgsz=settings["image_size"],
        batch=settings["batch"],
        patience=settings["patience"],
        device=device,
        workers=settings.get("workers", 4),
        amp=settings.get("amp", True),
        project=config["project"]["output_dir"],
        name="surface_yolo26",
        seed=config["project"]["seed"],
        deterministic=True,
    )
    return Path(result.save_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the YOLO26 surface-defect baseline.")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    print(f"Training outputs: {train(args.config)}")


if __name__ == "__main__":
    main()

