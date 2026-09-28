from __future__ import annotations

import argparse
import shutil
from collections import defaultdict
from pathlib import Path

import cairosvg
import yaml
from sklearn.model_selection import GroupShuffleSplit

from .config import load_config
from .database import InspectionDatabase


def _split_garments(images, split: dict[str, float], seed: int) -> dict[str, str]:
    """Assign a split per garment, never per image, preventing view leakage."""
    garments = images[["garment_id"]].drop_duplicates().reset_index(drop=True)
    if len(garments) < 6:
        raise ValueError("At least six garments are required for a train/val/test split.")
    train_fraction = split["train"]
    holdout_fraction = 1 - train_fraction
    first = GroupShuffleSplit(n_splits=1, test_size=holdout_fraction, random_state=seed)
    train_index, holdout_index = next(first.split(garments, groups=garments["garment_id"]))
    assignments = {garments.iloc[i].garment_id: "train" for i in train_index}
    holdout = garments.iloc[holdout_index].reset_index(drop=True)
    val_share_of_holdout = split["val"] / (split["val"] + split["test"])
    second = GroupShuffleSplit(n_splits=1, test_size=1 - val_share_of_holdout, random_state=seed + 1)
    val_index, test_index = next(second.split(holdout, groups=holdout["garment_id"]))
    assignments.update({holdout.iloc[i].garment_id: "val" for i in val_index})
    assignments.update({holdout.iloc[i].garment_id: "test" for i in test_index})
    return assignments


def _materialise_image(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source.suffix.lower() == ".svg":
        cairosvg.svg2png(url=str(source), write_to=str(destination), output_width=800, output_height=900)
    else:
        shutil.copy2(source, destination)


def prepare_yolo_dataset(config_path: str | Path) -> Path:
    config = load_config(config_path)
    db = InspectionDatabase(config["data"]["database_path"])
    root = Path(config["data"]["processed_dir"]).resolve()
    if root.exists():
        shutil.rmtree(root)
    classes = config["surface_model"]["classes"]
    class_to_id = {name: index for index, name in enumerate(classes)}
    images = db.images(config["data"]["views"])
    defects = db.surface_defects()
    assignments = _split_garments(images, config["data"]["split"], config["project"]["seed"])
    grouped_defects = defaultdict(list)
    for defect in defects.itertuples(index=False):
        if defect.defect_class in class_to_id:
            grouped_defects[defect.image_id].append(defect)

    for image in images.itertuples(index=False):
        split = assignments[image.garment_id]
        stem = Path(image.file_path).stem
        output_image = root / "images" / split / f"{stem}.png"
        source = Path(config["data"]["image_root"]) / image.file_path
        _materialise_image(source, output_image)
        label_path = root / "labels" / split / f"{stem}.txt"
        label_path.parent.mkdir(parents=True, exist_ok=True)
        lines: list[str] = []
        # The source database stores coordinates for its native 800 x 900 images.
        for defect in grouped_defects[image.image_id]:
            xc = ((defect.x_min + defect.x_max) / 2) / 800
            yc = ((defect.y_min + defect.y_max) / 2) / 900
            width = (defect.x_max - defect.x_min) / 800
            height = (defect.y_max - defect.y_min) / 900
            lines.append(f"{class_to_id[defect.defect_class]} {xc:.6f} {yc:.6f} {width:.6f} {height:.6f}")
        label_path.write_text("\n".join(lines), encoding="utf-8")

    dataset_yaml = {
        "path": str(root),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {index: name for name, index in class_to_id.items()},
    }
    yaml_path = root / "dataset.yaml"
    yaml_path.write_text(yaml.safe_dump(dataset_yaml, sort_keys=False), encoding="utf-8")
    return yaml_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a leakage-safe YOLO dataset from SQLite.")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    print(f"Prepared YOLO dataset: {prepare_yolo_dataset(args.config)}")


if __name__ == "__main__":
    main()

