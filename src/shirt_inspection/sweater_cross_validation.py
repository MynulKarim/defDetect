"""Leakage-safe cross-validation assignment for paired sweater images."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

from .config import load_config


def create_grouped_folds(manifest: pd.DataFrame, folds: int, stratify_column: str, seed: int) -> pd.DataFrame:
    required = {"image_id", "garment_id", "view"}
    missing = required - set(manifest.columns)
    if missing:
        raise ValueError(f"Manifest is missing columns: {sorted(missing)}")
    if manifest.garment_id.nunique() < folds:
        raise ValueError("The number of garments must be at least the number of folds.")
    assignments = manifest[["image_id", "garment_id", "view"]].copy()
    assignments["fold"] = -1
    usable_stratification = stratify_column in manifest and manifest[stratify_column].notna().all() and manifest[stratify_column].nunique() > 1
    if usable_stratification:
        splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
        iterator = splitter.split(manifest, y=manifest[stratify_column], groups=manifest.garment_id)
    else:
        splitter = GroupKFold(n_splits=folds)
        iterator = splitter.split(manifest, groups=manifest.garment_id)
    for fold, (_, test_indices) in enumerate(iterator):
        assignments.loc[test_indices, "fold"] = fold
    leak_check = assignments.groupby("garment_id").fold.nunique().max()
    if leak_check != 1:
        raise RuntimeError("Garment leakage detected: one garment was assigned to multiple folds.")
    return assignments


def main() -> None:
    parser = argparse.ArgumentParser(description="Make garment-grouped cross-validation folds.")
    parser.add_argument("--config", default="configs/sweater_images.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    settings = config["cross_validation"]
    manifest = pd.read_csv(settings["manifest_path"])
    assignments = create_grouped_folds(manifest, settings["folds"], settings["stratify_column"], settings["seed"])
    output = Path(settings["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    assignments.to_csv(output / "fold_assignments.csv", index=False)
    print(assignments.groupby("fold").garment_id.nunique().to_string())


if __name__ == "__main__":
    main()
