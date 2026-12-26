"""Non-destructive preprocessing for legacy sweater inspection photographs.

This module standardises presentation; it never edits defects, repairs fabric,
or converts image distances to millimetres. Original photos are always read
from the manifest and processed files are written to a separate directory.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .config import load_config


@dataclass(frozen=True)
class QualityRecord:
    image_id: str
    garment_id: str
    view: str
    source_path: str
    processed_path: str
    mask_path: str
    image_width_px: int
    image_height_px: int
    garment_area_ratio: float
    background_luminance_std: float
    blur_laplacian_variance: float
    boundary_touching: bool
    quality_status: str
    quality_reason: str


def _largest_component(mask: np.ndarray) -> np.ndarray:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count <= 1:
        return np.zeros_like(mask)
    largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    return np.where(labels == largest, 255, 0).astype(np.uint8)


def foreground_mask(image_bgr: np.ndarray, border_fraction: float = 0.05) -> np.ndarray:
    """Estimate a foreground silhouette from a mostly light, plain backdrop.

    The approach is intentionally conservative: it produces a mask for crop and
    silhouette features, not a defect mask. Every resulting quality record must
    be manually audited before being used as a gold-standard label.
    """
    height, width = image_bgr.shape[:2]
    border = max(2, round(min(height, width) * border_fraction))
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    samples = np.concatenate((lab[:border].reshape(-1, 3), lab[-border:].reshape(-1, 3), lab[:, :border].reshape(-1, 3), lab[:, -border:].reshape(-1, 3)))
    background = np.median(samples, axis=0)
    distance = np.linalg.norm(lab - background, axis=2)
    distance_uint8 = cv2.normalize(distance, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, mask = cv2.threshold(distance_uint8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = np.ones((7, 7), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    return _largest_component(mask)


def crop_and_pad(image: np.ndarray, mask: np.ndarray, output_size: int, padding_fraction: float) -> tuple[np.ndarray, np.ndarray]:
    ys, xs = np.where(mask > 0)
    if not len(xs):
        raise ValueError("No foreground garment could be isolated.")
    height, width = image.shape[:2]
    padding = round(max(xs.max() - xs.min(), ys.max() - ys.min()) * padding_fraction)
    x0, x1 = max(0, xs.min() - padding), min(width, xs.max() + padding + 1)
    y0, y1 = max(0, ys.min() - padding), min(height, ys.max() + padding + 1)
    cropped_image, cropped_mask = image[y0:y1, x0:x1], mask[y0:y1, x0:x1]
    scale = min(output_size / cropped_image.shape[1], output_size / cropped_image.shape[0])
    resized_size = (max(1, round(cropped_image.shape[1] * scale)), max(1, round(cropped_image.shape[0] * scale)))
    resized_image = cv2.resize(cropped_image, resized_size, interpolation=cv2.INTER_AREA)
    resized_mask = cv2.resize(cropped_mask, resized_size, interpolation=cv2.INTER_NEAREST)
    canvas = np.full((output_size, output_size, 3), 245, dtype=np.uint8)
    mask_canvas = np.zeros((output_size, output_size), dtype=np.uint8)
    top, left = (output_size - resized_size[1]) // 2, (output_size - resized_size[0]) // 2
    canvas[top:top + resized_size[1], left:left + resized_size[0]] = resized_image
    mask_canvas[top:top + resized_size[1], left:left + resized_size[0]] = resized_mask
    return canvas, mask_canvas


def normalized_geometry(mask: np.ndarray) -> dict[str, float]:
    """Return unitless silhouette descriptors, never physical measurements."""
    ys, xs = np.where(mask > 0)
    if not len(xs):
        raise ValueError("Cannot calculate geometry without a garment mask.")
    height = float(ys.max() - ys.min() + 1)
    width = float(xs.max() - xs.min() + 1)
    centre_x = (xs.min() + xs.max()) / 2
    left_area = float(np.sum((mask > 0) & (np.indices(mask.shape)[1] < centre_x)))
    right_area = float(np.sum((mask > 0) & (np.indices(mask.shape)[1] >= centre_x)))
    bottom_band = np.where(mask[int(ys.min() + 0.85 * height):ys.max() + 1] > 0)
    hem_slope = 0.0
    if len(bottom_band[0]) > 10:
        bottom_y = bottom_band[0].astype(float)
        bottom_x = bottom_band[1].astype(float)
        hem_slope = float(np.polyfit(bottom_x, bottom_y, 1)[0])
    return {
        "garment_height_px": height,
        "garment_width_px": width,
        "aspect_ratio_width_over_height": width / height,
        "left_right_area_ratio": left_area / max(right_area, 1.0),
        "centroid_x_offset_normalized": float(xs.mean() - centre_x) / width,
        "hem_slope_proxy": hem_slope,
    }


def _quality_status(mask: np.ndarray, image: np.ndarray, minimum_area: float) -> tuple[str, str, dict[str, float | bool]]:
    height, width = mask.shape
    area_ratio = float(np.mean(mask > 0))
    border = np.concatenate((mask[0], mask[-1], mask[:, 0], mask[:, -1]))
    boundary_touching = bool(np.any(border > 0))
    background = image[mask == 0]
    luminance_std = float(np.std(cv2.cvtColor(background.reshape(-1, 1, 3), cv2.COLOR_BGR2GRAY))) if len(background) else float("nan")
    blur = float(cv2.Laplacian(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
    if area_ratio < minimum_area:
        status, reason = "exclude", "garment mask is too small or failed"
    elif boundary_touching:
        status, reason = "manual_review", "garment touches an image boundary"
    elif blur < 30:
        status, reason = "manual_review", "image appears blurred"
    else:
        status, reason = "usable", "automatic crop and mask passed basic checks"
    return status, reason, {"garment_area_ratio": area_ratio, "background_luminance_std": luminance_std, "blur_laplacian_variance": blur, "boundary_touching": boundary_touching}


def preprocess_manifest(config_path: str | Path) -> pd.DataFrame:
    config = load_config(config_path)
    settings = config["sweater_preprocessing"]
    manifest_path, output_root = Path(settings["manifest_path"]), Path(settings["output_dir"])
    manifest = pd.read_csv(manifest_path)
    required = {"image_id", "garment_id", "view", "file_path", "rotation_degrees"}
    missing = required - set(manifest.columns)
    if missing:
        raise ValueError(f"Manifest is missing columns: {sorted(missing)}")
    output_root.mkdir(parents=True, exist_ok=True)
    records: list[QualityRecord] = []
    geometry_rows: list[dict[str, float | str]] = []
    for row in manifest.itertuples(index=False):
        source = Path(row.file_path)
        image = cv2.imread(str(source), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {source}")
        rotation = int(row.rotation_degrees) % 360
        if rotation == 90:
            image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
        elif rotation == 180:
            image = cv2.rotate(image, cv2.ROTATE_180)
        elif rotation == 270:
            image = cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
        elif rotation != 0:
            raise ValueError(f"rotation_degrees must be 0, 90, 180, or 270: {row.image_id}")
        source_height, source_width = image.shape[:2]
        mask = foreground_mask(image, settings["background_border_fraction"])
        status, reason, metrics = _quality_status(mask, image, settings["minimum_foreground_area_fraction"])
        processed, processed_mask = crop_and_pad(image, mask, settings["output_size"], settings["padding_fraction"])
        processed_path = output_root / "images" / f"{row.image_id}.png"
        mask_path = output_root / "masks" / f"{row.image_id}_mask.png"
        processed_path.parent.mkdir(parents=True, exist_ok=True)
        mask_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(processed_path), processed)
        cv2.imwrite(str(mask_path), processed_mask)
        records.append(QualityRecord(str(row.image_id), str(row.garment_id), str(row.view), str(source), str(processed_path), str(mask_path), source_width, source_height, **metrics, quality_status=status, quality_reason=reason))
        geometry_rows.append({"image_id": row.image_id, "garment_id": row.garment_id, "view": row.view, **normalized_geometry(processed_mask)})
    quality = pd.DataFrame(asdict(item) for item in records)
    quality.to_csv(output_root / "image_quality.csv", index=False)
    pd.DataFrame(geometry_rows).to_csv(output_root / "normalized_geometry.csv", index=False)
    (output_root / "preprocessing_manifest.json").write_text(json.dumps({"source_manifest": str(manifest_path), "configuration": settings}, indent=2), encoding="utf-8")
    return quality


def main() -> None:
    parser = argparse.ArgumentParser(description="Non-destructively preprocess legacy sweater photographs.")
    parser.add_argument("--config", default="configs/sweater_images.yaml")
    args = parser.parse_args()
    quality = preprocess_manifest(args.config)
    print(quality.groupby("quality_status").size().to_string())


if __name__ == "__main__":
    main()
