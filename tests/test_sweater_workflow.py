from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from shirt_inspection.sweater_cross_validation import create_grouped_folds
from shirt_inspection.sweater_preprocessing import foreground_mask, normalized_geometry


def test_foreground_mask_and_geometry_for_plain_background() -> None:
    image = np.full((200, 200, 3), 245, dtype=np.uint8)
    cv2.rectangle(image, (50, 30), (150, 180), (75, 100, 165), thickness=-1)
    mask = foreground_mask(image)
    geometry = normalized_geometry(mask)
    assert mask.mean() > 0
    assert 0.5 < geometry["aspect_ratio_width_over_height"] < 1.0


def test_grouped_folds_keep_front_and_back_together() -> None:
    manifest = pd.DataFrame({
        "image_id": [f"SW{i}_{view}" for i in range(6) for view in ("front", "back")],
        "garment_id": [f"SW{i}" for i in range(6) for _ in ("front", "back")],
        "view": [view for _ in range(6) for view in ("front", "back")],
        "has_visible_defect": [i % 2 for i in range(6) for _ in ("front", "back")],
    })
    folds = create_grouped_folds(manifest, folds=3, stratify_column="has_visible_defect", seed=42)
    assert folds.groupby("garment_id").fold.nunique().eq(1).all()
