# Finished-shirt inspection with YOLO26

A GitHub- and Google Colab-ready starter implementation for the Master's thesis project: automated surface-defect detection, geometric structural inspection, and Accept/Rework/Reject quality decisions.

## What is included

- A self-contained **synthetic** SQLite sample database and whole-shirt SVG images in `data/sample/`.
- A database adapter so the sample source can later be replaced without changing model code.
- Leakage-safe garment-level train/validation/test preparation for YOLO.
- YOLO26 surface-defect training script.
- A transparent structural-quality baseline based on calibrated measurements and reference deviations.
- A starter Colab notebook at `notebooks/colab_quickstart.ipynb`.

The included sample is only a data-contract and pipeline demonstration. It has too few examples for meaningful ML results. Use real factory imagery for experiments, metrics, or thesis claims.

## Repository layout

```text
configs/                 Configuration only; change paths and hyperparameters here.
data/sample/             Synthetic SQLite database, SVG images, and CSV exports.
src/shirt_inspection/    Reusable Python package.
notebooks/               Google Colab quickstart.
tests/                   Fast data-contract tests.
```

## Local setup

```bash
git clone <YOUR-REPOSITORY-URL>
cd shirt-inspection-yolo26
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Prepare the YOLO dataset:

```bash
python -m shirt_inspection.prepare_dataset --config configs/default.yaml
```

Run the geometry-only baseline:

```bash
python -m shirt_inspection.evaluate_geometry --config configs/default.yaml
```

Train the surface model after replacing the synthetic dataset with real data:

```bash
python -m shirt_inspection.train_surface --config configs/default.yaml
```

Inspect a garment after training:

```bash
python -m shirt_inspection.run_inspection --garment-id G003 --weights runs/surface_yolo26/weights/best.pt
```

## Using Google Colab

Open `notebooks/colab_quickstart.ipynb` in Colab. Set `REPOSITORY_URL` in the first cell, choose a GPU runtime for training, then run cells in order.

## Replacing the sample dataset

1. Copy the production SQLite database and image folder to a location accessible from the runtime, such as Google Drive.
2. Preserve the core tables: `images`, `surface_defects`, `landmarks`, `structural_measurements`, and `qc_decisions`. See the supplied database for column names.
3. Update only `data.database_path`, `data.image_root`, and `surface_model.classes` in a new YAML configuration.
4. Confirm that image paths in `images.file_path` are relative to `image_root` and that annotation coordinates use the source image dimensions.
5. Create train/validation/test splits at the garment level. Never split front/back images of a garment across folds.
6. Build style/size reference profiles only from accepted garments in the training split.

## Existing sweater photographs

The reviewed image inventory is available in `data/sweater_inventory/inventory.csv`, with all 205 source photos in its `images/` folder. Paths are relative to the repository root. Pair IDs and front/back labels are **provisional**; confirm the matches before splitting or training. Images without a proposed match retain their image IDs. Some pictures contain defect text or show trousers, as noted in the inventory; review their suitability before use. This inventory is a review artifact, not a ready-to-train manifest.

For legacy sweater photographs that cannot be retaken, use the dedicated non-destructive workflow. It removes background variation for model input, retains originals, records image-quality flags, and produces **unitless silhouette features**. It does not fabricate flatness, remove defects, or claim millimetre measurements.

1. Copy `data/sweater_manifest_template.csv` to `data/sweater_manifest.csv`.
2. Add one front/back row per physical sweater. The two rows must share the same `garment_id`.
3. Set `file_path` to each original JPEG and specify a manual `rotation_degrees` value where needed.
4. Review all `manual_review` and `exclude` records in the generated quality CSV before annotation.

```bash
python -m shirt_inspection.sweater_preprocessing --config configs/sweater_images.yaml
python -m shirt_inspection.sweater_cross_validation --config configs/sweater_images.yaml
```

The workflow writes, without changing the originals:

```text
data/sweater_processed/images/             standardised crop-and-pad images
data/sweater_processed/masks/              estimated garment masks
data/sweater_processed/image_quality.csv   quality flags for manual review
data/sweater_processed/normalized_geometry.csv
data/sweater_folds/fold_assignments.csv    leakage-safe grouped folds
```

For these photos, report ratios and silhouette asymmetry only—not sleeve lengths or hem variation in millimetres. Restrict defect labels to defects that annotators can reliably see at the original resolution.

## Recommended real-data configuration

For a real GPU-backed collection, change `surface_model.weights` to `yolo26m.pt`, use `image_size: 1280` or higher for small defects, and compare whole-image inference with overlapping tiles. Retain YOLOv8 and YOLO11 as baselines for the thesis.

## License note

Check the current Ultralytics license before production deployment. Research use and an industrial commercial deployment can have different licensing requirements.

