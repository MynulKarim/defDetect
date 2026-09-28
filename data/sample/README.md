# Synthetic finished-shirt inspection sample database

This prototype contains **12 synthetic shirts** and **24 SVG whole-shirt views**. It illustrates the relational schema needed for a hybrid surface-defect and structural-quality inspection thesis.

## Open the database

The SQLite file is `shirt_inspection_sample.sqlite`. CSV exports are included for review in spreadsheet software. Image paths stored in `images.file_path` are relative to this folder.

## Included examples

- 4 accepted, defect-free shirts (including one reference shirt)
- surface defects: oil mark, hole, stain, puckering, needle mark, loose thread
- structural defects: uneven sleeve, crooked placket, uneven hem, crooked collar
- multi-defect shirts: G007 and G008
- front/back images, landmarks, calibration/session fields, measurement deviations, and human QC decisions

## Important limitation

All garments, images, measurements, and labels are deliberately synthetic and illustrative. Do not train, validate, or report performance from this sample. Replace it with factory data collected under the thesis protocol.
