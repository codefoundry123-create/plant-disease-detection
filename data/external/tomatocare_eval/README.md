# TomatoCare independent external evaluation set

This is a separate evaluation-only collection. No images have been collected or
evaluated yet. Do not copy PlantVillage or Caltech-101 images here and call them
external; both sources were used by the existing detector, and PlantVillage was
used by the disease classifier.

## Image layout

Place only independently sourced images under `images/`:

```text
images/
  tomato_leaves/<disease-label>/
  non_tomato_plant_leaves/<species-slug>/
  non_leaf_objects/<object-category>/
  uncertain_or_unverified/
```

Tomato disease folder names must exactly match `data/processed/classes.json`.
Keep originals unchanged. Record each image in `manifest.csv` using a path
relative to `images/`, such as `tomato_leaves/Early_blight/field_0001.jpg`.
The directory is intentionally separate from `data/raw/` and
`data/processed/`.

## Manifest fields

| Field | Meaning |
|---|---|
| `image_filename` | Relative filename under `images/` |
| `source` | Dataset, contributor, or collection identifier |
| `source_url` | Direct dataset/source URL; use a stable page, not a search URL |
| `actual_label` | `tomato_leaf`, `non_tomato_leaf`, `non_leaf`, or `uncertain` |
| `species` | Plant species for leaf images; blank for non-leaf objects if unknown |
| `disease_label` | Exact configured disease class for verified tomato leaves; blank otherwise |
| `collection_date` | `YYYY-MM-DD` when known; otherwise blank |
| `license_or_usage` | Exact license/permission or `unknown` until verified |
| `usage_url` | Link to the license or usage terms when available |

Do not download or redistribute an image until its source, license, and permitted
use have been checked. Preserve attribution and license text outside the image
file as required. Do not infer labels from a model prediction. `uncertain` rows
are quarantined for review and excluded from supervised metric calculations.
Record disease labels only after review by a qualified labeler; record labeler
and adjudication notes in an accompanying private collection log if applicable.

## Read-only integrity validation

From the repository root:

```powershell
.\.venv\Scripts\python.exe -m src.validate_external_dataset
```

The validator reads the fixed manifest and image tree, prints JSON to stdout,
and does not alter images or write results. It checks paths, required labels,
metadata completeness, formats, decodability, dimensions, exact SHA-256
duplicates within the external collection, overlap with the binary detector and
disease classifier train/validation content hashes, and unmanifested files. It
fails closed if all four configured train/validation manifests cannot be checked.
The supported formats and size/dimension
limits match the API: JPEG, PNG, WEBP, BMP; at most 4096 pixels per side and
16,000,000 pixels total.

## Run external evaluation

After validation succeeds and labels/usage rights have been reviewed, run:

```powershell
.\.venv\Scripts\python.exe -m src.evaluate_external
```

The runner validates again, loads the existing checkpoints through the API
inference service, and writes metadata-only reports to a unique folder under
`results/tomatocare_external_evaluation/`. It refuses invalid data and never
overwrites a prior run. If the manifest is empty, it writes a `no_samples`
report without loading the models.

## Evaluation protocol

See `EVALUATION_PROTOCOL.md`. Freeze the model checkpoints, class ordering,
preprocessing, and calibration configuration before evaluating this collection.
The independent set is an audit only: never feed it into the existing training,
validation, calibration, or threshold-selection pipelines.
