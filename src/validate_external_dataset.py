"""Read-only integrity and manifest checks for the external evaluation set."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import warnings
from collections import Counter, defaultdict
from datetime import date
from functools import lru_cache
from pathlib import Path

from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CLASSES_JSON = DATA / "processed" / "classes.json"


EXTERNAL_ROOT = DATA / "external" / "tomatocare_eval"
IMAGES_ROOT = EXTERNAL_ROOT / "images"
MANIFEST_PATH = EXTERNAL_ROOT / "manifest.csv"
SUPPORTED_FORMATS = {
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".png": "PNG",
    ".webp": "WEBP",
    ".bmp": "BMP",
}
MAX_IMAGE_WIDTH = 4096
MAX_IMAGE_HEIGHT = 4096
MAX_IMAGE_PIXELS = 16_000_000
MANIFEST_FIELDS = [
    "image_filename",
    "source",
    "source_url",
    "actual_label",
    "species",
    "disease_label",
    "collection_date",
    "license_or_usage",
    "usage_url",
]
ACTUAL_LABELS = {"tomato_leaf", "non_tomato_leaf", "non_leaf", "uncertain"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@lru_cache(maxsize=1)
def _known_train_validation_hashes() -> tuple[set[str], list[str], list[str]]:
    """Read exact-content references from train/validation manifests only."""
    known: set[str] = set()
    checked: list[str] = []
    reference_errors: list[str] = []
    manifest_paths = [
        DATA / "processed" / "tomato_leaf_detector" / "train.csv",
        DATA / "processed" / "tomato_leaf_detector" / "val.csv",
        DATA / "processed" / "train.csv",
        DATA / "processed" / "val.csv",
    ]
    for path in manifest_paths:
        if not path.is_file():
            reference_errors.append(f"training/validation hash manifest is missing: {path.relative_to(ROOT).as_posix()}")
            continue
        try:
            with path.open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            if not rows:
                reference_errors.append(f"training/validation hash manifest is empty: {path.relative_to(ROOT).as_posix()}")
                continue
            digests: list[str] = []
            for row in rows:
                value = (row.get("sha256") or "").strip().lower()
                if len(value) == 64 and all(char in "0123456789abcdef" for char in value):
                    digests.append(value)
                    continue
                image_path = Path(row.get("path") or "")
                if not image_path.is_absolute():
                    image_path = ROOT / image_path
                if not image_path.is_file():
                    reference_errors.append(
                        f"training/validation image is unavailable for overlap check: {path.relative_to(ROOT).as_posix()}"
                    )
                    break
                digests.append(_sha256(image_path))
            else:
                known.update(digests)
                checked.append(path.relative_to(ROOT).as_posix())
        except (OSError, csv.Error):
            reference_errors.append(f"training/validation hash manifest could not be read: {path.relative_to(ROOT).as_posix()}")
    return known, checked, reference_errors


def _inside(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def _image_problem(path: Path) -> tuple[str | None, tuple[int, int] | None]:
    """Return a validation error and dimensions without changing the image."""
    expected_format = SUPPORTED_FORMATS.get(path.suffix.lower())
    if expected_format is None:
        return "unsupported_extension", None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(path) as image:
                image_format = image.format
                dimensions = image.size
                if image_format != expected_format:
                    return "extension_format_mismatch", dimensions
                width, height = dimensions
                if width > MAX_IMAGE_WIDTH or height > MAX_IMAGE_HEIGHT:
                    return "dimensions_exceed_limit", dimensions
                if width * height > MAX_IMAGE_PIXELS:
                    return "pixel_count_exceeds_limit", dimensions
                image.verify()
        return None, dimensions
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        return "decompression_bomb", None
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
        return "corrupt_or_unreadable", None


def validate_external_dataset(root: Path = EXTERNAL_ROOT) -> dict:
    """Validate the fixed dataset layout and manifest without writing files.

    ``root`` is injectable for unit tests. The command-line entry point always
    uses :data:`EXTERNAL_ROOT` and accepts no arbitrary manifest path.
    """
    root = Path(root).resolve()
    images_root = (root / "images").resolve()
    manifest_path = root / "manifest.csv"
    errors: list[str] = []
    warnings_list: list[str] = []
    rows: list[dict[str, str]] = []
    if not manifest_path.is_file():
        return {"status": "invalid", "errors": ["manifest.csv is missing"], "warnings": []}

    with manifest_path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        missing_columns = [name for name in MANIFEST_FIELDS if name not in (reader.fieldnames or [])]
        if missing_columns:
            errors.append(f"manifest is missing columns: {missing_columns}")
        rows = [dict(row) for row in reader]

    try:
        disease_classes = json.loads(CLASSES_JSON.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        disease_classes = []
        errors.append("configured disease class list could not be read")

    counts = Counter()
    missing_metadata = Counter()
    class_distribution = Counter()
    species_distribution = Counter()
    seen_filenames: set[str] = set()
    filename_rows: dict[str, list[int]] = defaultdict(list)
    hashes: dict[str, list[str]] = defaultdict(list)
    if rows:
        known_train_val_hashes, known_manifests_checked, reference_errors = _known_train_validation_hashes()
        errors.extend(reference_errors)
        if len(known_manifests_checked) != 4:
            errors.append("could not verify overlap against every configured training/validation manifest")
    else:
        known_train_val_hashes, known_manifests_checked = set(), []
    train_val_overlaps: list[str] = []
    listed_files: set[Path] = set()
    image_checks = Counter()

    for row_number, row in enumerate(rows, start=2):
        filename = (row.get("image_filename") or "").strip()
        source = (row.get("source") or "").strip()
        source_url = (row.get("source_url") or "").strip()
        actual_label = (row.get("actual_label") or "").strip()
        species = (row.get("species") or "").strip()
        disease_label = (row.get("disease_label") or "").strip()
        counts[actual_label or "missing_label"] += 1
        if not source:
            missing_metadata["source"] += 1
            errors.append(f"row {row_number}: source is required")
        if not source_url:
            missing_metadata["source_url"] += 1
            errors.append(f"row {row_number}: source_url is required")
        if not (row.get("license_or_usage") or "").strip():
            missing_metadata["license_or_usage"] += 1
            errors.append(f"row {row_number}: license_or_usage is required before evaluation")
        elif (row.get("license_or_usage") or "").strip().lower() in {"unknown", "unverified", "n/a"}:
            errors.append(f"row {row_number}: image usage rights must be verified before evaluation")
        if not (row.get("usage_url") or "").strip():
            missing_metadata["usage_url"] += 1
        if not (row.get("collection_date") or "").strip():
            missing_metadata["collection_date"] += 1
        elif not _valid_date((row.get("collection_date") or "").strip()):
            errors.append(f"row {row_number}: collection_date must use YYYY-MM-DD")
        if actual_label not in ACTUAL_LABELS:
            errors.append(f"row {row_number}: invalid or missing actual_label {actual_label!r}")
        if actual_label in {"tomato_leaf", "non_tomato_leaf"} and not species:
            errors.append(f"row {row_number}: species is required for leaf samples")
        if actual_label == "tomato_leaf":
            class_distribution[disease_label or "missing_disease_label"] += 1
            if disease_label not in disease_classes:
                errors.append(f"row {row_number}: tomato leaf disease_label must match configured classes")
        elif disease_label:
            errors.append(f"row {row_number}: disease_label must be blank unless actual_label is tomato_leaf")
        if species:
            species_distribution[species] += 1
        if filename in seen_filenames:
            errors.append(f"row {row_number}: duplicate image_filename {filename!r}")
        seen_filenames.add(filename)
        filename_rows[filename].append(row_number)
        if not filename:
            errors.append(f"row {row_number}: image_filename is required")
            continue

        relative = Path(filename)
        if relative.is_absolute() or ".." in relative.parts:
            errors.append(f"row {row_number}: image_filename must be a safe relative path")
            continue
        path = (images_root / relative).resolve()
        if not _inside(path, images_root):
            errors.append(f"row {row_number}: image_filename escapes the images directory")
            continue
        listed_files.add(path)
        if not path.is_file():
            errors.append(f"row {row_number}: image file does not exist: {filename}")
            continue

        if actual_label == "tomato_leaf":
            if relative.parts[:1] != ("tomato_leaves",):
                errors.append(f"row {row_number}: tomato leaf must be under tomato_leaves/<disease>/")
            elif len(relative.parts) < 3 or relative.parts[1] != disease_label:
                errors.append(f"row {row_number}: tomato leaf folder must match disease_label")
        if actual_label == "non_tomato_leaf" and relative.parts[:1] != ("non_tomato_plant_leaves",):
            errors.append(f"row {row_number}: non-tomato leaf must be under non_tomato_plant_leaves/<species>/")
        if actual_label == "non_leaf" and relative.parts[:1] != ("non_leaf_objects",):
            errors.append(f"row {row_number}: non-leaf object must be under non_leaf_objects/<category>/")
        if actual_label == "uncertain" and relative.parts[:1] != ("uncertain_or_unverified",):
            errors.append(f"row {row_number}: uncertain sample must be under uncertain_or_unverified/")
        image_problem, dimensions = _image_problem(path)
        if image_problem:
            image_checks[image_problem] += 1
            errors.append(f"row {row_number}: {image_problem}: {filename}")
        else:
            image_checks["valid"] += 1
            image_checks[f"format:{path.suffix.lower()}"] += 1
            if dimensions:
                image_checks["total_pixels"] += dimensions[0] * dimensions[1]
        try:
            image_hash = _sha256(path)
            hashes[image_hash].append(filename)
            if image_hash in known_train_val_hashes:
                train_val_overlaps.append(filename)
        except OSError as error:
            errors.append(f"row {row_number}: could not hash image ({type(error).__name__})")

    duplicate_groups = [names for names in hashes.values() if len(names) > 1]
    for group in duplicate_groups:
        errors.append(f"duplicate SHA-256 content: {group}")

    discovered_files: set[Path] = set()
    unsupported_files: list[str] = []
    if images_root.is_dir():
        for path in images_root.rglob("*"):
            if not path.is_file() or path.name == ".gitkeep":
                continue
            resolved = path.resolve()
            if not _inside(resolved, images_root):
                errors.append(f"image tree contains a path escaping its root: {path}")
                continue
            discovered_files.add(resolved)
            if path.suffix.lower() not in SUPPORTED_FORMATS:
                unsupported_files.append(path.relative_to(images_root).as_posix())
    unmanifested = sorted(path.relative_to(images_root).as_posix()
                          for path in discovered_files - listed_files)
    if unmanifested:
        errors.append(f"unmanifested files under images/: {unmanifested}")
    if unsupported_files:
        warnings_list.append(f"unsupported files under images/: {unsupported_files}")
    if missing_metadata:
        warnings_list.append("metadata fields are blank for some rows; see missing_metadata_counts")
    if train_val_overlaps:
        errors.append(f"images duplicate known training/validation content: {sorted(train_val_overlaps)}")
    uncertain_count = counts.get("uncertain", 0)
    if uncertain_count:
        warnings_list.append("uncertain samples are excluded from supervised metric denominators")

    status = "valid" if rows and not errors else ("no_samples" if not rows and not errors else "invalid")
    invalid_rows = {
        int(match.group(1))
        for message in errors
        if (match := re.match(r"row (\d+):", message)) is not None
    }
    for group in duplicate_groups:
        for filename in group:
            invalid_rows.update(filename_rows.get(filename, []))
    if any(message.startswith("manifest is missing columns:") for message in errors):
        invalid_rows.update(range(2, len(rows) + 2))
    return {
        "status": status,
        "root": str(root.relative_to(ROOT)) if _inside(root, ROOT) else "external_root",
        "manifest": "manifest.csv",
        "sample_count": len(rows),
        "invalid_sample_count": len(invalid_rows),
        "blocked_sample_count": len(rows) if status == "invalid" else 0,
        "invalid_file_count": len(unmanifested) + len(unsupported_files),
        "validation_error_count": len(errors),
        "actual_label_counts": dict(sorted(counts.items())),
        "disease_label_counts": dict(sorted(class_distribution.items())),
        "species_counts": dict(sorted(species_distribution.items())),
        "missing_metadata_counts": dict(sorted(missing_metadata.items())),
        "image_checks": dict(sorted(image_checks.items())),
        "unique_sha256_count": len(hashes),
        "duplicate_hash_group_count": len(duplicate_groups),
        "known_train_validation_overlap_count": len(train_val_overlaps),
        "known_hash_manifests_checked": known_manifests_checked,
        "unmanifested_file_count": len(unmanifested),
        "unsupported_file_count": len(unsupported_files),
        "errors": errors,
        "warnings": warnings_list,
        "limits": {
            "formats": sorted(SUPPORTED_FORMATS),
            "max_width": MAX_IMAGE_WIDTH,
            "max_height": MAX_IMAGE_HEIGHT,
            "max_pixels": MAX_IMAGE_PIXELS,
        },
    }


def _valid_date(value: str) -> bool:
    try:
        return date.fromisoformat(value).isoformat() == value
    except ValueError:
        return False


def main() -> int:
    report = validate_external_dataset()
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 1 if report["status"] == "invalid" else 0


if __name__ == "__main__":
    raise SystemExit(main())
