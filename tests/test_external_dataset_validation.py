"""Read-only integrity validator tests for the external evaluation collection."""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from src.prepare_data import reject_external_evaluation_source
from src.validate_external_dataset import MANIFEST_FIELDS, validate_external_dataset


class ExternalDatasetValidationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.images = self.root / "images"
        self.images.mkdir()
        self.manifest = self.root / "manifest.csv"

    def tearDown(self):
        self.temp.cleanup()

    def write_manifest(self, rows):
        with self.manifest.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=MANIFEST_FIELDS)
            writer.writeheader()
            writer.writerows(rows)

    def row(self, filename="tomato_leaves/healthy/leaf.png", **overrides):
        values = {
            "image_filename": filename,
            "source": "independent_field_collection",
            "source_url": "https://example.org/collection",
            "actual_label": "tomato_leaf",
            "species": "Solanum lycopersicum",
            "disease_label": "healthy",
            "collection_date": "2026-06-01",
            "license_or_usage": "written permission",
            "usage_url": "https://example.org/terms",
        }
        values.update(overrides)
        return values

    def create_image(self, relative_path, size=(8, 6), fmt="PNG"):
        path = self.images / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", size, color="green").save(path, format=fmt)
        return path

    def test_empty_manifest_reports_no_samples_without_error(self):
        self.write_manifest([])
        report = validate_external_dataset(self.root)
        self.assertEqual(report["status"], "no_samples")
        self.assertEqual(report["sample_count"], 0)

    def test_valid_image_and_manifest_are_read_without_modifying_image(self):
        path = self.create_image("tomato_leaves/healthy/leaf.png")
        before = path.read_bytes()
        self.write_manifest([self.row()])
        report = validate_external_dataset(self.root)
        self.assertEqual(report["status"], "valid")
        self.assertEqual(report["image_checks"]["valid"], 1)
        self.assertEqual(path.read_bytes(), before)

    def test_duplicate_hashes_are_reported(self):
        first = "tomato_leaves/healthy/a.png"
        second = "tomato_leaves/healthy/b.png"
        source = self.create_image(first)
        destination = self.images / second
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(source.read_bytes())
        self.write_manifest([self.row(first), self.row(second)])
        report = validate_external_dataset(self.root)
        self.assertEqual(report["duplicate_hash_group_count"], 1)
        self.assertTrue(any("duplicate SHA-256" in item for item in report["errors"]))

    def test_missing_label_and_unsafe_path_are_errors(self):
        self.write_manifest([
            self.row("../outside.png", actual_label=""),
        ])
        report = validate_external_dataset(self.root)
        self.assertEqual(report["status"], "invalid")
        self.assertTrue(any("safe relative path" in item for item in report["errors"]))
        self.assertTrue(any("invalid or missing actual_label" in item for item in report["errors"]))

    def test_image_dimension_limit_is_enforced(self):
        self.create_image("tomato_leaves/healthy/large.png", size=(10, 2))
        self.write_manifest([self.row("tomato_leaves/healthy/large.png")])
        with patch("src.validate_external_dataset.MAX_IMAGE_WIDTH", 8):
            report = validate_external_dataset(self.root)
        self.assertEqual(report["status"], "invalid")
        self.assertTrue(any("dimensions_exceed_limit" in item for item in report["errors"]))

    def test_corrupt_and_unsupported_images_are_rejected(self):
        corrupt = self.images / "tomato_leaves/healthy/corrupt.jpg"
        corrupt.parent.mkdir(parents=True, exist_ok=True)
        corrupt.write_bytes(b"not a JPEG")
        gif_path = self.create_image("non_leaf_objects/toys/object.gif", fmt="GIF")
        self.write_manifest([
            self.row("tomato_leaves/healthy/corrupt.jpg"),
            self.row("non_leaf_objects/toys/object.gif", actual_label="non_leaf",
                     species="", disease_label=""),
        ])
        report = validate_external_dataset(self.root)
        self.assertEqual(report["status"], "invalid")
        self.assertTrue(any("corrupt_or_unreadable" in item for item in report["errors"]))
        self.assertTrue(any("unsupported_extension" in item for item in report["errors"]))
        self.assertTrue(gif_path.is_file())

    def test_missing_source_and_usage_metadata_are_reported(self):
        self.create_image("tomato_leaves/healthy/leaf.png")
        row = self.row(source="", source_url="", license_or_usage="")
        self.write_manifest([row])
        report = validate_external_dataset(self.root)
        self.assertEqual(report["missing_metadata_counts"]["source"], 1)
        self.assertEqual(report["missing_metadata_counts"]["source_url"], 1)
        self.assertEqual(report["missing_metadata_counts"]["license_or_usage"], 1)
        self.assertEqual(report["status"], "invalid")

    def test_known_training_validation_hash_overlap_is_rejected(self):
        path = self.create_image("tomato_leaves/healthy/leaf.png")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        self.write_manifest([self.row()])
        with patch("src.validate_external_dataset._known_train_validation_hashes",
                   return_value=({digest}, ["binary/train.csv", "binary/val.csv",
                                            "disease/train.csv", "disease/val.csv"], [])):
            report = validate_external_dataset(self.root)
        self.assertEqual(report["known_train_validation_overlap_count"], 1)
        self.assertTrue(any("duplicate known training/validation" in item
                            for item in report["errors"]))

    def test_disease_preparation_rejects_external_collection_paths(self):
        with self.assertRaisesRegex(ValueError, "cannot be used"):
            reject_external_evaluation_source(
                Path("data/external/tomatocare_eval/images/tomato_leaves")
            )
        reject_external_evaluation_source(Path("data/raw/PlantVillage-Dataset/raw/color"))


if __name__ == "__main__":
    unittest.main()
