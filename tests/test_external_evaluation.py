"""Tests for the separate metadata-only external evaluation runner."""
from __future__ import annotations

import csv
import hashlib
import inspect
from pathlib import Path
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from src.api.schemas import ModelPrediction
from src.evaluate_external import (
    ExternalDatasetInvalidError,
    evaluate_external_dataset,
)
from src import evaluate_external
from src.validate_external_dataset import MANIFEST_FIELDS


class FakeInferenceService:
    """Small production-shaped double; no checkpoint or network is required."""

    def __init__(self):
        self.disease_classes = [
            "Bacterial_spot", "Early_blight", "Late_blight", "Leaf_Mold",
            "Septoria_leaf_spot", "Spider_mites Two-spotted_spider_mite",
            "Target_Spot", "Tomato_Yellow_Leaf_Curl_Virus",
            "Tomato_mosaic_virus", "healthy",
        ]
        self.calibration = {
            "disease_classifier": {"temperature": 1.0, "confidence_threshold": .9}
        }
        self._disease_model_lock = threading.RLock()
        self.disease_classifier = object()
        self.disease_transform = object()

    @staticmethod
    def _disease_for(image):
        red = image.getpixel((0, 0))[0]
        if red == 10:
            return "healthy", .95
        if red == 20:
            return "Late_blight", .95
        if red == 30:
            return "Bacterial_spot", .95
        return "Target_Spot", (.8 if red == 40 else .95)

    def _predict(self, _model, _transform, image, classes, _temperature):
        label, score = self._disease_for(image)
        remaining = [name for name in classes if name != label]
        raw = {name: (score if name == label else (1. - score) / len(remaining))
               for name in classes}
        calibrated = dict(raw)
        return ModelPrediction(label=label, probabilities=raw), calibrated

    def predict(self, image):
        red = image.getpixel((0, 0))[0]
        detector_status = {
            10: "accepted", 20: "accepted", 30: "uncertain", 40: "accepted",
            50: "accepted", 60: "rejected", 70: "accepted",
        }[red]
        detector_label = "tomato_leaf" if detector_status == "accepted" else "not_tomato_leaf"
        detector_probabilities = {"not_tomato_leaf": .1, "tomato_leaf": .9}
        detector_prediction = ModelPrediction(
            label=detector_label, probabilities=detector_probabilities
        )
        disease = None
        calibrated = None
        disease_status = "not_run"
        performed = detector_status == "accepted"
        if performed:
            disease, calibrated = self._predict(
                self.disease_classifier, self.disease_transform, image,
                self.disease_classes, 1.0,
            )
            disease_status = "accepted" if max(calibrated.values()) >= .9 else "uncertain"
        return SimpleNamespace(
            tomato_leaf_detection=detector_prediction,
            tomato_leaf_detection_status=detector_status,
            tomato_leaf_detection_raw_score=.9,
            tomato_leaf_detection_calibrated_score=.9,
            disease_classification=disease,
            disease_classification_calibrated_probabilities=calibrated,
            disease_classification_performed=performed,
            disease_prediction_status=disease_status,
        )


class ExternalEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name) / "dataset"
        (self.root / "images").mkdir(parents=True)
        self.output = Path(self.temp.name) / "evaluation_output"

    def tearDown(self):
        self.temp.cleanup()

    def _row(self, filename, label, disease="", species="", source="field_a"):
        return {
            "image_filename": filename,
            "source": source,
            "source_url": "https://example.org/source",
            "actual_label": label,
            "species": species,
            "disease_label": disease,
            "collection_date": "2026-06-01",
            "license_or_usage": "written permission",
            "usage_url": "https://example.org/terms",
        }

    def _add_image(self, filename, red):
        path = self.root / "images" / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (6, 5), color=(red, 100, 50)).save(path, format="PNG")
        return path

    def _write_rows(self, rows):
        with (self.root / "manifest.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=MANIFEST_FIELDS)
            writer.writeheader()
            writer.writerows(rows)

    def _populate(self):
        rows = []
        records = [
            ("tomato_leaves/healthy/a.png", 10, "tomato_leaf", "healthy", "tomato"),
            ("tomato_leaves/Early_blight/b.png", 20, "tomato_leaf", "Early_blight", "tomato"),
            ("tomato_leaves/Bacterial_spot/c.png", 30, "tomato_leaf", "Bacterial_spot", "tomato"),
            ("tomato_leaves/Target_Spot/d.png", 40, "tomato_leaf", "Target_Spot", "tomato"),
            ("non_tomato_plant_leaves/Apple/e.png", 50, "non_tomato_leaf", "", "Apple"),
            ("non_leaf_objects/chair/f.png", 60, "non_leaf", "", ""),
            ("uncertain_or_unverified/u.png", 70, "uncertain", "", ""),
        ]
        for filename, red, label, disease, species in records:
            self._add_image(filename, red)
            rows.append(self._row(filename, label, disease=disease, species=species))
        self._write_rows(rows)

    def test_empty_manifest_returns_no_samples_and_writes_metadata_report(self):
        self._write_rows([])
        with patch("src.evaluate_external.TomatoCareInferenceService",
                   side_effect=AssertionError("models should not load for an empty set")):
            report = evaluate_external_dataset(self.root, self.output, service=None)
        self.assertEqual(report["status"], "no_samples")
        self.assertEqual(report["dataset"]["manifest_row_count"], 0)
        self.assertTrue((self.output / "external_evaluation.json").is_file())
        self.assertIn("no external images", (self.output / "external_evaluation.txt").read_text().lower())

    def test_runner_does_not_reference_existing_split_manifests(self):
        implementation = inspect.getsource(evaluate_external)
        self.assertNotIn("TEST_CSV", implementation)
        self.assertNotIn("test.csv", implementation.lower())

    def test_invalid_manifest_is_rejected_without_output(self):
        self._write_rows([self._row("missing.png", "bad_label")])
        with self.assertRaises(ExternalDatasetInvalidError) as error:
            evaluate_external_dataset(self.root, self.output, service=FakeInferenceService())
        self.assertEqual(error.exception.validation_report["status"], "invalid")
        self.assertEqual(error.exception.validation_report["blocked_sample_count"], 1)
        self.assertFalse(self.output.exists())

    def test_duplicate_files_are_rejected(self):
        first = "tomato_leaves/healthy/a.png"
        second = "tomato_leaves/healthy/b.png"
        source = self._add_image(first, 10)
        destination = self.root / "images" / second
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(source.read_bytes())
        self._write_rows([
            self._row(first, "tomato_leaf", "healthy", "tomato"),
            self._row(second, "tomato_leaf", "healthy", "tomato"),
        ])
        with self.assertRaises(ExternalDatasetInvalidError) as error:
            evaluate_external_dataset(self.root, self.output, service=FakeInferenceService())
        self.assertEqual(error.exception.validation_report["invalid_sample_count"], 2)
        self.assertFalse(self.output.exists())

    def test_known_training_validation_hash_overlap_is_rejected(self):
        filename = "tomato_leaves/healthy/a.png"
        path = self._add_image(filename, 10)
        self._write_rows([self._row(filename, "tomato_leaf", "healthy", "tomato")])
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        with patch("src.validate_external_dataset._known_train_validation_hashes",
                   return_value=({digest}, ["binary/train.csv", "binary/val.csv",
                                            "disease/train.csv", "disease/val.csv"], [])):
            with self.assertRaises(ExternalDatasetInvalidError) as error:
                evaluate_external_dataset(self.root, self.output, service=FakeInferenceService())
        self.assertEqual(error.exception.validation_report["known_train_validation_overlap_count"], 1)

    def test_detector_decisions_uncertain_truth_and_disease_metrics(self):
        self._populate()
        report = evaluate_external_dataset(
            self.root, self.output, service=FakeInferenceService()
        )
        self.assertEqual(report["status"], "evaluated")
        self.assertEqual(report["detector"]["verified_sample_count"], 6)
        self.assertEqual(report["detector"]["accepted_count"], 4)
        self.assertEqual(report["detector"]["rejected_count"], 1)
        self.assertEqual(report["detector"]["uncertain_decision_count"], 1)
        self.assertEqual(report["detector"]["false_acceptance_count"], 1)
        self.assertEqual(report["dataset"]["uncertain_ground_truth_count"], 1)
        self.assertEqual(report["disease"]["verified_tomato_sample_count"], 4)
        self.assertEqual(report["disease"]["conditional_classifier"]["sample_count"], 4)
        self.assertEqual(report["disease"]["selective_classifier"]["sample_count"], 3)
        self.assertEqual(report["disease"]["selective_classifier"]["correct_count"], 2)
        self.assertEqual(report["disease"]["end_to_end_selective"]["sample_count"], 2)
        self.assertEqual(report["disease"]["end_to_end_selective"]["correct_count"], 1)
        self.assertEqual(report["disease"]["api_disease_not_run_count"], 1)
        self.assertIn("field_a", [row["group"] for row in report["detector"]["breakdown_by_source"]])

    def test_report_outputs_are_metadata_only_and_do_not_overwrite(self):
        self._populate()
        evaluate_external_dataset(self.root, self.output, service=FakeInferenceService())
        expected = {
            "external_evaluation.json", "external_evaluation.txt", "external_predictions.csv",
            "detector_confusion_matrix.csv", "disease_confusion_matrix.csv",
            "disease_selective_confusion_matrix.csv", "disease_per_class_metrics.csv",
            "detector_subgroups.csv",
        }
        self.assertEqual({path.name for path in self.output.iterdir()}, expected)
        prediction_csv = (self.output / "external_predictions.csv").read_text(encoding="utf-8")
        self.assertIn("tomato_leaves/healthy/a.png", prediction_csv)
        self.assertNotIn("PNG", prediction_csv)
        with self.assertRaises(FileExistsError):
            evaluate_external_dataset(self.root, self.output, service=FakeInferenceService())


if __name__ == "__main__":
    unittest.main()
