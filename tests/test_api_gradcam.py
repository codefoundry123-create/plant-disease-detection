"""Integration checks for Grad-CAM endpoint branches using validation images."""

from __future__ import annotations

import asyncio
import base64
import csv
from io import BytesIO
from pathlib import Path
import unittest

import torch
from fastapi import Request, UploadFile
from PIL import Image

from src.api.main import app, gradcam
from src.api.service import TomatoCareInferenceService
from src.config import ROOT
from src.tomato_leaf_detector_config import VAL_CSV as DETECTOR_VAL_CSV


def validation_image_paths() -> tuple[Path, Path]:
    with DETECTOR_VAL_CSV.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    tomato_row = next(
        row for row in rows
        if row["source"] == "plantvillage_tomato" and row["label"] == "tomato_leaf"
    )
    airplane_row = next(
        row for row in rows
        if row["source"] == "caltech101"
        and row.get("category") == "airplanes"
        and Path(row["path"]).name == "image_0002.jpg"
    )
    return ROOT / tomato_row["path"], ROOT / airplane_row["path"]


class GradCAMEndpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.service = TomatoCareInferenceService()
        cls.tomato_path, cls.non_tomato_path = validation_image_paths()
        app.state.inference_service = cls.service
        cls.disease_weights_before = {
            name: tensor.detach().clone()
            for name, tensor in cls.service.disease_classifier.state_dict().items()
        }

    @classmethod
    def tearDownClass(cls):
        app.state.inference_service = None

    def call_endpoint(self, image_path: Path):
        request = Request({"type": "http", "app": app})
        upload = UploadFile(
            filename=image_path.name,
            file=BytesIO(image_path.read_bytes()),
        )
        return asyncio.run(gradcam(request, upload))

    def test_tomato_leaf_gets_overlay_and_disease_prediction(self):
        result = self.call_endpoint(self.tomato_path)

        self.assertEqual(result.status, "generated")
        self.assertTrue(result.disease_classification_performed)
        self.assertIsNotNone(result.predicted_class)
        self.assertIsNotNone(result.model_score)
        self.assertGreaterEqual(result.model_score, 0.0)
        self.assertLessEqual(result.model_score, 1.0)
        self.assertIsNotNone(result.overlay_png_base64)

        overlay = Image.open(BytesIO(base64.b64decode(result.overlay_png_base64)))
        self.assertEqual(overlay.format, "PNG")
        self.assertEqual(overlay.size, (result.image_width, result.image_height))
        for name, tensor in self.service.disease_classifier.state_dict().items():
            self.assertTrue(torch.equal(tensor, self.disease_weights_before[name]))
        self.assertTrue(all(parameter.grad is None
                            for parameter in self.service.disease_classifier.parameters()))

    def test_non_tomato_skips_disease_gradcam(self):
        result = self.call_endpoint(self.non_tomato_path)

        self.assertEqual(result.status, "skipped_not_tomato_leaf")
        self.assertEqual(result.tomato_leaf_detection.label, "not_tomato_leaf")
        self.assertFalse(result.disease_classification_performed)
        self.assertIsNone(result.predicted_class)
        self.assertIsNone(result.model_score)
        self.assertIsNone(result.overlay_png_base64)


if __name__ == "__main__":
    unittest.main()
