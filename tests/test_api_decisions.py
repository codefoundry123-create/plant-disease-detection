"""Unit coverage for calibrated API decisions and fail-closed readiness."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from io import BytesIO
import unittest
import threading
from unittest.mock import patch

import numpy as np
import torch
from fastapi import HTTPException, Request, UploadFile
from PIL import Image

from src.api import main
from src.api.schemas import ModelPrediction
from src.api.service import (TomatoCareInferenceService, detector_decision,
                             disease_decision)


class CalibrationDecisionTests(unittest.TestCase):
    def test_detector_boundaries(self):
        self.assertEqual(detector_decision(.649999, .65, .75), "rejected")
        self.assertEqual(detector_decision(.65, .65, .75), "uncertain")
        self.assertEqual(detector_decision(.749999, .65, .75), "uncertain")
        self.assertEqual(detector_decision(.75, .65, .75), "accepted")

    def test_disease_boundary(self):
        threshold = .9240763243
        self.assertEqual(disease_decision(threshold - 1e-8, threshold), "uncertain")
        self.assertEqual(disease_decision(threshold, threshold), "accepted")

    def _service(self):
        service = object.__new__(TomatoCareInferenceService)
        service.calibration = {
            "binary_detector": {"temperature": 1., "reject_below": .65,
                                "accept_at_or_above": .75},
            "disease_classifier": {"temperature": 1., "confidence_threshold": .8},
        }
        service.detector_classes = ["not_tomato_leaf", "tomato_leaf"]
        service.disease_classes = ["disease_a", "disease_b"]
        service.detector = torch.nn.Identity()
        service.disease_classifier = torch.nn.Identity()
        service._disease_model_lock = threading.RLock()
        service.detector_transform = lambda image: torch.zeros((3, 2, 2))
        service.disease_transform = lambda image: torch.zeros((3, 2, 2))
        return service

    def test_uncertain_detector_skips_disease(self):
        service = self._service()
        prediction = ModelPrediction(label="tomato_leaf", probabilities={
            "not_tomato_leaf": .3, "tomato_leaf": .7,
        })
        with patch.object(service, "_predict", return_value=(prediction, {
            "not_tomato_leaf": .3, "tomato_leaf": .7,
        })) as infer:
            result = service.predict(Image.new("RGB", (4, 4)))
        self.assertEqual(result.tomato_leaf_detection_status, "uncertain")
        self.assertEqual(result.disease_classification_status, "skipped_uncertain_tomato_leaf")
        self.assertFalse(result.disease_classification_performed)
        self.assertEqual(infer.call_count, 1)

    def test_uncertain_disease_retains_tentative_class_and_raw_scores(self):
        service = self._service()
        detector_prediction = ModelPrediction(label="tomato_leaf", probabilities={
            "not_tomato_leaf": .01, "tomato_leaf": .99,
        })
        disease_prediction = ModelPrediction(label="disease_a", probabilities={
            "disease_a": .79, "disease_b": .21,
        })
        with patch.object(service, "_predict", side_effect=[
            (detector_prediction, {"not_tomato_leaf": .01, "tomato_leaf": .99}),
            (disease_prediction, {"disease_a": .79, "disease_b": .21}),
        ]):
            result = service.predict(Image.new("RGB", (4, 4)))
        self.assertEqual(result.disease_prediction_status, "uncertain")
        self.assertTrue(result.disease_prediction_is_tentative)
        self.assertEqual(result.disease_classification.label, "disease_a")
        self.assertEqual(result.disease_classification_raw_score, .79)
        self.assertEqual(result.disease_classification_calibrated_score, .79)

    def test_accepted_disease_is_not_marked_tentative(self):
        service = self._service()
        detector_prediction = ModelPrediction(label="tomato_leaf", probabilities={
            "not_tomato_leaf": .01, "tomato_leaf": .99,
        })
        disease_prediction = ModelPrediction(label="disease_a", probabilities={
            "disease_a": .9, "disease_b": .1,
        })
        with patch.object(service, "_predict", side_effect=[
            (detector_prediction, {"not_tomato_leaf": .01, "tomato_leaf": .99}),
            (disease_prediction, {"disease_a": .9, "disease_b": .1}),
        ]):
            result = service.predict(Image.new("RGB", (4, 4)))
        self.assertEqual(result.disease_prediction_status, "accepted")
        self.assertFalse(result.disease_prediction_is_tentative)
        self.assertTrue(result.disease_classification_performed)

    def test_uncertain_detector_skips_gradcam(self):
        service = self._service()
        prediction = ModelPrediction(label="tomato_leaf", probabilities={
            "not_tomato_leaf": .3, "tomato_leaf": .7,
        })
        with patch.object(service, "_predict", return_value=(prediction, {
            "not_tomato_leaf": .3, "tomato_leaf": .7,
        })), patch("src.api.service.generate_gradcam") as cam:
            result = service.explain(Image.new("RGB", (4, 4)))
        self.assertEqual(result.status, "skipped_uncertain_tomato_leaf")
        self.assertIsNone(result.overlay_png_base64)
        cam.assert_not_called()

    def test_accepted_detector_gradcam_marks_uncertain_disease_tentative(self):
        service = self._service()
        prediction = ModelPrediction(label="tomato_leaf", probabilities={
            "not_tomato_leaf": .01, "tomato_leaf": .99,
        })
        logits = torch.tensor([[.79, .21]])
        with patch.object(service, "_predict", return_value=(prediction, {
            "not_tomato_leaf": .01, "tomato_leaf": .99,
        })), patch("src.api.service.generate_gradcam", return_value=(logits, np.zeros((4, 4)), 0)):
            with patch("src.api.service.make_overlay_png_base64", return_value="overlay"):
                result = service.explain(Image.new("RGB", (4, 4)))
        self.assertEqual(result.status, "generated")
        self.assertEqual(result.disease_prediction_status, "uncertain")
        self.assertEqual(result.visualization_interpretation, "tentative_prediction")
        self.assertEqual(result.predicted_class, "disease_a")

    def test_lifespan_keeps_health_available_when_service_fails(self):
        app = main.app
        valid_image = BytesIO()
        Image.new("RGB", (2, 2), color="red").save(valid_image, format="PNG")
        image_bytes = valid_image.getvalue()

        async def exercise():
            with patch.object(main, "TomatoCareInferenceService", side_effect=ValueError("bad config")):
                async with main.lifespan(app):
                    request = Request({"type": "http", "app": app})
                    result = main.health(request)
                    self.assertEqual(result.status, "not_ready")
                    self.assertFalse(result.models_loaded)
                    upload = UploadFile(filename="x.png", file=BytesIO(image_bytes))
                    with self.assertRaises(HTTPException) as error:
                        await main.predict(request, upload)
                    self.assertEqual(error.exception.status_code, 503)
                    upload = UploadFile(filename="x.png", file=BytesIO(image_bytes))
                    with self.assertRaises(HTTPException) as error:
                        await main.gradcam(request, upload)
                    self.assertEqual(error.exception.status_code, 503)

        asyncio.run(exercise())


if __name__ == "__main__":
    unittest.main()
