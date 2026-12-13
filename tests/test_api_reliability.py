"""ASGI-level tests for readiness and sanitized API errors."""
from __future__ import annotations

import asyncio
import json
from io import BytesIO
import unittest
from unittest.mock import patch

from fastapi import HTTPException, Request, UploadFile
from PIL import Image

from src.api import main
from src.api.concurrency import InferenceAdmission
from src.api.schemas import GradCAMResponse, ModelPrediction, PredictResponse
from src.api.service import TomatoCareInferenceService


def png_bytes():
    stream = BytesIO()
    Image.new("RGB", (3, 2), color="green").save(stream, format="PNG")
    return stream.getvalue()


def multipart_body(field_name="file", file_bytes=None):
    boundary = "reliability-test-boundary"
    if file_bytes is None:
        body = (
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{field_name}\"\r\n\r\n"
            "value\r\n"
            f"--{boundary}--\r\n"
        ).encode()
    else:
        body = (
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{field_name}\"; filename=\"image.png\"\r\n"
            "Content-Type: image/png\r\n\r\n"
        ).encode() + file_bytes + f"\r\n--{boundary}--\r\n".encode()
    return boundary, body


async def asgi_request(path, method="POST", content_type=None, body=b""):
    events = []
    receive_count = 0
    headers = []
    if content_type is not None:
        headers.append((b"content-type", content_type.encode("ascii")))
    if body:
        headers.append((b"content-length", str(len(body)).encode("ascii")))

    async def receive():
        nonlocal receive_count
        receive_count += 1
        if receive_count == 1:
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(event):
        events.append(event)

    scope = {
        "type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1", "method": method, "scheme": "http",
        "path": path, "raw_path": path.encode(), "query_string": b"",
        "root_path": "", "headers": headers, "client": ("127.0.0.1", 1),
        "server": ("127.0.0.1", 80),
    }
    try:
        await main.app(scope, receive, send)
    except Exception:
        # Starlette ServerErrorMiddleware sends the custom 500 response and
        # then re-raises so the ASGI server can log the original failure.
        if not any(item["type"] == "http.response.start" for item in events):
            raise
    status = next(item["status"] for item in events if item["type"] == "http.response.start")
    payload = b"".join(item.get("body", b"") for item in events
                       if item["type"] == "http.response.body")
    return status, json.loads(payload), receive_count


class ApiReliabilityTests(unittest.TestCase):
    def setUp(self):
        self.app = main.app
        self.old_service = getattr(self.app.state, "inference_service", None)
        self.old_admission = getattr(self.app.state, "inference_admission", None)
        self.app.state.inference_admission = InferenceAdmission(1)
        self.app.state.inference_service = object()

    def tearDown(self):
        self.app.state.inference_service = self.old_service
        self.app.state.inference_admission = self.old_admission

    def request(self, path, method="POST", content_type=None, body=b""):
        return asyncio.run(asgi_request(path, method, content_type, body))

    def test_not_ready_rejected_before_body_is_read_or_image_decoded(self):
        self.app.state.inference_service = None
        # Middleware should reject before the upload middleware asks for a body.
        status, payload, receive_count = self.request(
            "/v1/predict", content_type="multipart/form-data; boundary=x", body=b"ignored"
        )
        self.assertEqual(status, 503)
        self.assertEqual(payload["error"]["code"], "service_not_ready")
        self.assertEqual(receive_count, 0)

        request = Request({"type": "http", "app": self.app})
        upload = UploadFile(filename="ignored.png", file=BytesIO(b"bad"))
        with patch("src.api.main._read_image", side_effect=AssertionError("must not decode")):
            with self.assertRaises(HTTPException) as error:
                asyncio.run(main.predict(request, upload))
        self.assertEqual(error.exception.status_code, 503)

    def test_health_remains_available_when_not_ready(self):
        self.app.state.inference_service = None
        status, payload, _ = self.request("/health", method="GET")
        self.assertEqual(status, 200)
        self.assertEqual(payload["status"], "not_ready")

        status, payload, _ = self.request("/ready", method="GET")
        self.assertEqual(status, 503)
        self.assertEqual(payload["error"]["code"], "service_not_ready")

    def test_health_reports_ready_service(self):
        status, payload, _ = self.request("/health", method="GET")
        self.assertEqual(status, 200)
        expected = {
            "status": "ok", "models_loaded": True,
            "loaded_models": ["tomato_leaf_detector", "disease_classifier"],
        }
        self.assertEqual(payload, expected)

        status, payload, _ = self.request("/ready", method="GET")
        self.assertEqual(status, 200)
        self.assertEqual(payload, expected)

    def test_successful_prediction_and_gradcam_keep_response_contracts(self):
        detection = ModelPrediction(label="tomato_leaf", probabilities={
            "not_tomato_leaf": .1, "tomato_leaf": .9,
        })
        disease = ModelPrediction(label="healthy", probabilities={"healthy": .8, "spot": .2})
        prediction = PredictResponse(
            tomato_leaf_detection=detection,
            disease_classification_status="performed",
            disease_classification_performed=True,
            disease_classification=disease,
            tomato_leaf_detection_status="accepted",
            tomato_leaf_detection_reason_code="detector_score_meets_acceptance_boundary",
            tomato_leaf_detection_message="Tomato leaf detected.",
            tomato_leaf_detection_raw_score=.9,
            tomato_leaf_detection_calibrated_probabilities={
                "not_tomato_leaf": .08, "tomato_leaf": .92,
            },
            tomato_leaf_detection_calibrated_score=.92,
            disease_prediction_status="accepted",
            disease_classification_reason_code="disease_score_meets_confidence_threshold",
            disease_classification_message="Disease prediction meets the configured confidence threshold.",
            disease_classification_raw_score=.8,
            disease_classification_calibrated_probabilities={"healthy": .85, "spot": .15},
            disease_classification_calibrated_score=.85,
            disease_classification_confidence_threshold=.8,
            disease_prediction_is_tentative=False,
        )
        gradcam = GradCAMResponse(
            status="generated", tomato_leaf_detection=detection,
            disease_classification_performed=True, predicted_class="healthy",
            model_score=.8, image_width=3, image_height=2,
            overlay_png_base64="cG5n", tomato_leaf_detection_status="accepted",
            tomato_leaf_detection_reason_code="detector_score_meets_acceptance_boundary",
            tomato_leaf_detection_message="Tomato leaf detected.",
            tomato_leaf_detection_raw_score=.9,
            tomato_leaf_detection_calibrated_probabilities={
                "not_tomato_leaf": .08, "tomato_leaf": .92,
            },
            tomato_leaf_detection_calibrated_score=.92,
            disease_prediction_status="accepted",
            disease_classification_reason_code="disease_score_meets_confidence_threshold",
            disease_classification_message="Grad-CAM explains the disease prediction.",
            disease_classification_raw_probabilities={"healthy": .8, "spot": .2},
            disease_classification_calibrated_probabilities={"healthy": .85, "spot": .15},
            calibrated_model_score=.85, disease_classification_confidence_threshold=.8,
            disease_prediction_is_tentative=False,
            visualization_interpretation="confirmed_prediction",
        )
        class Service:
            def predict(self, _image):
                return prediction
            def explain(self, _image):
                return gradcam
        self.app.state.inference_service = Service()
        boundary, body = multipart_body(file_bytes=png_bytes())
        content_type = f"multipart/form-data; boundary={boundary}"

        status, payload, _ = self.request("/v1/predict", "POST", content_type, body)
        self.assertEqual(status, 200)
        self.assertEqual(payload["tomato_leaf_detection"], {
            "label": "tomato_leaf", "probabilities": {
                "not_tomato_leaf": .1, "tomato_leaf": .9,
            },
        })
        self.assertEqual(payload["tomato_leaf_detection_raw_score"], .9)
        self.assertEqual(payload["tomato_leaf_detection_calibrated_score"], .92)
        self.assertEqual(payload["disease_classification"]["label"], "healthy")
        self.assertEqual(payload["disease_classification_raw_score"], .8)
        self.assertEqual(payload["disease_classification_calibrated_score"], .85)
        self.assertFalse(payload["disease_prediction_is_tentative"])

        status, payload, _ = self.request("/v1/gradcam", "POST", content_type, body)
        self.assertEqual(status, 200)
        self.assertEqual(payload["status"], "generated")
        self.assertEqual(payload["visualization_interpretation"], "confirmed_prediction")
        self.assertEqual(payload["model_score"], .8)
        self.assertEqual(payload["calibrated_model_score"], .85)
        self.assertEqual(payload["overlay_png_base64"], "cG5n")

    def test_unexpected_prediction_exception_is_sanitized(self):
        class FailingService:
            def predict(self, _image):
                raise RuntimeError("D:\\private\\model-path\\weights.pth")

        self.app.state.inference_service = FailingService()
        boundary, body = multipart_body(file_bytes=png_bytes())
        status, payload, _ = self.request(
            "/v1/predict", content_type=f"multipart/form-data; boundary={boundary}", body=body
        )
        self.assertEqual(status, 500)
        self.assertEqual(payload, {"error": {
            "code": "internal_error", "message": "An unexpected server error occurred."
        }})
        self.assertNotIn("weights.pth", json.dumps(payload))

    def test_unexpected_gradcam_exception_is_sanitized(self):
        class FailingService:
            def explain(self, _image):
                raise RuntimeError("internal gradcam details")

        self.app.state.inference_service = FailingService()
        boundary, body = multipart_body(file_bytes=png_bytes())
        status, payload, _ = self.request(
            "/v1/gradcam", content_type=f"multipart/form-data; boundary={boundary}", body=body
        )
        self.assertEqual(status, 500)
        self.assertEqual(payload["error"]["code"], "internal_error")
        self.assertNotIn("internal gradcam details", json.dumps(payload))

    def test_malformed_multipart_is_sanitized_400(self):
        status, payload, _ = self.request(
            "/v1/predict", content_type="multipart/form-data; boundary=broken",
            body=b"not a multipart body",
        )
        self.assertEqual(status, 400)
        self.assertEqual(set(payload), {"error"})
        self.assertIn("code", payload["error"])
        self.assertIn("message", payload["error"])

    def test_missing_file_field_is_sanitized_422(self):
        boundary, body = multipart_body(field_name="other", file_bytes=None)
        status, payload, _ = self.request(
            "/v1/predict", content_type=f"multipart/form-data; boundary={boundary}", body=body
        )
        self.assertEqual(status, 422)
        self.assertEqual(payload, {"error": {
            "code": "validation_error", "message": "Request validation failed."
        }})

    def test_wrong_content_type_is_sanitized_validation_error(self):
        status, payload, _ = self.request(
            "/v1/predict", content_type="application/json", body=b"{}"
        )
        self.assertIn(status, (400, 422))
        self.assertEqual(set(payload), {"error"})
        self.assertNotIn("detail", payload)

    def test_unsupported_method_has_standard_error_shape(self):
        status, payload, _ = self.request("/v1/predict", method="GET")
        self.assertEqual(status, 405)
        self.assertEqual(payload["error"]["code"], "method_not_allowed")

    def test_unsupported_image_format_keeps_415_status_and_standard_shape(self):
        from tests.test_api_upload_security import encoded_image
        boundary, body = multipart_body(file_bytes=encoded_image("GIF"))
        self.app.state.inference_service = object()
        status, payload, _ = self.request(
            "/v1/predict", content_type=f"multipart/form-data; boundary={boundary}", body=body
        )
        self.assertEqual(status, 415)
        self.assertEqual(payload["error"]["code"], "unsupported_image_format")

    def test_unexpected_startup_failure_leaves_readiness_available(self):
        async def exercise():
            with patch.object(main, "TomatoCareInferenceService", side_effect=TypeError("bad startup")):
                async with main.lifespan(self.app):
                    self.assertIsNone(self.app.state.inference_service)
                    self.assertIsNone(self.app.state.inference_admission)
                    self.assertEqual(main.health(Request({"type": "http", "app": self.app})).status,
                                     "not_ready")
        asyncio.run(exercise())


if __name__ == "__main__":
    unittest.main()
