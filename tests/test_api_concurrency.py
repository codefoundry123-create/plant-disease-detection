"""Concurrency admission, worker offload, and Grad-CAM hook-safety tests."""
from __future__ import annotations

import asyncio
from io import BytesIO
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from fastapi import Request, UploadFile
from PIL import Image

from src.api import main
from src.api.concurrency import InferenceAdmission, InferenceAdmissionMiddleware
from src.api.schemas import ModelPrediction
from src.api.service import TomatoCareInferenceService
from src.api.upload_security import RequestBodySizeLimitMiddleware
from src.api.gradcam import generate_gradcam


class AdmissionMiddlewareTests(unittest.TestCase):
    def test_admission_middleware_runs_before_upload_body_middleware(self):
        middleware_order = [item.cls for item in main.app.user_middleware]
        self.assertIs(middleware_order[0], InferenceAdmissionMiddleware)
        self.assertIs(middleware_order[1], RequestBodySizeLimitMiddleware)

    def run_two_requests(self, path, second_path=None):
        admission = InferenceAdmission(1)
        started = asyncio.Event()
        release = asyncio.Event()
        active = 0
        maximum_active = 0
        downstream_count = 0
        lock = threading.Lock()

        async def downstream(scope, receive, send):
            nonlocal active, maximum_active, downstream_count
            with lock:
                active += 1
                downstream_count += 1
                maximum_active = max(maximum_active, active)
            started.set()
            await release.wait()
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"ok"})
            with lock:
                active -= 1

        middleware = InferenceAdmissionMiddleware(downstream)
        scope = {"type": "http", "method": "POST", "path": path,
                 "app": SimpleNamespace(state=SimpleNamespace(
                     inference_admission=admission, inference_service=object()
                 ))}
        consumed = {"count": 0}

        async def receive():
            consumed["count"] += 1
            return {"type": "http.request", "body": b"ignored", "more_body": False}

        async def call(request_path=path):
            events = []
            async def send(event):
                events.append(event)
            request_scope = dict(scope, path=request_path)
            await middleware(request_scope, receive, send)
            status = next(e["status"] for e in events if e["type"] == "http.response.start")
            body = b"".join(e.get("body", b"") for e in events
                            if e["type"] == "http.response.body")
            return status, body

        async def exercise():
            first = asyncio.create_task(call())
            await started.wait()
            second = await call(second_path or path)
            self.assertEqual(second[0], 503)
            self.assertIn(b"Inference capacity is busy", second[1])
            self.assertEqual(consumed["count"], 0, "rejected request body must remain unread")
            release.set()
            first_result = await first
            self.assertEqual(first_result[0], 200)

        asyncio.run(exercise())
        self.assertEqual(downstream_count, 1)
        self.assertEqual(maximum_active, 1)
        self.assertTrue(admission.try_acquire(), "permit must be released after response")
        admission.release()

    def test_simultaneous_prediction_requests_are_bounded(self):
        self.run_two_requests("/v1/predict")

    def test_simultaneous_gradcam_requests_are_bounded(self):
        self.run_two_requests("/v1/gradcam")

    def test_prediction_and_gradcam_share_the_same_admission_capacity(self):
        self.run_two_requests("/v1/predict", "/v1/gradcam")

    def test_cancelled_request_releases_admission_permit(self):
        admission = InferenceAdmission(1)
        started = asyncio.Event()

        async def blocked_app(scope, receive, send):
            started.set()
            await asyncio.Event().wait()

        middleware = InferenceAdmissionMiddleware(blocked_app)
        scope = {"type": "http", "method": "POST", "path": "/v1/predict",
                 "app": SimpleNamespace(state=SimpleNamespace(
                     inference_admission=admission, inference_service=object()
                 ))}

        async def exercise():
            task = asyncio.create_task(middleware(scope, _empty_receive, _ignore_send))
            await started.wait()
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task

        async def _empty_receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        async def _ignore_send(event):
            return None

        asyncio.run(exercise())
        self.assertTrue(admission.try_acquire())
        admission.release()

    def test_permit_is_released_after_inference_exception(self):
        admission = InferenceAdmission(1)

        async def failing_app(scope, receive, send):
            raise RuntimeError("inference failed")

        middleware = InferenceAdmissionMiddleware(failing_app)
        scope = {"type": "http", "method": "POST", "path": "/v1/predict",
                 "app": SimpleNamespace(state=SimpleNamespace(
                     inference_admission=admission, inference_service=object()
                 ))}

        async def exercise():
            with self.assertRaisesRegex(RuntimeError, "inference failed"):
                await middleware(scope, _empty_receive, _ignore_send)

        async def _empty_receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        async def _ignore_send(event):
            return None

        asyncio.run(exercise())
        self.assertTrue(admission.try_acquire())
        admission.release()

    def test_configurable_concurrency_value_is_bounded_and_validated(self):
        with patch.dict("os.environ", {main.INFERENCE_CONCURRENCY_ENV: "2"}):
            self.assertEqual(main._configured_inference_limit(), 2)
        for value in ("0", "3", "bad"):
            with self.subTest(value=value), patch.dict(
                "os.environ", {main.INFERENCE_CONCURRENCY_ENV: value}
            ):
                with self.assertRaises(ValueError):
                    main._configured_inference_limit()


class WorkerExecutionAndHookTests(unittest.TestCase):
    def _gradcam_model(self, fail=False):
        class TinyConvClassifier(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.features = torch.nn.Sequential(torch.nn.Conv2d(3, 2, 1))
                self.classifier = torch.nn.Linear(2, 2)
                with torch.no_grad():
                    self.features[0].weight.zero_()
                    self.features[0].weight[0, 0, 0, 0] = 1
                    self.features[0].weight[1, 1, 0, 0] = 1
                    self.classifier.weight.copy_(torch.tensor([[1., -1.], [-1., 1.]]))
                    self.classifier.bias.zero_()
                self.fail = fail

            def forward(self, tensor):
                features = self.features(tensor)
                if self.fail:
                    raise RuntimeError("synthetic forward failure")
                return self.classifier(torch.nn.functional.adaptive_avg_pool2d(
                    features, (1, 1)).flatten(1))

        return TinyConvClassifier()

    def test_gradcam_hooks_are_removed_after_success_and_forward_failure(self):
        for fail in (False, True):
            with self.subTest(fail=fail):
                model = self._gradcam_model(fail=fail)
                outputs = []
                capture = model.features[-1].register_forward_hook(
                    lambda _module, _inputs, output: outputs.append(output)
                )
                try:
                    if fail:
                        with self.assertRaisesRegex(RuntimeError, "synthetic forward failure"):
                            generate_gradcam(model, torch.ones(1, 3, 4, 4), None, (4, 4))
                    else:
                        logits, heatmap, _ = generate_gradcam(
                            model, torch.ones(1, 3, 4, 4), None, (4, 4)
                        )
                        self.assertEqual(tuple(logits.shape), (1, 2))
                        self.assertEqual(heatmap.shape, (4, 4))
                finally:
                    capture.remove()
                self.assertEqual(len(model.features[-1]._forward_hooks), 0)
                self.assertTrue(outputs)
                for activation in outputs:
                    self.assertFalse(activation._backward_hooks)

    def test_concurrent_gradcam_has_no_cross_request_activation_leakage(self):
        torch.manual_seed(11)
        service = object.__new__(TomatoCareInferenceService)
        service._disease_model_lock = threading.RLock()
        service.calibration = {
            "binary_detector": {"temperature": 1., "reject_below": .65,
                                "accept_at_or_above": .75},
            "disease_classifier": {"temperature": 1., "confidence_threshold": .5},
        }
        service.detector_classes = ["not_tomato_leaf", "tomato_leaf"]
        service.disease_classes = ["disease_a", "disease_b"]
        service.detector = torch.nn.Identity()
        service.detector_transform = lambda _image: torch.zeros((3, 2, 2))
        service.disease_transform = lambda image: torch.tensor(
            np.asarray(image, dtype=np.float32).copy() / 255.
        ).permute(2, 0, 1)
        service.disease_classifier = self._gradcam_model()
        accepted_detection = ModelPrediction(label="tomato_leaf", probabilities={
            "not_tomato_leaf": .01, "tomato_leaf": .99,
        })
        images = [Image.new("RGB", (8, 8), color=(255, 0, 0)),
                  Image.new("RGB", (8, 8), color=(0, 255, 0))]
        with patch.object(service, "_predict", return_value=(accepted_detection, {
            "not_tomato_leaf": .01, "tomato_leaf": .99,
        })):
            expected = [service.explain(image) for image in images]
            with ThreadPoolExecutor(max_workers=2) as pool:
                actual = list(pool.map(service.explain, images))
        self.assertEqual([item.predicted_class for item in actual],
                         [item.predicted_class for item in expected])
        self.assertEqual([item.model_score for item in actual],
                         [item.model_score for item in expected])
        self.assertNotEqual(expected[0].predicted_class, expected[1].predicted_class)
        self.assertEqual(len(service.disease_classifier.features[-1]._forward_hooks), 0)

    def test_prediction_and_gradcam_can_run_together_without_hook_interference(self):
        service = object.__new__(TomatoCareInferenceService)
        service._disease_model_lock = threading.RLock()
        service.calibration = {
            "binary_detector": {"temperature": 1., "reject_below": .65,
                                "accept_at_or_above": .75},
            "disease_classifier": {"temperature": 1., "confidence_threshold": .5},
        }
        service.detector_classes = ["not_tomato_leaf", "tomato_leaf"]
        service.disease_classes = ["disease_a", "disease_b"]

        class FixedDetector(torch.nn.Module):
            def forward(self, tensor):
                return tensor.new_tensor([[0., 2.]])

        service.detector = FixedDetector()
        service.detector_transform = lambda _image: torch.zeros((3, 2, 2))
        service.disease_transform = lambda image: torch.tensor(
            np.asarray(image, dtype=np.float32).copy() / 255.
        ).permute(2, 0, 1)
        service.disease_classifier = self._gradcam_model()
        image = Image.new("RGB", (8, 8), color=(255, 0, 0))
        with ThreadPoolExecutor(max_workers=2) as pool:
            prediction_future = pool.submit(service.predict, image)
            gradcam_future = pool.submit(service.explain, image)
            prediction = prediction_future.result()
            explanation = gradcam_future.result()
        self.assertTrue(prediction.disease_classification_performed)
        self.assertEqual(prediction.disease_classification.label, explanation.predicted_class)
        self.assertEqual(explanation.status, "generated")
        self.assertEqual(len(service.disease_classifier.features[-1]._forward_hooks), 0)

    def test_endpoint_offloads_sync_inference_from_event_loop(self):
        started = threading.Event()
        release = threading.Event()
        class SlowService:
            def predict(self, image):
                started.set()
                if not release.wait(2):
                    raise TimeoutError("test did not release inference")
                return "finished"

        app = main.app
        original_service = getattr(app.state, "inference_service", None)
        app.state.inference_service = SlowService()
        image_bytes = BytesIO()
        Image.new("RGB", (2, 2)).save(image_bytes, format="PNG")

        async def exercise():
            request = Request({"type": "http", "app": app})
            task = asyncio.create_task(main.predict(
                request, UploadFile(filename="sample.png", file=BytesIO(image_bytes.getvalue()))
            ))
            await asyncio.wait_for(asyncio.to_thread(started.wait), timeout=1)
            # If inference is running in the event-loop thread this coroutine cannot run.
            await asyncio.sleep(.01)
            release.set()
            return await task

        try:
            self.assertEqual(asyncio.run(exercise()), "finished")
        finally:
            release.set()
            app.state.inference_service = original_service

    def test_gradcam_hook_installation_is_serialized(self):
        service = object.__new__(TomatoCareInferenceService)
        service._disease_model_lock = threading.RLock()
        service.calibration = {
            "binary_detector": {"temperature": 1., "reject_below": .65,
                                "accept_at_or_above": .75},
            "disease_classifier": {"temperature": 1., "confidence_threshold": .5},
        }
        service.detector_classes = ["not_tomato_leaf", "tomato_leaf"]
        service.disease_classes = ["disease_a", "disease_b"]
        service.detector = torch.nn.Identity()
        service.disease_classifier = torch.nn.Identity()
        service.detector_transform = lambda image: torch.zeros((3, 2, 2))
        service.disease_transform = lambda image: torch.zeros((3, 2, 2))
        prediction = ModelPrediction(label="tomato_leaf", probabilities={
            "not_tomato_leaf": .01, "tomato_leaf": .99,
        })
        active = 0
        maximum_active = 0
        counter_lock = threading.Lock()

        def fake_gradcam(*args, **kwargs):
            nonlocal active, maximum_active
            with counter_lock:
                active += 1
                maximum_active = max(maximum_active, active)
            time.sleep(.03)
            with counter_lock:
                active -= 1
            return torch.tensor([[.9, .1]]), np.zeros((4, 4)), 0

        with patch.object(service, "_predict", return_value=(prediction, {
            "not_tomato_leaf": .01, "tomato_leaf": .99,
        })), patch("src.api.service.generate_gradcam", side_effect=fake_gradcam), patch(
            "src.api.service.make_overlay_png_base64", return_value="overlay"
        ):
            with ThreadPoolExecutor(max_workers=2) as pool:
                results = list(pool.map(
                    lambda _: service.explain(Image.new("RGB", (4, 4))), range(2)
                ))
        self.assertEqual(maximum_active, 1)
        self.assertTrue(all(result.overlay_png_base64 == "overlay" for result in results))


if __name__ == "__main__":
    unittest.main()
