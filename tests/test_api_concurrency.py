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


class AdmissionMiddlewareTests(unittest.TestCase):
    def test_admission_middleware_runs_before_upload_body_middleware(self):
        middleware_order = [item.cls for item in main.app.user_middleware]
        self.assertIs(middleware_order[0], InferenceAdmissionMiddleware)
        self.assertIs(middleware_order[1], RequestBodySizeLimitMiddleware)

    def run_two_requests(self, path):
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

        async def call():
            events = []
            async def send(event):
                events.append(event)
            await middleware(scope, receive, send)
            status = next(e["status"] for e in events if e["type"] == "http.response.start")
            body = b"".join(e.get("body", b"") for e in events
                            if e["type"] == "http.response.body")
            return status, body

        async def exercise():
            first = asyncio.create_task(call())
            await started.wait()
            second = await call()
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
