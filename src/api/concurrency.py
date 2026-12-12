"""Fail-fast admission control for CPU inference requests."""

from __future__ import annotations

import json
import threading


class InferenceAdmission:
    """A thread-safe non-blocking gate; callers never queue for a permit."""

    def __init__(self, limit: int) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("inference concurrency limit must be a positive integer")
        self.limit = limit
        self._semaphore = threading.BoundedSemaphore(limit)

    def try_acquire(self) -> bool:
        return self._semaphore.acquire(blocking=False)

    def release(self) -> None:
        self._semaphore.release()


async def _respond(send, status: int, detail: str) -> None:
    body = json.dumps({"detail": detail}).encode("utf-8")
    await send({
        "type": "http.response.start",
        "status": status,
        "headers": [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode("ascii")),
        ],
    })
    await send({"type": "http.response.body", "body": body})


class InferenceAdmissionMiddleware:
    """Reject excess prediction/Grad-CAM requests before reading their bodies."""

    ROUTES = {"/v1/predict", "/v1/gradcam"}

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if (scope.get("type") != "http" or scope.get("method") != "POST"
                or scope.get("path") not in self.ROUTES):
            await self.app(scope, receive, send)
            return

        application = scope.get("app")
        admission = getattr(getattr(application, "state", None), "inference_admission", None)
        if admission is None:
            await _respond(send, 503, "Models are not ready.")
            return
        if not admission.try_acquire():
            await _respond(send, 503, "Inference capacity is busy. Retry shortly.")
            return
        try:
            await self.app(scope, receive, send)
        finally:
            admission.release()
