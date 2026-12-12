"""Early, bounded request-body validation for image upload routes."""

from __future__ import annotations

import json


UPLOAD_ROUTES = {"/v1/predict", "/v1/gradcam"}


async def _respond(send, status: int, code: str, message: str) -> None:
    body = json.dumps({"error": {"code": code, "message": message}}).encode("utf-8")
    await send({
        "type": "http.response.start",
        "status": status,
        "headers": [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode("ascii")),
        ],
    })
    await send({"type": "http.response.body", "body": body})


class RequestBodySizeLimitMiddleware:
    """Reject oversized image requests before FastAPI parses multipart data.

    A bounded in-memory buffer is replayed to the app only after the complete
    request body is known to fit. Thus an absent or understated Content-Length
    cannot bypass the limit, and rejected uploads never create multipart temp
    files. The bound includes room for multipart headers and framing.
    """

    def __init__(self, app, max_body_bytes: int) -> None:
        if max_body_bytes < 1:
            raise ValueError("max_body_bytes must be positive")
        self.app = app
        self.max_body_bytes = max_body_bytes

    async def __call__(self, scope, receive, send) -> None:
        if scope.get("type") != "http" or scope.get("path") not in UPLOAD_ROUTES:
            await self.app(scope, receive, send)
            return

        content_lengths = [
            value for name, value in scope.get("headers", [])
            if name.lower() == b"content-length"
        ]
        if len(content_lengths) > 1:
            await _respond(send, 400, "invalid_content_length", "Content-Length is invalid.")
            return
        if content_lengths:
            try:
                text = content_lengths[0].decode("ascii").strip()
                if not text or not text.isdecimal():
                    raise ValueError
                declared_length = int(text)
            except (UnicodeDecodeError, ValueError):
                await _respond(send, 400, "invalid_content_length", "Content-Length is invalid.")
                return
            if declared_length > self.max_body_bytes:
                await _respond(send, 413, "request_too_large", "Request body exceeds the upload size limit.")
                return

        chunks: list[bytes] = []
        body_size = 0
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            if message["type"] != "http.request":
                continue
            chunk = message.get("body", b"")
            if body_size + len(chunk) > self.max_body_bytes:
                await _respond(send, 413, "request_too_large", "Request body exceeds the upload size limit.")
                return
            body_size += len(chunk)
            if chunk:
                chunks.append(chunk)
            if not message.get("more_body", False):
                break

        replay_index = 0
        empty_body_replayed = False

        async def replay_receive():
            nonlocal replay_index, empty_body_replayed
            if replay_index < len(chunks):
                index = replay_index
                replay_index += 1
                return {
                    "type": "http.request",
                    "body": chunks[index],
                    "more_body": replay_index < len(chunks),
                }
            if not chunks and not empty_body_replayed:
                empty_body_replayed = True
                return {"type": "http.request", "body": b"", "more_body": False}
            if replay_index >= len(chunks):
                return {"type": "http.disconnect"}

        await self.app(scope, replay_receive, send)
