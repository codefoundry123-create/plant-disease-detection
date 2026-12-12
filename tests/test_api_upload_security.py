"""Read-only behavioral coverage for upload limits and image decoding guards."""
from __future__ import annotations

import asyncio
from io import BytesIO
import tempfile
import unittest
from unittest.mock import patch

from fastapi import HTTPException, UploadFile
from PIL import Image, features

from src.api.main import (
    MAX_IMAGE_HEIGHT,
    MAX_IMAGE_PIXELS,
    MAX_IMAGE_WIDTH,
    MAX_REQUEST_BODY_BYTES,
    MAX_UPLOAD_BYTES,
    _decode_image,
    _read_image,
)
from src.api.upload_security import RequestBodySizeLimitMiddleware


def encoded_image(image_format: str, mode: str = "RGB", size=(4, 3)) -> bytes:
    stream = BytesIO()
    Image.new(mode, size, color=0).save(stream, format=image_format)
    return stream.getvalue()


def upload_result(data: bytes):
    upload = UploadFile(filename="untrusted/../../upload.bin", file=BytesIO(data))
    try:
        result = asyncio.run(_read_image(upload))
        return result, upload.file.closed, None
    except HTTPException as error:
        return None, upload.file.closed, error


class UploadImageTests(unittest.TestCase):
    def test_empty_upload_is_400_and_closed(self):
        result, closed, error = upload_result(b"")
        self.assertIsNone(result)
        self.assertTrue(closed)
        self.assertEqual(error.status_code, 400)

    def test_corrupt_image_is_400_and_closed(self):
        result, closed, error = upload_result(b"not an image")
        self.assertIsNone(result)
        self.assertTrue(closed)
        self.assertEqual(error.status_code, 400)

    def test_unsupported_format_is_415(self):
        result, closed, error = upload_result(encoded_image("GIF"))
        self.assertIsNone(result)
        self.assertTrue(closed)
        self.assertEqual(error.status_code, 415)

    def test_supported_formats_decode_to_rgb(self):
        formats = ["JPEG", "PNG", "BMP"]
        if features.check("webp"):
            formats.append("WEBP")
        for image_format in formats:
            with self.subTest(image_format=image_format):
                result, closed, error = upload_result(encoded_image(image_format))
                self.assertIsNone(error)
                self.assertTrue(closed)
                self.assertEqual(result.mode, "RGB")
                self.assertEqual(result.size, (4, 3))

    def test_grayscale_and_rgba_are_converted_to_rgb(self):
        for mode in ("L", "RGBA"):
            with self.subTest(mode=mode):
                result = _decode_image(encoded_image("PNG", mode))
                self.assertEqual(result.mode, "RGB")

    def test_image_just_below_upload_limit_is_accepted(self):
        base = encoded_image("JPEG")
        payload = base + b"0" * (MAX_UPLOAD_BYTES - 1 - len(base))
        result, closed, error = upload_result(payload)
        self.assertEqual(len(payload), MAX_UPLOAD_BYTES - 1)
        self.assertIsNone(error)
        self.assertTrue(closed)
        self.assertEqual(result.mode, "RGB")

    def test_image_exactly_at_upload_limit_is_accepted(self):
        base = encoded_image("JPEG")
        payload = base + b"0" * (MAX_UPLOAD_BYTES - len(base))
        result, closed, error = upload_result(payload)
        self.assertEqual(len(payload), MAX_UPLOAD_BYTES)
        self.assertIsNone(error)
        self.assertTrue(closed)
        self.assertEqual(result.mode, "RGB")

    def test_spooled_upload_is_closed_after_success_and_decode_failure(self):
        for payload, expected_status in ((encoded_image("PNG"), None), (b"broken", 400)):
            with self.subTest(expected_status=expected_status):
                spool = tempfile.SpooledTemporaryFile(max_size=1)
                spool.write(payload)
                spool.seek(0)
                self.assertTrue(spool._rolled, "test must exercise disk-backed spooling")
                upload = UploadFile(filename="opaque-name", file=spool)
                try:
                    if expected_status is None:
                        result = asyncio.run(_read_image(upload))
                        self.assertEqual(result.mode, "RGB")
                    else:
                        with self.assertRaises(HTTPException) as error:
                            asyncio.run(_read_image(upload))
                        self.assertEqual(error.exception.status_code, expected_status)
                    self.assertTrue(upload.file.closed)
                finally:
                    if not upload.file.closed:
                        asyncio.run(upload.close())

    def test_image_above_upload_limit_is_413_and_closed(self):
        base = encoded_image("JPEG")
        payload = base + b"0" * (MAX_UPLOAD_BYTES + 1 - len(base))
        result, closed, error = upload_result(payload)
        self.assertIsNone(result)
        self.assertTrue(closed)
        self.assertEqual(error.status_code, 413)

    def test_image_dimensions_are_rejected_before_pixel_decode(self):
        data = encoded_image("PNG", size=(9, 2))
        with patch("src.api.main.MAX_IMAGE_WIDTH", 8), patch.object(
            Image.Image, "load", side_effect=AssertionError("pixel decode should not run")
        ):
            with self.assertRaises(HTTPException) as error:
                _decode_image(data)
        self.assertEqual(error.exception.status_code, 413)

    def test_excessive_height_is_rejected(self):
        with patch("src.api.main.MAX_IMAGE_HEIGHT", 8):
            with self.assertRaises(HTTPException) as error:
                _decode_image(encoded_image("PNG", size=(2, 9)))
        self.assertEqual(error.exception.status_code, 413)

    def test_excessive_pixel_count_is_rejected(self):
        with patch("src.api.main.MAX_IMAGE_PIXELS", 8):
            with self.assertRaises(HTTPException) as error:
                _decode_image(encoded_image("PNG", size=(3, 3)))
        self.assertEqual(error.exception.status_code, 413)

    def test_configured_dimensions_are_conservative(self):
        self.assertEqual((MAX_IMAGE_WIDTH, MAX_IMAGE_HEIGHT), (4096, 4096))
        self.assertEqual(MAX_IMAGE_PIXELS, 16_000_000)

    def test_decompression_bomb_warning_and_error_are_413(self):
        for bomb_error in (Image.DecompressionBombWarning, Image.DecompressionBombError):
            with self.subTest(bomb_error=bomb_error.__name__), patch(
                "src.api.main.Image.open", side_effect=bomb_error("large image")
            ):
                with self.assertRaises(HTTPException) as error:
                    _decode_image(b"unused")
                self.assertEqual(error.exception.status_code, 413)


class RequestBodyLimitTests(unittest.TestCase):
    def run_middleware(self, body_chunks, headers=(), limit=8):
        downstream_calls = []

        async def downstream(scope, receive, send):
            downstream_calls.append(True)
            received = bytearray()
            while True:
                message = await receive()
                if message["type"] == "http.disconnect":
                    break
                received.extend(message.get("body", b""))
                if not message.get("more_body", False):
                    break
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": bytes(received)})

        middleware = RequestBodySizeLimitMiddleware(downstream, max_body_bytes=limit)
        messages = [{"type": "http.request", "body": chunk,
                     "more_body": index < len(body_chunks)-1}
                    for index, chunk in enumerate(body_chunks)]
        receive_calls = []

        async def receive():
            receive_calls.append(True)
            if messages:
                return messages.pop(0)
            return {"type": "http.disconnect"}

        events = []

        async def send(event):
            events.append(event)

        scope = {"type": "http", "path": "/v1/predict", "headers": list(headers)}
        asyncio.run(middleware(scope, receive, send))
        status = next(event["status"] for event in events
                      if event["type"] == "http.response.start")
        response_body = b"".join(event.get("body", b"") for event in events
                                  if event["type"] == "http.response.body")
        return status, response_body, downstream_calls, receive_calls

    def test_missing_content_length_uses_streaming_limit(self):
        status, _, calls, _ = self.run_middleware([b"1234", b"56789"])
        self.assertEqual(status, 413)
        self.assertEqual(calls, [])

    def test_understated_content_length_cannot_bypass_limit(self):
        status, _, calls, _ = self.run_middleware(
            [b"1234", b"56789"], headers=[(b"content-length", b"1")]
        )
        self.assertEqual(status, 413)
        self.assertEqual(calls, [])

    def test_oversized_content_length_rejected_without_reading_body(self):
        status, _, calls, receive_calls = self.run_middleware(
            [], headers=[(b"content-length", b"9")]
        )
        self.assertEqual(status, 413)
        self.assertEqual(calls, [])
        self.assertEqual(receive_calls, [])

    def test_invalid_content_length_is_400(self):
        status, _, calls, _ = self.run_middleware(
            [], headers=[(b"content-length", b"unknown")]
        )
        self.assertEqual(status, 400)
        self.assertEqual(calls, [])

    def test_body_at_limit_replays_to_downstream(self):
        status, body, calls, _ = self.run_middleware([b"123", b"45678"])
        self.assertEqual(status, 200)
        self.assertEqual(body, b"12345678")
        self.assertEqual(calls, [True])

    def test_real_request_limit_includes_multipart_overhead(self):
        self.assertEqual(MAX_REQUEST_BODY_BYTES, MAX_UPLOAD_BYTES + 64 * 1024)


if __name__ == "__main__":
    unittest.main()
