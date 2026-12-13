"""FastAPI application exposing TomatoCare model inference."""

from __future__ import annotations

from contextlib import asynccontextmanager
from io import BytesIO
import logging
import os
import warnings

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from PIL import Image, UnidentifiedImageError
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.concurrency import run_in_threadpool

from .schemas import GradCAMResponse, HealthResponse, PredictResponse
from .service import TomatoCareInferenceService
from .concurrency import InferenceAdmission, InferenceAdmissionMiddleware
from .upload_security import RequestBodySizeLimitMiddleware


MAX_UPLOAD_BYTES = 10 * 1024 * 1024
# Multipart framing and headers are outside the 10 MiB file-content allowance.
MAX_MULTIPART_OVERHEAD_BYTES = 64 * 1024
MAX_REQUEST_BODY_BYTES = MAX_UPLOAD_BYTES + MAX_MULTIPART_OVERHEAD_BYTES
# Keep decoded inputs bounded well below Pillow's global decompression limit.
MAX_IMAGE_WIDTH = 4096
MAX_IMAGE_HEIGHT = 4096
MAX_IMAGE_PIXELS = 16_000_000
SUPPORTED_FORMATS = {"JPEG", "PNG", "WEBP", "BMP"}
logger = logging.getLogger(__name__)
INFERENCE_CONCURRENCY_ENV = "TOMATOCARE_MAX_CONCURRENT_INFERENCES"
DEFAULT_MAX_CONCURRENT_INFERENCES = 1
MAX_SUPPORTED_CONCURRENT_INFERENCES = 2


def _configured_inference_limit() -> int:
    raw_value = os.environ.get(
        INFERENCE_CONCURRENCY_ENV, str(DEFAULT_MAX_CONCURRENT_INFERENCES)
    )
    try:
        value = int(raw_value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{INFERENCE_CONCURRENCY_ENV} must be 1 or 2") from error
    if str(value) != raw_value.strip() or not 1 <= value <= MAX_SUPPORTED_CONCURRENT_INFERENCES:
        raise ValueError(f"{INFERENCE_CONCURRENCY_ENV} must be 1 or 2")
    return value


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the two CPU models once before serving requests."""
    app.state.inference_service = None
    app.state.inference_admission = None
    try:
        concurrency_limit = _configured_inference_limit()
        service = TomatoCareInferenceService()
        app.state.inference_service = service
        app.state.inference_admission = InferenceAdmission(concurrency_limit)
        app.state.inference_error = None
    except Exception as error:
        # Keep the process and health endpoint available, but fail closed for inference.
        logger.exception("TomatoCare inference service initialization failed")
        app.state.inference_service = None
        app.state.inference_error = str(error)
    try:
        yield
    finally:
        app.state.inference_service = None
        app.state.inference_admission = None
        app.state.inference_error = None


app = FastAPI(
    title="TomatoCare AI API",
    version="1.0.0",
    description="CPU inference API for tomato-leaf detection and disease classification.",
    lifespan=lifespan,
)
app.add_middleware(
    RequestBodySizeLimitMiddleware,
    max_body_bytes=MAX_REQUEST_BODY_BYTES,
)
# Added last so admission runs before body buffering and multipart parsing.
app.add_middleware(InferenceAdmissionMiddleware)


def _error_response(status_code: int, code: str, message: str,
                    headers: dict[str, str] | None = None) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": {"code": code, "message": message}},
        headers=headers,
    )


_SAFE_HTTP_ERRORS = {
    "The uploaded image is empty.": ("empty_upload", "Uploaded image is empty."),
    "Maximum upload size is 10 MB.": ("file_too_large", "Uploaded image exceeds the 10 MiB limit."),
    "Request body exceeds the upload size limit.": ("request_too_large", "Request body exceeds the upload size limit."),
    "Image dimensions exceed the supported limits.": ("image_dimensions_too_large", "Image dimensions exceed the supported limits."),
    "Image pixel count exceeds the supported limit.": ("image_pixel_limit_exceeded", "Image pixel count exceeds the supported limit."),
    "Image dimensions are too large to process safely.": ("image_dimensions_too_large", "Image dimensions exceed the supported limits."),
    "Unsupported image format. Use JPEG, PNG, WEBP, or BMP.": ("unsupported_image_format", "Use a JPEG, PNG, WEBP, or BMP image."),
    "The uploaded file is corrupt or is not a supported image.": ("invalid_image", "The uploaded file is corrupt or is not a supported image."),
    "Models are not ready.": ("service_not_ready", "Models are not ready."),
    "Inference capacity is busy. Retry shortly.": ("inference_capacity_full", "Inference capacity is busy. Retry shortly."),
    "Content-Length is invalid.": ("invalid_content_length", "Content-Length is invalid."),
}


@app.exception_handler(HTTPException)
@app.exception_handler(StarletteHTTPException)
async def http_error_handler(_request: Request, error: StarletteHTTPException):
    if isinstance(error.detail, str) and error.detail in _SAFE_HTTP_ERRORS:
        code, message = _SAFE_HTTP_ERRORS[error.detail]
    else:
        code, message = {
            400: ("invalid_request", "The request is invalid."),
            404: ("not_found", "The requested resource was not found."),
            405: ("method_not_allowed", "This HTTP method is not supported for this endpoint."),
            413: ("request_too_large", "Request or image exceeds supported size limits."),
            415: ("unsupported_media_type", "The request or image media type is not supported."),
            422: ("validation_error", "Request validation failed."),
            503: ("service_unavailable", "The service is not ready or is at capacity."),
        }.get(error.status_code, ("request_failed", "The request could not be completed."))
    return _error_response(error.status_code, code, message, error.headers)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(_request: Request, _error: RequestValidationError):
    # Do not echo submitted values or multipart parser internals.
    return _error_response(422, "validation_error", "Request validation failed.")


@app.exception_handler(Exception)
async def unexpected_error_handler(_request: Request, _error: Exception):
    logger.exception("Unhandled API exception")
    return _error_response(500, "internal_error", "An unexpected server error occurred.")


def _decode_image(contents: bytes) -> Image.Image:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(contents)) as probe:
                image_format = probe.format
                width, height = probe.size
                if image_format not in SUPPORTED_FORMATS:
                    raise HTTPException(
                        status_code=415,
                        detail="Unsupported image format. Use JPEG, PNG, WEBP, or BMP.",
                    )
                if width > MAX_IMAGE_WIDTH or height > MAX_IMAGE_HEIGHT:
                    raise HTTPException(
                        status_code=413,
                        detail="Image dimensions exceed the supported limits.",
                    )
                if width * height > MAX_IMAGE_PIXELS:
                    raise HTTPException(
                        status_code=413,
                        detail="Image pixel count exceeds the supported limit.",
                    )
                probe.verify()
            with Image.open(BytesIO(contents)) as decoded:
                # Recheck the reopened header before asking Pillow to decode pixels.
                width, height = decoded.size
                if width > MAX_IMAGE_WIDTH or height > MAX_IMAGE_HEIGHT:
                    raise HTTPException(
                        status_code=413,
                        detail="Image dimensions exceed the supported limits.",
                    )
                if width * height > MAX_IMAGE_PIXELS:
                    raise HTTPException(
                        status_code=413,
                        detail="Image pixel count exceeds the supported limit.",
                    )
                decoded.load()
                return decoded.convert("RGB")
    except HTTPException:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as error:
        raise HTTPException(
            status_code=413,
            detail="Image dimensions are too large to process safely.",
        ) from error
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as error:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is corrupt or is not a supported image.",
        ) from error


@app.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    service = getattr(request.app.state, "inference_service", None)
    if service is None:
        return HealthResponse(status="not_ready", models_loaded=False, loaded_models=[])
    return HealthResponse(
        status="ok",
        models_loaded=True,
        loaded_models=["tomato_leaf_detector", "disease_classifier"],
    )


@app.get("/ready", response_model=HealthResponse)
def readiness(request: Request) -> HealthResponse:
    """Return success only after both models and inference admission are initialized."""
    service = getattr(request.app.state, "inference_service", None)
    admission = getattr(request.app.state, "inference_admission", None)
    if service is None or admission is None:
        raise HTTPException(status_code=503, detail="Models are not ready.")
    return HealthResponse(
        status="ok",
        models_loaded=True,
        loaded_models=["tomato_leaf_detector", "disease_classifier"],
    )


@app.post("/v1/predict", response_model=PredictResponse)
async def predict(
    request: Request,
    file: UploadFile = File(..., description="One JPEG, PNG, WEBP, or BMP image; max 10 MB."),
) -> PredictResponse:
    service = getattr(request.app.state, "inference_service", None)
    if service is None:
        raise HTTPException(status_code=503, detail="Models are not ready.")
    image = await _read_image(file)
    return await run_in_threadpool(service.predict, image)


async def _read_image(file: UploadFile) -> Image.Image:
    try:
        contents = await file.read(MAX_UPLOAD_BYTES + 1)
    finally:
        await file.close()
    if not contents:
        raise HTTPException(status_code=400, detail="The uploaded image is empty.")
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Maximum upload size is 10 MB.")

    return await run_in_threadpool(_decode_image, contents)


@app.post("/v1/gradcam", response_model=GradCAMResponse)
async def gradcam(
    request: Request,
    file: UploadFile = File(..., description="One JPEG, PNG, WEBP, or BMP image; max 10 MB."),
) -> GradCAMResponse:
    service = getattr(request.app.state, "inference_service", None)
    if service is None:
        raise HTTPException(status_code=503, detail="Models are not ready.")
    image = await _read_image(file)
    return await run_in_threadpool(service.explain, image)

