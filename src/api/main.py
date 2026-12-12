"""FastAPI application exposing TomatoCare model inference."""

from __future__ import annotations

from contextlib import asynccontextmanager
from io import BytesIO
import logging
import warnings

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from PIL import Image, UnidentifiedImageError

from .schemas import GradCAMResponse, HealthResponse, PredictResponse
from .service import TomatoCareInferenceService


MAX_UPLOAD_BYTES = 10 * 1024 * 1024
SUPPORTED_FORMATS = {"JPEG", "PNG", "WEBP", "BMP"}
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the two CPU models once before serving requests."""
    try:
        app.state.inference_service = TomatoCareInferenceService()
        app.state.inference_error = None
    except (OSError, RuntimeError, ValueError) as error:
        # Keep the process and health endpoint available, but fail closed for inference.
        logger.exception("TomatoCare inference service is not ready: %s", error)
        app.state.inference_service = None
        app.state.inference_error = str(error)
    try:
        yield
    finally:
        app.state.inference_service = None
        app.state.inference_error = None


app = FastAPI(
    title="TomatoCare AI API",
    version="1.0.0",
    description="CPU inference API for tomato-leaf detection and disease classification.",
    lifespan=lifespan,
)


def _decode_image(contents: bytes) -> Image.Image:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(contents)) as probe:
                image_format = probe.format
                probe.verify()
            if image_format not in SUPPORTED_FORMATS:
                raise HTTPException(
                    status_code=415,
                    detail="Unsupported image format. Use JPEG, PNG, WEBP, or BMP.",
                )
            with Image.open(BytesIO(contents)) as decoded:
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


@app.post("/v1/predict", response_model=PredictResponse)
async def predict(
    request: Request,
    file: UploadFile = File(..., description="One JPEG, PNG, WEBP, or BMP image; max 10 MB."),
) -> PredictResponse:
    image = await _read_image(file)
    service = getattr(request.app.state, "inference_service", None)
    if service is None:
        raise HTTPException(status_code=503, detail="Models are not ready.")
    return service.predict(image)


async def _read_image(file: UploadFile) -> Image.Image:
    try:
        contents = await file.read(MAX_UPLOAD_BYTES + 1)
    finally:
        await file.close()
    if not contents:
        raise HTTPException(status_code=400, detail="The uploaded image is empty.")
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Maximum upload size is 10 MB.")

    return _decode_image(contents)


@app.post("/v1/gradcam", response_model=GradCAMResponse)
async def gradcam(
    request: Request,
    file: UploadFile = File(..., description="One JPEG, PNG, WEBP, or BMP image; max 10 MB."),
) -> GradCAMResponse:
    image = await _read_image(file)
    service = getattr(request.app.state, "inference_service", None)
    if service is None:
        raise HTTPException(status_code=503, detail="Models are not ready.")
    return service.explain(image)

