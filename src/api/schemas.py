"""Pydantic response schemas for the TomatoCare API."""

from typing import Literal

from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: Literal["ok", "not_ready"]
    models_loaded: bool
    loaded_models: list[str]


class ModelPrediction(BaseModel):
    label: str
    probabilities: dict[str, float]


class PredictResponse(BaseModel):
    tomato_leaf_detection: ModelPrediction
    disease_classification_status: Literal[
        "performed", "skipped_not_tomato_leaf", "skipped_uncertain_tomato_leaf"
    ]
    disease_classification_performed: bool
    disease_classification: ModelPrediction | None
    tomato_leaf_detection_status: Literal["accepted", "rejected", "uncertain"]
    tomato_leaf_detection_reason_code: str
    tomato_leaf_detection_message: str
    tomato_leaf_detection_raw_score: float
    tomato_leaf_detection_calibrated_probabilities: dict[str, float]
    tomato_leaf_detection_calibrated_score: float
    disease_prediction_status: Literal["not_run", "accepted", "uncertain"]
    disease_classification_reason_code: str
    disease_classification_message: str
    disease_classification_raw_score: float | None
    disease_classification_calibrated_probabilities: dict[str, float] | None
    disease_classification_calibrated_score: float | None
    disease_classification_confidence_threshold: float | None
    disease_prediction_is_tentative: bool


class GradCAMResponse(BaseModel):
    status: Literal[
        "generated", "skipped_not_tomato_leaf", "skipped_uncertain_tomato_leaf"
    ]
    tomato_leaf_detection: ModelPrediction
    disease_classification_performed: bool
    predicted_class: str | None
    model_score: float | None
    image_width: int
    image_height: int
    overlay_png_base64: str | None
    tomato_leaf_detection_status: Literal["accepted", "rejected", "uncertain"]
    tomato_leaf_detection_reason_code: str
    tomato_leaf_detection_message: str
    tomato_leaf_detection_raw_score: float
    tomato_leaf_detection_calibrated_probabilities: dict[str, float]
    tomato_leaf_detection_calibrated_score: float
    disease_prediction_status: Literal["not_run", "accepted", "uncertain"]
    disease_classification_reason_code: str
    disease_classification_message: str
    disease_classification_raw_probabilities: dict[str, float] | None
    disease_classification_calibrated_probabilities: dict[str, float] | None
    calibrated_model_score: float | None
    disease_classification_confidence_threshold: float | None
    disease_prediction_is_tentative: bool
    visualization_interpretation: Literal["confirmed_prediction", "tentative_prediction", "not_generated"]

