"""Shared, CPU-only inference service for both TomatoCare models."""

from __future__ import annotations

import json
import hashlib
import math
import threading
from pathlib import Path

import torch
from PIL import Image

from ..config import CLASSES_JSON, ROOT
from ..dataset import make_transform
from ..models import build_model
from ..tomato_leaf_detector_config import CLASS_NAMES as DETECTOR_CLASS_NAMES
from ..tomato_leaf_detector_config import IMAGE_SIZE as DETECTOR_IMAGE_SIZE
from ..tomato_leaf_detector_dataset import make_detector_transform
from ..tomato_leaf_detector_model import build_detector
from .gradcam import generate_gradcam, make_overlay_png_base64
from .schemas import GradCAMResponse, ModelPrediction, PredictResponse


DETECTOR_CHECKPOINT = (
    ROOT / "models" / "fine_tuning" /
    "tomato_leaf_detector_20261210_222023_259057.pth"
)
DISEASE_CHECKPOINT = ROOT / "models" / "mobilenetv2_best.pth"
CALIBRATION_CONFIG = Path(__file__).with_name("calibration_config.json")
CPU_THREADS = 2


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _positive_finite(value, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"Calibration {label} must be a finite positive number")
    return float(value)


def detector_decision(score: float, reject_below: float, accept_at_or_above: float) -> str:
    if score < reject_below:
        return "rejected"
    if score < accept_at_or_above:
        return "uncertain"
    return "accepted"


def disease_decision(score: float, threshold: float) -> str:
    return "accepted" if score >= threshold else "uncertain"


def _load_checkpoint(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Required model checkpoint not found: {path}")
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except (OSError, RuntimeError, ValueError) as error:
        raise RuntimeError(f"Could not load checkpoint {path}: {error}") from error


def _validate_detector_checkpoint(checkpoint: dict) -> tuple[list[str], int]:
    architecture = checkpoint.get("architecture")
    if not isinstance(architecture, dict):
        raise ValueError("Binary checkpoint is missing architecture metadata")
    if architecture.get("name") != "mobilenet_v2":
        raise ValueError("Binary checkpoint architecture must be mobilenet_v2")
    if architecture.get("num_classes") != len(DETECTOR_CLASS_NAMES):
        raise ValueError("Binary checkpoint must declare exactly two classes")
    if architecture.get("classifier_input_features") != 1280:
        raise ValueError("Binary checkpoint classifier input dimension must be 1280")

    class_names = checkpoint.get("class_names")
    if class_names != DETECTOR_CLASS_NAMES:
        raise ValueError(
            "Binary checkpoint class ordering does not match the detector configuration"
        )
    image_size = checkpoint.get("image_size")
    if image_size != DETECTOR_IMAGE_SIZE:
        raise ValueError(
            f"Binary checkpoint image_size must be {DETECTOR_IMAGE_SIZE}, got {image_size!r}"
        )
    state = checkpoint.get("model_state")
    classifier_weight = state.get("classifier.1.weight") if isinstance(state, dict) else None
    if not isinstance(classifier_weight, torch.Tensor) or tuple(classifier_weight.shape) != (2, 1280):
        raise ValueError("Binary checkpoint classifier weights must have shape (2, 1280)")
    return list(class_names), image_size


def _validate_disease_checkpoint(checkpoint: dict) -> tuple[list[str], int]:
    if checkpoint.get("model_name") != "mobilenetv2":
        raise ValueError("Disease checkpoint model_name must be 'mobilenetv2'")
    try:
        configured_classes = json.loads(CLASSES_JSON.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Could not read disease class mapping {CLASSES_JSON}: {error}") from error

    class_names = checkpoint.get("class_names")
    if (not isinstance(class_names, list) or class_names != configured_classes
            or len(class_names) != 10 or len(set(class_names)) != 10):
        raise ValueError(
            "Disease checkpoint class names must match the configured 10-class ordering"
        )
    image_size = checkpoint.get("image_size")
    if not isinstance(image_size, int) or image_size < 1:
        raise ValueError("Disease checkpoint image_size must be a positive integer")
    state = checkpoint.get("model_state")
    classifier_weight = state.get("classifier.1.weight") if isinstance(state, dict) else None
    if (not isinstance(classifier_weight, torch.Tensor)
            or tuple(classifier_weight.shape) != (len(class_names), 1280)):
        raise ValueError("Disease checkpoint classifier weights have an invalid shape")
    return list(class_names), image_size


def _load_weights(model: torch.nn.Module, checkpoint: dict, label: str) -> None:
    try:
        model.load_state_dict(checkpoint["model_state"], strict=True)
    except (KeyError, RuntimeError) as error:
        raise ValueError(f"{label} checkpoint does not strictly match its model: {error}") from error
    model.to("cpu")
    model.eval()


class TomatoCareInferenceService:
    """Load both checkpoints once and reuse their models for image requests."""

    def __init__(self) -> None:
        torch.set_num_threads(CPU_THREADS)

        try:
            calibration = json.loads(CALIBRATION_CONFIG.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise RuntimeError(f"Could not load calibration configuration {CALIBRATION_CONFIG}: {error}") from error
        if not isinstance(calibration, dict) or calibration.get("schema_version") != 1:
            raise ValueError("Calibration configuration has an unsupported schema_version")
        self.calibration = calibration

        detector_checkpoint = _load_checkpoint(DETECTOR_CHECKPOINT)
        detector_classes, detector_size = _validate_detector_checkpoint(detector_checkpoint)
        self.detector = build_detector(pretrained=False, unfreeze_last_blocks=0)
        if self.detector.classifier[1].out_features != len(detector_classes):
            raise ValueError("Built detector output dimension does not match its checkpoint")
        _load_weights(self.detector, detector_checkpoint, "Binary detector")
        self.detector_classes = detector_classes
        self.detector_transform = make_detector_transform(
            training=False, image_size=detector_size
        )

        disease_checkpoint = _load_checkpoint(DISEASE_CHECKPOINT)
        disease_classes, disease_size = _validate_disease_checkpoint(disease_checkpoint)
        self.disease_classifier = build_model(
            "mobilenetv2", len(disease_classes), pretrained=False
        )
        if self.disease_classifier.classifier[1].out_features != len(disease_classes):
            raise ValueError("Built disease output dimension does not match its checkpoint")
        _load_weights(self.disease_classifier, disease_checkpoint, "Disease classifier")
        self.disease_classes = disease_classes
        self.disease_transform = make_transform(disease_size, training=False)

        self._validate_calibration_config()
        # Hooks used by Grad-CAM attach to the shared disease model's modules.
        # Serialize every disease-model forward against hook installation/use.
        self._disease_model_lock = threading.RLock()

    def _validate_calibration_config(self) -> None:
        binary = self.calibration.get("binary_detector")
        disease = self.calibration.get("disease_classifier")
        if not isinstance(binary, dict) or not isinstance(disease, dict):
            raise ValueError("Calibration configuration must include both model sections")
        expected = (
            (binary, DETECTOR_CHECKPOINT, self.detector_classes, "binary detector"),
            (disease, DISEASE_CHECKPOINT, self.disease_classes, "disease classifier"),
        )
        for config, checkpoint_path, classes, label in expected:
            if config.get("method") != "temperature":
                raise ValueError(f"Calibration method for {label} must be temperature")
            if config.get("checkpoint") != checkpoint_path.relative_to(ROOT).as_posix():
                raise ValueError(f"Calibration checkpoint identifier does not match {label}")
            if config.get("class_names") != classes:
                raise ValueError(f"Calibration class order does not match {label}")
            expected_hash = config.get("checkpoint_sha256")
            if not isinstance(expected_hash, str) or len(expected_hash) != 64:
                raise ValueError(f"Calibration checkpoint hash is invalid for {label}")
            if _sha256(checkpoint_path) != expected_hash.lower():
                raise ValueError(f"Calibration checkpoint hash does not match {label}")
            config["temperature"] = _positive_finite(config.get("temperature"), f"{label} temperature")
        reject_below = binary.get("reject_below")
        accept_at = binary.get("accept_at_or_above")
        threshold = disease.get("confidence_threshold")
        for value, key in ((reject_below, "binary reject_below"),
                            (accept_at, "binary accept_at_or_above"),
                            (threshold, "disease confidence_threshold")):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"Calibration {key} must be finite and within [0, 1]")
        if reject_below >= accept_at:
            raise ValueError("Binary calibration review boundaries must be ordered")
        binary["reject_below"] = float(reject_below)
        binary["accept_at_or_above"] = float(accept_at)
        disease["confidence_threshold"] = float(threshold)

    @staticmethod
    def _predict(model: torch.nn.Module, transform, image: Image.Image,
                 classes: list[str], temperature: float) -> tuple[ModelPrediction, dict[str, float]]:
        tensor = transform(image).unsqueeze(0).to("cpu")
        with torch.inference_mode():
            logits = model(tensor)[0]
            probabilities = torch.softmax(logits, dim=0)
            calibrated = torch.softmax(logits / temperature, dim=0)
        probability_map = {
            class_name: float(probabilities[index].item())
            for index, class_name in enumerate(classes)
        }
        calibrated_map = {class_name: float(calibrated[index].item())
                          for index, class_name in enumerate(classes)}
        label = classes[int(probabilities.argmax().item())]
        calibrated_label = classes[int(calibrated.argmax().item())]
        if calibrated_label != label:
            raise RuntimeError("Positive temperature scaling changed the predicted class")
        return ModelPrediction(label=label, probabilities=probability_map), calibrated_map

    def predict(self, image: Image.Image) -> PredictResponse:
        detector_prediction, detector_calibrated = self._predict(
            self.detector, self.detector_transform, image, self.detector_classes,
            self.calibration["binary_detector"]["temperature"],
        )
        detector_score = detector_calibrated["tomato_leaf"]
        binary_config = self.calibration["binary_detector"]
        detector_status = detector_decision(
            detector_score, binary_config["reject_below"], binary_config["accept_at_or_above"]
        )
        detector_reason = {
            "rejected": "detector_score_below_rejection_boundary",
            "uncertain": "detector_score_in_review_band",
            "accepted": "detector_score_meets_acceptance_boundary",
        }[detector_status]
        detector_message = {
            "rejected": "This image does not appear to show a tomato leaf. Please upload a tomato-leaf image.",
            "uncertain": "We could not confirm that this is a tomato leaf. Please upload a clearer tomato-leaf image.",
            "accepted": "Tomato leaf detected.",
        }[detector_status]
        base = dict(
            tomato_leaf_detection=detector_prediction,
            tomato_leaf_detection_status=detector_status,
            tomato_leaf_detection_reason_code=detector_reason,
            tomato_leaf_detection_message=detector_message,
            tomato_leaf_detection_raw_score=detector_prediction.probabilities["tomato_leaf"],
            tomato_leaf_detection_calibrated_probabilities=detector_calibrated,
            tomato_leaf_detection_calibrated_score=detector_score,
        )
        if detector_status != "accepted":
            return PredictResponse(
                **base,
                disease_classification_status=("skipped_not_tomato_leaf" if detector_status == "rejected"
                                               else "skipped_uncertain_tomato_leaf"),
                disease_classification_performed=False,
                disease_classification=None,
                disease_prediction_status="not_run",
                disease_classification_reason_code=("skipped_detector_rejected" if detector_status == "rejected"
                                                    else "skipped_detector_uncertain"),
                disease_classification_message="Disease classification was skipped because the tomato-leaf check was not accepted.",
                disease_classification_raw_score=None,
                disease_classification_calibrated_probabilities=None,
                disease_classification_calibrated_score=None,
                disease_classification_confidence_threshold=None,
                disease_prediction_is_tentative=False,
            )

        with self._disease_model_lock:
            disease_prediction, disease_calibrated = self._predict(
                self.disease_classifier, self.disease_transform, image, self.disease_classes,
                self.calibration["disease_classifier"]["temperature"],
            )
        disease_score = disease_calibrated[disease_prediction.label]
        threshold = self.calibration["disease_classifier"]["confidence_threshold"]
        disease_status = disease_decision(disease_score, threshold)
        return PredictResponse(
            **base,
            disease_classification_status="performed",
            disease_classification_performed=True,
            disease_classification=disease_prediction,
            disease_prediction_status=disease_status,
            disease_classification_reason_code=("disease_score_meets_confidence_threshold"
                if disease_status == "accepted" else "disease_score_below_confidence_threshold"),
            disease_classification_message=("Disease prediction meets the configured confidence threshold."
                if disease_status == "accepted" else "Disease prediction is uncertain. Please upload a clearer image."),
            disease_classification_raw_score=disease_prediction.probabilities[disease_prediction.label],
            disease_classification_calibrated_probabilities=disease_calibrated,
            disease_classification_calibrated_score=disease_score,
            disease_classification_confidence_threshold=threshold,
            disease_prediction_is_tentative=(disease_status == "uncertain"),
        )

    def explain(self, image: Image.Image) -> GradCAMResponse:
        """Detect first, then return disease Grad-CAM only for tomato leaves."""
        original = image.convert("RGB")
        image_width, image_height = original.size
        detector_prediction, detector_calibrated = self._predict(
            self.detector, self.detector_transform, original, self.detector_classes,
            self.calibration["binary_detector"]["temperature"],
        )
        detector_score = detector_calibrated["tomato_leaf"]
        binary_config = self.calibration["binary_detector"]
        detector_status = detector_decision(
            detector_score, binary_config["reject_below"], binary_config["accept_at_or_above"]
        )
        detector_reason = {
            "rejected": "detector_score_below_rejection_boundary",
            "uncertain": "detector_score_in_review_band",
            "accepted": "detector_score_meets_acceptance_boundary",
        }[detector_status]
        detector_message = {
            "rejected": "This image does not appear to show a tomato leaf. Please upload a tomato-leaf image.",
            "uncertain": "We could not confirm that this is a tomato leaf. Please upload a clearer tomato-leaf image.",
            "accepted": "Tomato leaf detected.",
        }[detector_status]
        base = dict(
            tomato_leaf_detection=detector_prediction,
            tomato_leaf_detection_status=detector_status,
            tomato_leaf_detection_reason_code=detector_reason,
            tomato_leaf_detection_message=detector_message,
            tomato_leaf_detection_raw_score=detector_prediction.probabilities["tomato_leaf"],
            tomato_leaf_detection_calibrated_probabilities=detector_calibrated,
            tomato_leaf_detection_calibrated_score=detector_score,
        )
        if detector_status != "accepted":
            return GradCAMResponse(
                **base,
                status=("skipped_not_tomato_leaf" if detector_status == "rejected"
                        else "skipped_uncertain_tomato_leaf"),
                disease_classification_performed=False,
                predicted_class=None,
                model_score=None,
                image_width=image_width,
                image_height=image_height,
                overlay_png_base64=None,
                disease_prediction_status="not_run",
                disease_classification_reason_code=("skipped_detector_rejected" if detector_status == "rejected"
                                                    else "skipped_detector_uncertain"),
                disease_classification_message="Disease classification and Grad-CAM were skipped because the tomato-leaf check was not accepted.",
                disease_classification_raw_probabilities=None,
                disease_classification_calibrated_probabilities=None,
                calibrated_model_score=None,
                disease_classification_confidence_threshold=None,
                disease_prediction_is_tentative=False,
                visualization_interpretation="not_generated",
            )

        input_tensor = self.disease_transform(original).unsqueeze(0).to("cpu")
        # Grad-CAM selects the predicted class from its own forward pass.
        with self._disease_model_lock:
            logits, heatmap, class_index = generate_gradcam(
                self.disease_classifier,
                input_tensor,
                class_index=None,
                output_size=(image_height, image_width),
            )
        probabilities = torch.softmax(logits, dim=1)[0]
        model_score = float(probabilities[class_index].item())
        calibrated_probabilities = torch.softmax(
            logits[0] / self.calibration["disease_classifier"]["temperature"], dim=0
        )
        calibrated_model_score = float(calibrated_probabilities[class_index].item())
        calibrated_map = {name: float(calibrated_probabilities[i].item())
                          for i, name in enumerate(self.disease_classes)}
        raw_map = {name: float(probabilities[i].item()) for i, name in enumerate(self.disease_classes)}
        threshold = self.calibration["disease_classifier"]["confidence_threshold"]
        disease_status = disease_decision(calibrated_model_score, threshold)
        return GradCAMResponse(
            **base,
            status="generated",
            disease_classification_performed=True,
            predicted_class=self.disease_classes[class_index],
            model_score=model_score,
            image_width=image_width,
            image_height=image_height,
            overlay_png_base64=make_overlay_png_base64(original, heatmap),
            disease_prediction_status=disease_status,
            disease_classification_reason_code=("disease_score_meets_confidence_threshold"
                if disease_status == "accepted" else "disease_score_below_confidence_threshold"),
            disease_classification_message=("Grad-CAM explains the disease prediction."
                if disease_status == "accepted" else "Grad-CAM explains a tentative disease prediction; the result is uncertain. Please upload a clearer image."),
            disease_classification_raw_probabilities=raw_map,
            disease_classification_calibrated_probabilities=calibrated_map,
            calibrated_model_score=calibrated_model_score,
            disease_classification_confidence_threshold=threshold,
            disease_prediction_is_tentative=(disease_status == "uncertain"),
            visualization_interpretation=("confirmed_prediction" if disease_status == "accepted"
                                          else "tentative_prediction"),
        )

