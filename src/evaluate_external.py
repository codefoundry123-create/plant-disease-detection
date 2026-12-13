"""Read-only evaluation of independently sourced images in the fixed external set.

The runner never changes model parameters, calibration, thresholds, or source
images. Results are written to a unique folder beneath
``results/tomatocare_external_evaluation``.
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import uuid

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from .api.main import _decode_image
from .api.schemas import PredictResponse
from .api.service import (
    CPU_THREADS,
    DISEASE_CHECKPOINT,
    DETECTOR_CHECKPOINT,
    TomatoCareInferenceService,
    disease_decision,
)
from .config import CLASSES_JSON, RESULTS, ROOT
from .tomato_leaf_detector_config import CLASS_NAMES as DETECTOR_CLASSES
from .validate_external_dataset import EXTERNAL_ROOT, validate_external_dataset


OUTPUT_ROOT = RESULTS / "tomatocare_external_evaluation"
PREDICTION_COLUMNS = [
    "image_filename", "source", "species", "actual_label", "ground_truth_category",
    "disease_label", "detector_predicted_label", "detector_status",
    "detector_raw_tomato_score", "detector_calibrated_tomato_score",
    "disease_predicted_label", "disease_raw_top_class_score",
    "disease_calibrated_top_class_score", "disease_status", "api_disease_status",
]


class ExternalDatasetInvalidError(ValueError):
    """Raised with the full validator report when evaluation must not proceed."""

    def __init__(self, report: dict):
        self.validation_report = report
        super().__init__("External dataset validation failed; no evaluation was run.")


def _read_rows(root: Path) -> list[dict[str, str]]:
    with (root / "manifest.csv").open(newline="", encoding="utf-8-sig") as stream:
        return [dict(row) for row in csv.DictReader(stream)]


def _ground_truth_category(row: dict[str, str]) -> str:
    label = row["actual_label"].strip()
    if label == "tomato_leaf":
        return row["disease_label"].strip()
    if label == "non_tomato_leaf":
        return row["species"].strip()
    if label == "non_leaf":
        parts = Path(row["image_filename"]).parts
        return parts[1] if len(parts) > 1 else "unspecified_non_leaf"
    return "uncertain_or_unverified"


def _config_metadata(service_loaded: bool) -> dict:
    calibration_path = ROOT / "src" / "api" / "calibration_config.json"
    calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
    disease_classes = json.loads(CLASSES_JSON.read_text(encoding="utf-8"))
    package_names = {"python": None, "torch": "torch", "numpy": "numpy",
                     "pillow": "Pillow", "scikit_learn": "scikit-learn"}
    versions = {key: (".".join(map(str, __import__("sys").version_info[:3]))
                      if key == "python" else _version(package))
                for key, package in package_names.items()}
    return {
        "device": "cpu",
        "torch_threads": CPU_THREADS if service_loaded else None,
        "preprocessing": "existing TomatoCare inference-service transforms; unchanged",
        "decision_logic": "TomatoCareInferenceService.predict and existing detector/disease decision helpers",
        "detector_class_order": list(DETECTOR_CLASSES),
        "disease_class_order": disease_classes,
        "checkpoints": {
            "binary_detector": {
                "identifier": calibration["binary_detector"].get("checkpoint"),
                "sha256": calibration["binary_detector"].get("checkpoint_sha256"),
                "configured_path": str(DETECTOR_CHECKPOINT.relative_to(ROOT).as_posix()),
            },
            "disease_classifier": {
                "identifier": calibration["disease_classifier"].get("checkpoint"),
                "sha256": calibration["disease_classifier"].get("checkpoint_sha256"),
                "configured_path": str(DISEASE_CHECKPOINT.relative_to(ROOT).as_posix()),
            },
        },
        "calibration": calibration,
        "checkpoint_compatibility_verified": bool(service_loaded),
        "software_versions": versions,
    }


def _version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def _disease_classifier_result(service, image, api_result: PredictResponse | object) -> dict:
    """Return the production-calibrated disease result for a verified tomato.

    If the detector prevented the production route from running disease
    inference, this evaluates the same classifier transform, raw softmax,
    calibrated softmax, and decision helper conditionally for classifier-only
    metrics. The API status remains recorded as not_run for end-to-end metrics.
    """
    api_status = getattr(api_result, "disease_prediction_status", "not_run")
    disease_prediction = getattr(api_result, "disease_classification", None)
    calibrated = getattr(api_result, "disease_classification_calibrated_probabilities", None)
    if disease_prediction is not None and calibrated is not None:
        raw_probabilities = disease_prediction.probabilities
        predicted_label = disease_prediction.label
        calibrated_probabilities = calibrated
    else:
        temperature = service.calibration["disease_classifier"]["temperature"]
        with service._disease_model_lock:
            disease_prediction, calibrated_probabilities = service._predict(
                service.disease_classifier,
                service.disease_transform,
                image,
                service.disease_classes,
                temperature,
            )
        raw_probabilities = disease_prediction.probabilities
        predicted_label = disease_prediction.label

    raw_score = float(raw_probabilities[predicted_label])
    calibrated_score = float(calibrated_probabilities[predicted_label])
    threshold = service.calibration["disease_classifier"]["confidence_threshold"]
    return {
        "predicted_label": predicted_label,
        "raw_top_class_score": raw_score,
        "calibrated_top_class_score": calibrated_score,
        "status": disease_decision(calibrated_score, threshold),
        "api_status": api_status,
    }


def _classification_metrics(rows: list[dict], labels: list[str], *, selective: bool) -> dict:
    selected = [row for row in rows if not selective or row["disease_status"] == "accepted"]
    actual = [row["disease_label"] for row in selected]
    predicted = [row["disease_predicted_label"] for row in selected]
    matrix = confusion_matrix(actual, predicted, labels=labels).astype(int).tolist()
    precision, recall, f1, support = precision_recall_fscore_support(
        actual, predicted, labels=labels, zero_division=0,
    )
    per_class = {
        label: {
            "support": int(support[index]),
            "predicted_count": int(sum(value == label for value in predicted)),
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
        }
        for index, label in enumerate(labels)
    }
    supported = [float(f1[index]) for index, count in enumerate(support) if count > 0]
    correct = sum(actual_value == predicted_value
                  for actual_value, predicted_value in zip(actual, predicted))
    total = len(selected)
    return {
        "sample_count": total,
        "correct_count": correct,
        "accuracy": correct / total if total else None,
        "macro_f1_over_classes_with_support": float(np.mean(supported)) if supported else None,
        "macro_f1_class_count": len(supported),
        "per_class": per_class,
        "confusion_matrix": {
            "labels": labels,
            "rows_actual_columns_predicted": matrix,
        },
    }


def _detector_summary(rows: list[dict]) -> dict:
    known = [row for row in rows if row["actual_label"] != "uncertain"]
    tomatoes = [row for row in known if row["actual_label"] == "tomato_leaf"]
    negatives = [row for row in known if row["actual_label"] in {"non_tomato_leaf", "non_leaf"}]
    accepted = sum(row["detector_status"] == "accepted" for row in known)
    rejected = sum(row["detector_status"] == "rejected" for row in known)
    uncertain = sum(row["detector_status"] == "uncertain" for row in known)
    false_acceptances = sum(row["detector_status"] == "accepted" for row in negatives)
    false_rejections = sum(row["detector_status"] == "rejected" for row in tomatoes)
    statuses = ["rejected", "uncertain", "accepted"]
    true_groups = ["tomato_leaf", "non_tomato"]
    matrix = []
    for group in true_groups:
        group_rows = tomatoes if group == "tomato_leaf" else negatives
        matrix.append([sum(row["detector_status"] == status for row in group_rows)
                       for status in statuses])
    return {
        "verified_sample_count": len(known),
        "uncertain_ground_truth_excluded_count": len(rows) - len(known),
        "accepted_count": accepted,
        "rejected_count": rejected,
        "uncertain_decision_count": uncertain,
        "false_acceptance_count": false_acceptances,
        "false_acceptance_rate": false_acceptances / len(negatives) if negatives else None,
        "false_rejection_count": false_rejections,
        "false_rejection_rate": false_rejections / len(tomatoes) if tomatoes else None,
        "uncertainty_rate": uncertain / len(known) if known else None,
        "accepted_coverage": accepted / len(known) if known else None,
        "decided_coverage": (accepted + rejected) / len(known) if known else None,
        "tomato_count": len(tomatoes),
        "negative_count": len(negatives),
        "confusion_matrix": {
            "actual_labels": true_groups,
            "decision_labels": statuses,
            "rows_actual_columns_decision": matrix,
        },
    }


def _group_metrics(rows: list[dict], key: str) -> list[dict]:
    values = sorted({row[key] or "unspecified" for row in rows})
    summaries = []
    for value in values:
        group_rows = [row for row in rows if (row[key] or "unspecified") == value]
        known = [row for row in group_rows if row["actual_label"] != "uncertain"]
        tomatoes = [row for row in known if row["actual_label"] == "tomato_leaf"]
        negatives = [row for row in known if row["actual_label"] in {"non_tomato_leaf", "non_leaf"}]
        accepted = sum(row["detector_status"] == "accepted" for row in known)
        rejected = sum(row["detector_status"] == "rejected" for row in known)
        uncertain = sum(row["detector_status"] == "uncertain" for row in known)
        false_accept = sum(row["detector_status"] == "accepted" for row in negatives)
        false_reject = sum(row["detector_status"] == "rejected" for row in tomatoes)
        summaries.append({
            "group_by": key,
            "group": value,
            "sample_count": len(group_rows),
            "verified_sample_count": len(known),
            "tomato_count": len(tomatoes),
            "negative_count": len(negatives),
            "accepted_count": accepted,
            "rejected_count": rejected,
            "uncertain_count": uncertain,
            "false_acceptance_count": false_accept,
            "false_acceptance_rate": false_accept / len(negatives) if negatives else None,
            "false_rejection_count": false_reject,
            "false_rejection_rate": false_reject / len(tomatoes) if tomatoes else None,
            "uncertainty_rate": uncertain / len(known) if known else None,
            "accepted_coverage": accepted / len(known) if known else None,
        })
    return summaries


def _write_outputs(output_dir: Path, report: dict, prediction_rows: list[dict]) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "external_evaluation.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    with (output_dir / "external_predictions.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=PREDICTION_COLUMNS)
        writer.writeheader()
        writer.writerows(prediction_rows)
    _write_confusion_csv(
        output_dir / "detector_confusion_matrix.csv",
        report["detector"].get("confusion_matrix"),
    )
    _write_confusion_csv(
        output_dir / "disease_confusion_matrix.csv",
        report["disease"].get("conditional_classifier", {}).get("confusion_matrix"),
    )
    _write_confusion_csv(
        output_dir / "disease_selective_confusion_matrix.csv",
        report["disease"].get("selective_classifier", {}).get("confusion_matrix"),
    )
    disease_metrics = report["disease"].get("conditional_classifier", {}).get("per_class", {})
    with (output_dir / "disease_per_class_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        fields = ["class", "support", "predicted_count", "precision", "recall", "f1"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for label, metrics in disease_metrics.items():
            writer.writerow({"class": label, **metrics})
    group_rows = []
    for dimension in ("breakdown_by_source", "breakdown_by_species",
                      "breakdown_by_ground_truth_category"):
        group_rows.extend(report["detector"].get(dimension, []))
    with (output_dir / "detector_subgroups.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        fields = ["group_by", "group", "sample_count", "verified_sample_count",
                  "tomato_count", "negative_count", "accepted_count", "rejected_count",
                  "uncertain_count", "false_acceptance_count", "false_acceptance_rate",
                  "false_rejection_count", "false_rejection_rate", "uncertainty_rate",
                  "accepted_coverage"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(group_rows)
    (output_dir / "external_evaluation.txt").write_text(
        _human_report(report), encoding="utf-8"
    )


def _write_confusion_csv(path: Path, matrix: dict | None) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        if not matrix:
            writer.writerow(["status", "no evaluable samples"])
            return
        actual_key = "actual_labels" if "actual_labels" in matrix else "labels"
        prediction_key = "decision_labels" if "decision_labels" in matrix else "labels"
        writer.writerow(["actual\\predicted", *matrix[prediction_key]])
        matrix_rows = matrix.get(
            "rows_actual_columns_predicted",
            matrix.get("rows_actual_columns_decision", []),
        )
        for label, values in zip(matrix[actual_key], matrix_rows):
            writer.writerow([label, *values])


def _human_report(report: dict) -> str:
    if report["status"] == "no_samples":
        return (
            "TomatoCare independent external evaluation\n"
            "Status: no_samples\n"
            "No external images were evaluated. Add independently sourced and labeled images to the fixed external dataset.\n\n"
            "Limitations:\n"
            "- No external sample metrics are available.\n"
            "- Checkpoint compatibility was not verified because no inference was run.\n"
        )
    detector = report["detector"]
    disease = report["disease"]
    conditional = disease["conditional_classifier"]
    selective = disease["selective_classifier"]
    limits = report["limitations"]
    return "\n".join([
        "TomatoCare independent external evaluation",
        f"Status: {report['status']}",
        f"Manifest rows: {report['dataset']['manifest_row_count']}",
        f"Detector evaluated rows: {detector['verified_sample_count']}",
        f"Detector false acceptance: {detector['false_acceptance_count']} / {detector['negative_count']} ({_percent(detector['false_acceptance_rate'])})",
        f"Detector false rejection: {detector['false_rejection_count']} / {detector['tomato_count']} ({_percent(detector['false_rejection_rate'])})",
        f"Detector uncertainty rate: {_percent(detector['uncertainty_rate'])}",
        f"Detector accepted coverage: {_percent(detector['accepted_coverage'])}",
        f"Disease conditional accuracy: {_percent(conditional['accuracy'])}",
        f"Disease conditional macro F1: {_percent(conditional['macro_f1_over_classes_with_support'])}",
        f"Disease selective accuracy: {_percent(selective['accuracy'])}",
        f"Disease selective coverage: {_percent(selective['coverage'])}",
        "",
        "Limitations:",
        *[f"- {item}" for item in limits],
        "",
        "Reports contain labels, scores, relative filenames, and aggregate metrics only; no image data is copied.",
        "",
    ])


def _percent(value) -> str:
    return "not available" if value is None else f"{100.0 * value:.2f}%"


def evaluate_external_dataset(
    dataset_root: Path = EXTERNAL_ROOT,
    output_dir: Path | None = None,
    service=None,
) -> dict:
    """Validate and evaluate the fixed external collection; never reads test data."""
    dataset_root = Path(dataset_root).resolve()
    if output_dir is not None and Path(output_dir).exists():
        raise FileExistsError(f"Refusing to overwrite existing evaluation output: {Path(output_dir).name}")
    validation = validate_external_dataset(dataset_root)
    if validation["status"] == "invalid":
        raise ExternalDatasetInvalidError(validation)
    if validation["status"] not in {"valid", "no_samples"}:
        raise ExternalDatasetInvalidError(validation)

    calibration_path = ROOT / "src" / "api" / "calibration_config.json"
    calibration_config = json.loads(calibration_path.read_text(encoding="utf-8"))
    disease_classes = json.loads(CLASSES_JSON.read_text(encoding="utf-8"))
    config_metadata = _config_metadata(service_loaded=False)
    rows = _read_rows(dataset_root) if validation["status"] == "valid" else []

    if validation["status"] == "no_samples":
        report = {
            "status": "no_samples",
            "dataset": {
                "manifest": "data/external/tomatocare_eval/manifest.csv",
                "manifest_row_count": 0,
                "evaluated_sample_count": 0,
                "invalid_sample_count": 0,
                "skipped_sample_count": 0,
                "uncertain_ground_truth_count": 0,
                "counts_by_actual_label": {},
                "source_metadata": [],
                "validation": validation,
            },
            "evaluation_configuration": config_metadata,
            "detector": {"verified_sample_count": 0},
            "disease": {"conditional_classifier": {}, "selective_classifier": {}},
            "limitations": ["No external images have been collected; no model metrics are available."],
        }
        destination = Path(output_dir) if output_dir is not None else _new_output_dir()
        report["output_directory"] = _output_identifier(destination)
        _write_outputs(destination, report, [])
        return report

    service_loaded = service is None
    if service is None:
        torch.set_num_threads(CPU_THREADS)
        service = TomatoCareInferenceService()
    config_metadata = _config_metadata(service_loaded=service_loaded)
    model_rows: list[dict] = []
    disease_rows: list[dict] = []
    disease_e2e_rows: list[dict] = []
    for index, row in enumerate(rows, start=2):
        filename = row["image_filename"].strip()
        image_path = (dataset_root / "images" / filename).resolve()
        try:
            image = _decode_image(image_path.read_bytes())
            try:
                api_result = service.predict(image)
                output = {
                    "image_filename": filename,
                    "source": row["source"].strip(),
                    "species": row["species"].strip(),
                    "actual_label": row["actual_label"].strip(),
                    "ground_truth_category": _ground_truth_category(row),
                    "disease_label": row["disease_label"].strip(),
                    "detector_predicted_label": api_result.tomato_leaf_detection.label,
                    "detector_status": api_result.tomato_leaf_detection_status,
                    "detector_raw_tomato_score": float(api_result.tomato_leaf_detection_raw_score),
                    "detector_calibrated_tomato_score": float(api_result.tomato_leaf_detection_calibrated_score),
                    "disease_predicted_label": "",
                    "disease_raw_top_class_score": "",
                    "disease_calibrated_top_class_score": "",
                    "disease_status": "not_evaluated",
                    "api_disease_status": getattr(api_result, "disease_prediction_status", "not_run"),
                }
                if row["actual_label"].strip() == "tomato_leaf":
                    classifier_result = _disease_classifier_result(service, image, api_result)
                    output.update({
                        "disease_predicted_label": classifier_result["predicted_label"],
                        "disease_raw_top_class_score": classifier_result["raw_top_class_score"],
                        "disease_calibrated_top_class_score": classifier_result["calibrated_top_class_score"],
                        "disease_status": classifier_result["status"],
                        "api_disease_status": classifier_result["api_status"],
                    })
                    disease_rows.append(output)
                    if api_result.tomato_leaf_detection_status == "accepted":
                        disease_e2e_rows.append(output)
                model_rows.append(output)
            finally:
                image.close()
        except Exception as error:
            raise RuntimeError(
                f"Evaluation failed for manifest row {index} ({filename}); no sample was silently skipped."
            ) from error

    detector = _detector_summary(model_rows)
    threshold = float(calibration_config["disease_classifier"]["confidence_threshold"])
    selective = _classification_metrics(disease_rows, disease_classes, selective=True)
    selective["threshold"] = threshold
    selective["withheld_count"] = len(disease_rows) - selective["sample_count"]
    selective["coverage"] = selective["sample_count"] / len(disease_rows) if disease_rows else None
    selective["selective_error_rate"] = 1.0 - selective["accuracy"] if selective["accuracy"] is not None else None

    e2e_selective = _classification_metrics(disease_e2e_rows, disease_classes, selective=True)
    tomato_count = len(disease_rows)
    e2e_selective.update({
        "withheld_or_not_run_count": tomato_count - e2e_selective["sample_count"],
        "coverage_all_verified_tomatoes": e2e_selective["sample_count"] / tomato_count if tomato_count else None,
        "coverage_detector_accepted_tomatoes": (
            e2e_selective["sample_count"] / len(disease_e2e_rows) if disease_e2e_rows else None
        ),
        "selective_error_rate": 1.0 - e2e_selective["accuracy"] if e2e_selective["accuracy"] is not None else None,
        "threshold": threshold,
    })

    excluded_uncertain = sum(row["actual_label"] == "uncertain" for row in model_rows)
    label_counts = dict(sorted({
        label: sum(row["actual_label"] == label for row in model_rows)
        for label in {row["actual_label"] for row in model_rows}
    }.items()))
    source_metadata = []
    for source in sorted({row["source"].strip() for row in rows}):
        source_rows = [row for row in rows if row["source"].strip() == source]
        source_metadata.append({
            "source": source,
            "source_urls": sorted({row["source_url"].strip() for row in source_rows}),
            "license_or_usage": sorted({row["license_or_usage"].strip() for row in source_rows}),
            "usage_urls": sorted({row["usage_url"].strip() for row in source_rows if row["usage_url"].strip()}),
            "collection_dates": sorted({row["collection_date"].strip() for row in source_rows
                                         if row["collection_date"].strip()}),
        })
    report = {
        "status": "evaluated",
        "dataset": {
            "manifest": "data/external/tomatocare_eval/manifest.csv",
            "manifest_row_count": len(rows),
            "evaluated_sample_count": len(model_rows),
            "invalid_sample_count": 0,
            "skipped_sample_count": 0,
            "uncertain_ground_truth_count": excluded_uncertain,
            "counts_by_actual_label": label_counts,
            "source_metadata": source_metadata,
            "validation": validation,
        },
        "evaluation_configuration": config_metadata,
        "detector": {
            **detector,
            "breakdown_by_source": _group_metrics(model_rows, "source"),
            "breakdown_by_species": _group_metrics(model_rows, "species"),
            "breakdown_by_ground_truth_category": _group_metrics(model_rows, "ground_truth_category"),
        },
        "disease": {
            "verified_tomato_sample_count": len(disease_rows),
            "uncertain_ground_truth_excluded_count": excluded_uncertain,
            "non_tomato_samples_excluded_count": sum(
                row["actual_label"] in {"non_tomato_leaf", "non_leaf"} for row in model_rows
            ),
            "disease_metric_excluded_sample_count": len(model_rows) - len(disease_rows),
            "api_disease_not_run_count": sum(
                row["api_disease_status"] == "not_run" for row in disease_rows
            ),
            "conditional_classifier": _classification_metrics(
                disease_rows, disease_classes, selective=False
            ),
            "selective_classifier": selective,
            "end_to_end_selective": e2e_selective,
            "confidence_cutoff": threshold,
            "macro_f1_note": "macro F1 averages classes with at least one ground-truth support; all configured classes remain in the per-class table and confusion matrix",
        },
        "limitations": [
            "Metrics describe only the independently sourced, labeled samples present in this manifest.",
            "Small source, species, or disease-class groups can produce unstable rates; report supports with every metric.",
            "Uncertain or unverified ground-truth samples are reported separately and excluded from supervised accuracy metrics.",
            "The disease conditional-classifier view evaluates verified tomato leaves even when the detector would skip diagnosis; the end-to-end view separately reflects detector gating.",
            "No threshold was tuned on the external collection; calibration and decision boundaries are taken unchanged from the configured API artifact.",
        ],
    }
    destination = Path(output_dir) if output_dir is not None else _new_output_dir()
    report["output_directory"] = _output_identifier(destination)
    _write_outputs(destination, report, model_rows)
    return report


def _new_output_dir() -> Path:
    now = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return OUTPUT_ROOT / f"run_{now}_{uuid.uuid4().hex[:8]}"


def _output_identifier(path: Path) -> str:
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(ROOT).as_posix()
    except ValueError:
        return resolved.name


def main() -> int:
    try:
        report = evaluate_external_dataset()
    except ExternalDatasetInvalidError as error:
        print(json.dumps(error.validation_report, indent=2, ensure_ascii=False))
        return 2
    print(f"External evaluation status: {report['status']}")
    if report.get("output_directory"):
        print(f"Metadata-only report saved to {report['output_directory']}")
    if report["status"] == "no_samples":
        print("No external images have been collected; no model metrics were calculated.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
