"""Evaluate the fine-tuned TomatoCare detector on its held-out test split."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch.utils.data import DataLoader

from .tomato_leaf_detector_config import (
    ARCHITECTURE,
    BATCH_SIZE,
    CLASS_NAMES,
    CPU_THREADS,
    DETECTOR_DATA,
    IMAGE_SIZE,
    RESULTS,
    WORKERS,
)
from .tomato_leaf_detector_dataset import TomatoLeafDetectorDataset
from .tomato_leaf_detector_model import build_detector


ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_PATH = (
    ROOT / "models" / "fine_tuning" /
    "tomato_leaf_detector_20261210_222023_259057.pth"
)
TEST_CSV = DETECTOR_DATA / "test.csv"
OUTPUT_DIR = RESULTS / "tomatocare_evaluation"
NEGATIVE_SOURCES = {
    "plantvillage_non_tomato": "PlantVillage negative images",
    "caltech101": "Caltech-101 negative images",
}


def load_checkpoint(path: Path) -> dict:
    """Load and validate the specified checkpoint without changing its weights."""
    if not path.is_file():
        raise FileNotFoundError(f"Fine-tuned checkpoint not found: {path}")
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    except (OSError, RuntimeError, ValueError) as error:
        raise ValueError(f"Could not load checkpoint {path}: {error}") from error

    architecture = checkpoint.get("architecture")
    if not isinstance(architecture, dict) or architecture.get("name") != ARCHITECTURE:
        raise ValueError(f"Checkpoint architecture must be {ARCHITECTURE!r}")
    if architecture.get("num_classes") != len(CLASS_NAMES):
        raise ValueError(f"Checkpoint must contain {len(CLASS_NAMES)} classes")
    if checkpoint.get("class_names") != CLASS_NAMES:
        raise ValueError(f"Checkpoint class order must be {CLASS_NAMES!r}")
    if checkpoint.get("image_size") != IMAGE_SIZE:
        raise ValueError(
            f"Checkpoint image_size must be {IMAGE_SIZE}, got "
            f"{checkpoint.get('image_size')!r}"
        )
    if not isinstance(checkpoint.get("model_state"), dict):
        raise ValueError("Checkpoint is missing its model_state")
    return checkpoint


def verify_test_manifest(dataset: TomatoLeafDetectorDataset) -> None:
    """Guard against accidentally evaluating a non-test manifest."""
    wrong_splits = sorted({row.get("split") for row in dataset.rows if row.get("split") != "test"})
    if wrong_splits:
        raise ValueError(
            f"Evaluation manifest must contain only test rows; found split values: {wrong_splits}"
        )
    for source in NEGATIVE_SOURCES:
        if not any(row["source"] == source and row["label"] == CLASS_NAMES[0]
                   for row in dataset.rows):
            raise ValueError(f"Test manifest has no negative examples from {source}")


def evaluate(batch_size: int, threads: int, output_dir: Path) -> dict:
    torch.set_num_threads(threads)
    checkpoint = load_checkpoint(CHECKPOINT_PATH)
    dataset = TomatoLeafDetectorDataset(TEST_CSV, training=False, image_size=IMAGE_SIZE)
    verify_test_manifest(dataset)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=WORKERS,
        pin_memory=False,
    )

    model = build_detector(pretrained=False)
    try:
        model.load_state_dict(checkpoint["model_state"], strict=True)
    except RuntimeError as error:
        raise ValueError(f"Checkpoint weights do not match the detector: {error}") from error
    model.to("cpu")
    model.eval()

    actual: list[int] = []
    predicted: list[int] = []
    source_rows: list[str] = []
    with torch.inference_mode():
        for images, labels, sources in loader:
            logits = model(images.to("cpu"))
            predicted.extend(logits.argmax(dim=1).tolist())
            actual.extend(labels.tolist())
            source_rows.extend(sources)

    matrix = confusion_matrix(actual, predicted, labels=list(range(len(CLASS_NAMES))))
    report = classification_report(
        actual,
        predicted,
        labels=list(range(len(CLASS_NAMES))),
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )
    fpr_by_source = {}
    for source, description in NEGATIVE_SOURCES.items():
        indices = [i for i, value in enumerate(source_rows)
                   if value == source and actual[i] == 0]
        false_positives = sum(predicted[i] == 1 for i in indices)
        fpr_by_source[source] = {
            "description": description,
            "false_positives": false_positives,
            "negative_images": len(indices),
            "false_positive_rate": false_positives / len(indices),
        }

    source_counts = Counter(source_rows)
    metrics = {
        "evaluation_scope": "held_out_test_set_results",
        "dataset_split": "test",
        "checkpoint": str(CHECKPOINT_PATH.relative_to(ROOT)),
        "test_manifest": str(TEST_CSV.relative_to(ROOT)),
        "prediction_rule": "argmax over the two class logits; no threshold tuning",
        "device": "cpu",
        "image_size": IMAGE_SIZE,
        "batch_size": batch_size,
        "num_threads": threads,
        "class_names": CLASS_NAMES,
        "sample_count": len(actual),
        "accuracy": accuracy_score(actual, predicted),
        "per_class": {
            name: {
                "precision": report[name]["precision"],
                "recall": report[name]["recall"],
                "f1_score": report[name]["f1-score"],
                "support": int(report[name]["support"]),
            }
            for name in CLASS_NAMES
        },
        "macro_f1": report["macro avg"]["f1-score"],
        "weighted_f1": report["weighted avg"]["f1-score"],
        "confusion_matrix": {
            "labels": CLASS_NAMES,
            "rows_actual_columns_predicted": matrix.tolist(),
        },
        "negative_source_false_positive_rates": fpr_by_source,
        "test_samples_by_source": dict(sorted(source_counts.items())),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "detailed_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    with (output_dir / "detailed_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(["metric", "class_or_source", "value"])
        writer.writerow(["accuracy", "overall", metrics["accuracy"]])
        for class_name, values in metrics["per_class"].items():
            for metric_name in ("precision", "recall", "f1_score", "support"):
                writer.writerow([metric_name, class_name, values[metric_name]])
        writer.writerow(["macro_f1", "overall", metrics["macro_f1"]])
        writer.writerow(["weighted_f1", "overall", metrics["weighted_f1"]])
        for source, values in fpr_by_source.items():
            writer.writerow(["false_positive_rate", source, values["false_positive_rate"]])
            writer.writerow(["false_positives", source, values["false_positives"]])
            writer.writerow(["negative_images", source, values["negative_images"]])

    with (output_dir / "confusion_matrix.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(["actual\\predicted", *CLASS_NAMES])
        for label, row in zip(CLASS_NAMES, matrix.tolist()):
            writer.writerow([label, *row])

    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set(
        xticks=range(len(CLASS_NAMES)),
        yticks=range(len(CLASS_NAMES)),
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        xlabel="Predicted label",
        ylabel="Actual label",
        title="TomatoCare detector — held-out test set",
    )
    fig.colorbar(image, ax=ax)
    midpoint = matrix.max() / 2 if matrix.size else 0
    for row_index in range(matrix.shape[0]):
        for column_index in range(matrix.shape[1]):
            ax.text(
                column_index, row_index, str(matrix[row_index, column_index]),
                ha="center", va="center",
                color="white" if matrix[row_index, column_index] > midpoint else "black",
            )
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    text_report = [
        "TomatoCare AI binary tomato-leaf detector",
        "HELD-OUT TEST-SET RESULTS",
        f"Checkpoint: {metrics['checkpoint']}",
        f"Test manifest: {metrics['test_manifest']}",
        f"Samples: {metrics['sample_count']}",
        f"Accuracy: {metrics['accuracy']:.6f}",
        "",
        "Per-class metrics:",
        classification_report(
            actual,
            predicted,
            labels=list(range(len(CLASS_NAMES))),
            target_names=CLASS_NAMES,
            zero_division=0,
            digits=6,
        ),
        "Confusion matrix (rows=actual, columns=predicted; order: "
        + ", ".join(CLASS_NAMES) + "):",
        json.dumps(matrix.tolist()),
        "",
        "Negative-source false-positive rates:",
    ]
    for values in fpr_by_source.values():
        text_report.append(
            f"{values['description']}: {values['false_positive_rate']:.6f} "
            f"({values['false_positives']}/{values['negative_images']})"
        )
    text_report.extend([
        "",
        "Macro F1: {:.6f}".format(metrics["macro_f1"]),
        "Weighted F1: {:.6f}".format(metrics["weighted_f1"]),
        "Decision rule: argmax; no threshold tuning.",
    ])
    (output_dir / "evaluation_report.txt").write_text(
        "\n".join(text_report) + "\n", encoding="utf-8"
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--threads", type=int, default=CPU_THREADS)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    if args.batch_size < 1 or args.threads < 1:
        parser.error("batch size and thread count must be positive")
    metrics = evaluate(args.batch_size, args.threads, args.output_dir)
    print("HELD-OUT TEST-SET RESULTS")
    print(f"Accuracy: {metrics['accuracy']:.6f}")
    print(f"Macro F1: {metrics['macro_f1']:.6f}")
    print(f"Weighted F1: {metrics['weighted_f1']:.6f}")
    print(f"Saved report and metrics to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
