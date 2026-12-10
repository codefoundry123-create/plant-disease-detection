import argparse
import csv
import json
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
from torch.utils.data import DataLoader
from .config import TEST_CSV, MODELS, RESULTS, ROOT, WORKERS, CPU_THREADS
from .dataset import LeafDataset
from .models import build_model

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["cnn", "mobilenetv2"], required=True)
    p.add_argument("--batch-size", type=int, default=8)
    a = p.parse_args()
    torch.set_num_threads(CPU_THREADS)
    path = MODELS / f"{a.model}_best.pth"
    if not path.exists():
        raise FileNotFoundError(f"Train model first: {path}")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    classes = ckpt["class_names"]
    ds = LeafDataset(TEST_CSV, classes, ckpt["image_size"], False)
    dl = DataLoader(ds, batch_size=a.batch_size, shuffle=False, num_workers=WORKERS)
    model = build_model(a.model, len(classes), pretrained=False)
    model.load_state_dict(ckpt["model_state"]); model.eval()
    actual, predicted = [], []
    with torch.no_grad():
        for x, y in dl:
            predicted.extend(model(x).argmax(1).tolist())
            actual.extend(y.tolist())
    label_ids = list(range(len(classes)))
    report_dict = classification_report(
        actual, predicted, labels=label_ids, target_names=classes,
        output_dict=True, zero_division=0,
    )
    report_text = classification_report(
        actual, predicted, labels=label_ids, target_names=classes,
        zero_division=0,
    )
    matrix = confusion_matrix(actual, predicted, labels=label_ids)
    output_dir = RESULTS / "tomatocare_evaluation" / "disease_classifier"
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata = {
        "evaluation_scope": "held-out 10-class test set",
        "checkpoint": path.name,
        "test_manifest": str(TEST_CSV.relative_to(ROOT)),
        "sample_count": len(actual),
        "class_order": classes,
    }
    detailed_metrics = {
        **metadata,
        "model": a.model,
        "accuracy": accuracy_score(actual, predicted),
        "per_class": {
            class_name: {
                "precision": report_dict[class_name]["precision"],
                "recall": report_dict[class_name]["recall"],
                "f1_score": report_dict[class_name]["f1-score"],
                "support": int(report_dict[class_name]["support"]),
            }
            for class_name in classes
        },
        "macro_f1": report_dict["macro avg"]["f1-score"],
        "weighted_f1": report_dict["weighted avg"]["f1-score"],
        "confusion_matrix": {
            "rows_actual_columns_predicted": matrix.tolist(),
            "class_order": classes,
        },
    }
    human_report = (
        "Tomato disease classifier evaluation\n"
        "Evaluation scope: HELD-OUT TEST SET\n"
        f"Checkpoint: {path.name}\n"
        f"Test manifest: {metadata['test_manifest']}\n"
        f"Sample count: {len(actual)}\n"
        f"Class order (index order): {', '.join(classes)}\n\n"
        f"Accuracy: {detailed_metrics['accuracy']:.6f}\n\n"
        f"{report_text}\n"
        "Confusion matrix (rows=actual, columns=predicted; class order as above):\n"
        f"{matrix.tolist()}\n"
    )
    print(human_report)
    (output_dir / f"{a.model}_report.txt").write_text(human_report, encoding="utf-8")
    (output_dir / f"{a.model}_metrics.json").write_text(
        json.dumps(detailed_metrics, indent=2) + "\n", encoding="utf-8"
    )
    with (output_dir / f"{a.model}_per_class_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(["class", "precision", "recall", "f1_score", "support"])
        for class_name in classes:
            values = detailed_metrics["per_class"][class_name]
            writer.writerow([
                class_name, values["precision"], values["recall"],
                values["f1_score"], values["support"],
            ])
    with (output_dir / f"{a.model}_confusion_matrix.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(["actual\\predicted", *classes])
        for class_name, row in zip(classes, matrix.tolist()):
            writer.writerow([class_name, *row])
    fig, ax = plt.subplots(figsize=(max(8, len(classes)), max(6, len(classes) * 0.65)))
    ConfusionMatrixDisplay(matrix, display_labels=classes).plot(ax=ax, xticks_rotation=90, colorbar=False)
    fig.tight_layout()
    fig.savefig(output_dir / f"{a.model}_confusion_matrix.png", dpi=140)
    plt.close(fig)
    print("Saved evaluation results to", output_dir)

if __name__ == "__main__":
    main()
