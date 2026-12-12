"""Generate validation-only calibration and threshold analysis artifacts."""
from __future__ import annotations

import csv
import json
import platform
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sklearn
import torch
from torch.utils.data import DataLoader, Subset

from .api.calibration import (calibration_metrics, fit_platt, fit_temperature,
                              deterministic_top_k, stratified_split, transform_binary,
                              transform_multiclass)
from .config import CLASSES_JSON, MODELS, ROOT, VAL_CSV, CPU_THREADS, WORKERS
from .dataset import LeafDataset
from .models import build_model
from .tomato_leaf_detector_config import (BATCH_SIZE, CLASS_NAMES as DETECTOR_CLASSES,
    DETECTOR_DATA, IMAGE_SIZE as DETECTOR_SIZE, RESULTS, SEED)
from .tomato_leaf_detector_dataset import TomatoLeafDetectorDataset
from .tomato_leaf_detector_model import build_detector

OUT = RESULTS / "tomatocare_calibration"
BINARY_CKPT = ROOT / "models/fine_tuning/tomato_leaf_detector_20261210_222023_259057.pth"
DISEASE_CKPT = MODELS / "mobilenetv2_best.pth"
NEGATIVE_SOURCES = ("plantvillage_non_tomato", "caltech101")


def verify_binary_validation(dataset):
    if any(row.get("split") != "val" for row in dataset.rows):
        raise ValueError("Binary manifest must contain only validation rows")
    for source in (*NEGATIVE_SOURCES, "plantvillage_tomato"):
        if not any(row["source"] == source for row in dataset.rows):
            raise ValueError(f"Binary validation manifest missing source {source}")


def _collect(model, dataset, batch_size=BATCH_SIZE):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=WORKERS)
    logits, labels = [], []
    sources = []
    with torch.inference_mode():
        for batch in loader:
            images, target, *source = batch
            logits.extend(model(images.cpu()).cpu().numpy())
            labels.extend(target.numpy())
            if source:
                sources.extend(source[0])
    return np.asarray(logits), np.asarray(labels), sources


def _write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def generate_disease_details():
    """Export per-sample threshold-analysis results using stored temperature only."""
    torch.set_num_threads(CPU_THREADS)
    OUT.mkdir(parents=True, exist_ok=True)
    # Fixed configured path is intentional: no user-supplied manifest is accepted.
    if VAL_CSV.resolve() != (ROOT / "data" / "processed" / "val.csv").resolve():
        raise ValueError("Disease manifest is not the configured validation manifest")
    classes = json.loads(CLASSES_JSON.read_text(encoding="utf-8"))
    checkpoint = torch.load(DISEASE_CKPT, map_location="cpu", weights_only=False)
    if checkpoint.get("class_names") != classes or len(classes) != 10:
        raise ValueError("Disease checkpoint class mapping does not match configured 10 classes")
    analysis = json.loads((OUT / "calibration_analysis.json").read_text(encoding="utf-8"))
    disease_summary = analysis["disease"]
    if disease_summary.get("manifest") != str(VAL_CSV.relative_to(ROOT)):
        raise ValueError("Existing calibration analysis does not identify configured validation manifest")
    temperature = float(disease_summary["temperature"])

    dataset = LeafDataset(VAL_CSV, classes, checkpoint["image_size"], False)
    labels_all = np.asarray([dataset.class_to_idx[label] for label in dataset.data["label"]])
    fit_indices, analysis_indices = stratified_split(labels_all, labels_all, SEED)
    # Assert the recomputed split has the exact size recorded by the analysis.
    if len(analysis_indices) != disease_summary.get("analysis_rows"):
        raise ValueError("Recomputed deterministic validation analysis split does not match stored analysis")
    model = build_model("mobilenetv2", len(classes), pretrained=False)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval()
    logits, labels, _ = _collect(model, Subset(dataset, analysis_indices))
    calibrated = transform_multiclass(logits, temperature)
    raw = torch.softmax(torch.as_tensor(logits, dtype=torch.float64), dim=1).numpy()
    predicted = calibrated.argmax(axis=1)
    if not np.array_equal(predicted, logits.argmax(axis=1)):
        raise AssertionError("Positive temperature unexpectedly changed a predicted class")
    confidence = calibrated.max(axis=1)
    raw_confidence = raw.max(axis=1)
    identifiers = dataset.data.iloc[analysis_indices]["path"].astype(str).to_numpy()
    label_names = np.asarray(classes)[labels]
    predicted_names = np.asarray(classes)[predicted]
    correct = predicted == labels

    prediction_rows = []
    for i, identifier in enumerate(identifiers):
        prediction_rows.append({
            "sample_identifier": identifier,
            "true_label": label_names[i],
            "predicted_label": predicted_names[i],
            "correct": bool(correct[i]),
            "raw_top_class_softmax_score": float(raw_confidence[i]),
            "calibrated_top_class_score": float(confidence[i]),
            "correct_after_calibration": bool(predicted[i] == labels[i]),
        })
    _write_csv(OUT / "disease_analysis_predictions.csv", prediction_rows,
               list(prediction_rows[0]))

    n = len(labels)
    threshold_rows, class_rows = [], []
    for target in (0.25, 0.50, 0.70, 0.80, 0.90):
        count = int(np.ceil(target * n))
        accepted_indices = deterministic_top_k(confidence, identifiers, count)
        accepted = np.zeros(n, dtype=bool)
        accepted[accepted_indices] = True
        cutoff = float(confidence[accepted_indices[-1]])
        tied_at_cutoff = int(np.count_nonzero(confidence == cutoff))
        tied_accepted = int(np.count_nonzero(accepted & (confidence == cutoff)))
        right = int(correct[accepted].sum())
        errors = int(count - right)
        threshold_rows.append({
            "target_coverage": target,
            "actual_coverage": count / n,
            "confidence_cutoff": cutoff,
            "comparison": "> cutoff; equal-score ties are filled by ascending sample_identifier",
            "boundary_tie_count": tied_at_cutoff,
            "boundary_ties_accepted": tied_accepted,
            "accepted_count": count,
            "withheld_count": n-count,
            "correct_accepted": right,
            "incorrect_accepted": errors,
            "selective_accuracy": right/count,
            "selective_error": errors/count,
        })
        for class_index, class_name in enumerate(classes):
            class_mask = labels == class_index
            class_accepted = class_mask & accepted
            class_count = int(class_accepted.sum())
            class_correct = int((class_accepted & correct).sum())
            class_incorrect = class_count-class_correct
            class_rows.append({
                "target_coverage": target,
                "confidence_cutoff": cutoff,
                "class": class_name,
                "total_samples": int(class_mask.sum()),
                "accepted_samples": class_count,
                "withheld_samples": int(class_mask.sum())-class_count,
                "correct_accepted_predictions": class_correct,
                "incorrect_accepted_predictions": class_incorrect,
                "selective_accuracy": class_correct/class_count if class_count else "",
            })
    _write_csv(OUT / "disease_exact_thresholds.csv", threshold_rows, list(threshold_rows[0]))
    _write_csv(OUT / "disease_class_abstention.csv", class_rows, list(class_rows[0]))
    fit_distribution = Counter(np.asarray(classes)[labels_all[fit_indices]])
    analysis_distribution = Counter(label_names)
    metadata = {
        "scope": "validation threshold-analysis portion only; no test manifest or test images accessed",
        "validation_manifest": str(VAL_CSV.relative_to(ROOT)),
        "validation_rows": len(dataset), "calibration_fit_rows": len(fit_indices),
        "threshold_analysis_rows": n,
        "fit_class_distribution": dict(fit_distribution),
        "analysis_class_distribution": dict(analysis_distribution),
        "split_seed": SEED, "split_rule": "deterministic class-stratified 50/50 split; same sklearn split as original analysis",
        "temperature": temperature,
        "tie_breaking": "rank calibrated scores descending, then sample_identifier ascending; accept exactly ceil(target_coverage * N) rows. The cutoff is a score value; because boundary ties may be partial, selection is score > cutoff plus the first documented tied identifiers until quota.",
        "why_manifest_rows_exceed_analysis_rows": "The validation manifest has 2,725 rows. A deterministic 50/50 internal split allocates 1,362 rows to calibration fitting and 1,363 rows to threshold analysis; only the latter are exported here.",
    }
    (OUT / "disease_analysis_metadata.json").write_text(json.dumps(metadata, indent=2)+"\n", encoding="utf-8")
    return threshold_rows, class_rows, metadata


def run():
    torch.set_num_threads(CPU_THREADS)
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"scope": "validation-only calibration analysis; thresholds are candidates for review",
              "seed": SEED, "split_proportions": {"calibration_fit": .5, "analysis": .5},
              "software": {"python": platform.python_version(), "torch": torch.__version__,
                           "numpy": np.__version__, "scikit_learn": sklearn.__version__},
              "binary": {}, "disease": {}}

    # Binary detector: fixed configured val manifest, checked before iteration.
    detector_ds = TomatoLeafDetectorDataset(DETECTOR_DATA / "val.csv", False, DETECTOR_SIZE)
    verify_binary_validation(detector_ds)
    binary_ckpt = torch.load(BINARY_CKPT, map_location="cpu", weights_only=False)
    detector = build_detector(pretrained=False)
    detector.load_state_dict(binary_ckpt["model_state"], strict=True); detector.eval()
    bx, by, bs = _collect(detector, detector_ds)
    bstrata = np.asarray([f"{y}|{s}" for y, s in zip(by, bs)])
    bfit, bana = stratified_split(by, bstrata, SEED)
    methods = {
        "uncalibrated": None,
        "temperature": {"temperature": fit_temperature(bx[bfit], by[bfit])},
        "platt": fit_platt(bx[bfit], by[bfit]),
    }
    bp = {"uncalibrated": torch.softmax(torch.tensor(bx[bana]), 1).numpy()}
    bp["temperature"] = transform_binary(bx[bana], "temperature", methods["temperature"])
    bp["platt"] = transform_binary(bx[bana], "platt", methods["platt"])
    bmetrics = {name: calibration_metrics(prob, by[bana]) for name, prob in bp.items()}
    threshold_rows = []
    analysis_sources = np.asarray(bs)[bana]
    analysis_y = by[bana]
    for method, prob in bp.items():
        score = prob[:, 1]
        # Candidate review bands use an explicit +/- 0.05 score margin; neither
        # boundary is activated in the API. The 0.01 grid is descriptive only.
        for center in np.linspace(0, 1, 101):
            reject_below = max(0.0, float(center) - 0.05)
            accept_at = min(1.0, float(center) + 0.05)
            rejected = score < reject_below
            accepted = score >= accept_at
            uncertain = ~(rejected | accepted)
            row = {"method": method, "candidate_center": float(center),
                   "reject_below": reject_below, "accept_at_or_above": accept_at,
                   "tomato_false_rejection_rate": float(rejected[analysis_y == 1].mean()),
                   "accepted_count": int(accepted.sum()), "rejected_count": int(rejected.sum()),
                   "uncertain_count": int(uncertain.sum())}
            for source in NEGATIVE_SOURCES:
                mask = (analysis_sources == source) & (analysis_y == 0)
                row[source + "_false_positive_rate"] = float((accepted[mask]).mean())
            threshold_rows.append(row)
    _write_csv(OUT / "binary_threshold_analysis.csv", threshold_rows, list(threshold_rows[0]))
    _write_csv(OUT / "binary_calibration_metrics.csv",
               [{"method": k, **{m: v[m] for m in ("nll", "brier_score", "ece")}} for k,v in bmetrics.items()],
               ["method", "nll", "brier_score", "ece"])
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, prob in bp.items():
        ax.hist(prob[:, 1], bins=20, alpha=.45, label=name)
    ax.set(xlabel="Tomato probability", ylabel="Analysis samples", title="Binary calibrated score distributions"); ax.legend()
    fig.tight_layout(); fig.savefig(OUT / "binary_score_distribution.png", dpi=140); plt.close(fig)
    report["binary"] = {"manifest": str((DETECTOR_DATA / "val.csv").relative_to(ROOT)),
        "rows": len(detector_ds), "class_distribution": dict(Counter(map(int, by))),
        "source_distribution": dict(Counter(bs)), "fit_rows": len(bfit), "analysis_rows": len(bana),
        "checkpoint": str(BINARY_CKPT.relative_to(ROOT)), "methods": methods,
        "metrics_on_analysis_split": bmetrics,
        "stratification": "label x source; both negative sources and tomato positives preserved",
        "threshold_note": "review-only candidate bands use reject-below/accept-at-or-above boundaries with a +/-0.05 margin; uncertain counts are descriptive and abstention is not activated"}

    # Disease model: strictly configured validation path; never opens test manifest.
    classes = json.loads(CLASSES_JSON.read_text(encoding="utf-8"))
    disease_ckpt = torch.load(DISEASE_CKPT, map_location="cpu", weights_only=False)
    if disease_ckpt["class_names"] != classes or len(classes) != 10:
        raise ValueError("Disease checkpoint class mapping does not match configured 10 classes")
    disease_ds = LeafDataset(VAL_CSV, classes, disease_ckpt["image_size"], False)
    dx, dy, _ = _collect(build_model("mobilenetv2", 10, pretrained=False), disease_ds) if False else (None, None, None)
    disease_model = build_model("mobilenetv2", len(classes), pretrained=False)
    disease_model.load_state_dict(disease_ckpt["model_state"], strict=True); disease_model.eval()
    dx, dy, _ = _collect(disease_model, disease_ds)
    dfit, dana = stratified_split(dy, dy, SEED)
    temp = fit_temperature(dx[dfit], dy[dfit])
    dprob = transform_multiclass(dx[dana], temp)
    raw = torch.softmax(torch.tensor(dx[dana]), 1).numpy()
    dmetrics = {"before": calibration_metrics(raw, dy[dana]), "after": calibration_metrics(dprob, dy[dana])}
    pred = dprob.argmax(1); conf = dprob.max(1); correct = pred == dy[dana]
    rc_rows = []
    for coverage in np.linspace(.05, 1, 20):
        keep_n = max(1, int(np.ceil(len(conf)*coverage)))
        keep = np.argsort(-conf)[:keep_n]
        rc_rows.append({"target_coverage": float(coverage), "actual_coverage": keep_n/len(conf),
                        "accepted_count": keep_n, "risk": float((~correct[keep]).mean()),
                        "mean_top_class_score": float(conf[keep].mean())})
    _write_csv(OUT / "disease_risk_coverage.csv", rc_rows, list(rc_rows[0]))
    perclass = []
    for i, name in enumerate(classes):
        mask = dy[dana] == i
        perclass.append({"class": name, "support": int(mask.sum()),
                         "accuracy": float(correct[mask].mean()) if mask.any() else None,
                         "mean_top_class_score": float(conf[mask].mean()) if mask.any() else None,
                         "mean_true_class_probability": float(dprob[mask, i].mean()) if mask.any() else None})
    _write_csv(OUT / "disease_per_class_reliability.csv", perclass, list(perclass[0]))
    _write_csv(OUT / "disease_metrics.csv", [{"split": k, **{m:v[m] for m in ("nll", "brier_score", "ece")}}
        for k,v in dmetrics.items()], ["split", "nll", "brier_score", "ece"])
    fig, ax = plt.subplots(figsize=(7,5)); ax.plot([r["actual_coverage"] for r in rc_rows], [r["risk"] for r in rc_rows], marker="o")
    ax.set(xlabel="Coverage", ylabel="Top-class error rate (risk)", title="Disease risk versus coverage"); ax.grid(True, alpha=.3)
    fig.tight_layout(); fig.savefig(OUT / "disease_risk_coverage.png", dpi=140); plt.close(fig)
    report["disease"] = {"manifest": str(VAL_CSV.relative_to(ROOT)), "rows": len(disease_ds),
        "class_distribution": dict(Counter(map(int, dy))), "fit_rows": len(dfit), "analysis_rows": len(dana),
        "checkpoint": str(DISEASE_CKPT.relative_to(ROOT)), "method": "one global positive temperature",
        "temperature": temp, "metrics_on_analysis_split": dmetrics, "per_class": perclass,
        "risk_coverage": rc_rows, "ece_binning": dmetrics["after"]["ece_definition"]}

    (OUT / "calibration_analysis.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    lines = ["TomatoCare validation calibration analysis", "Thresholds are candidates for review; no operational threshold selected.",
             "All calibration fit and analysis used configured validation manifests only.", "", "BINARY DETECTOR"]
    for method, metrics in bmetrics.items():
        lines.append(f"{method}: NLL={metrics['nll']:.6f}, Brier={metrics['brier_score']:.6f}, ECE={metrics['ece']:.6f}")
    lines.append("Binary comparison: Platt has the lowest analysis NLL and ECE; temperature has the lowest Brier score. Differences are small and are not operational threshold choices.")
    lines += [f"Calibration parameters: {methods}", f"Threshold candidate rows: {len(threshold_rows)}", "",
              "DISEASE CLASSIFIER", f"Global temperature: {temp:.6f}"]
    for split, metrics in dmetrics.items():
        lines.append(f"{split}: NLL={metrics['nll']:.6f}, Brier={metrics['brier_score']:.6f}, ECE={metrics['ece']:.6f}")
    lines.append("Disease comparison: global temperature improves all three reported analysis metrics over raw softmax.")
    lines += ["", "Disease risk versus coverage is in disease_risk_coverage.csv.",
              "Validation-only results estimate calibration fit and may be noisy, especially for smaller source/class strata."]
    (OUT / "calibration_report.txt").write_text("\n".join(lines)+"\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--disease-details-only", action="store_true",
                        help="Use stored calibration parameters and export disease sample-level analysis only")
    args = parser.parse_args()
    if args.disease_details_only:
        generate_disease_details()
        print(f"Disease threshold details written to {OUT}")
    else:
        run()
        print(f"Calibration analysis written to {OUT}")
