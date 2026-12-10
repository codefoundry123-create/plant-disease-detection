"""Train the separate binary tomato-leaf validation detector on CPU."""

from __future__ import annotations

import argparse
import csv
import random
from datetime import datetime
from collections import Counter
from itertools import islice
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Subset

from .tomato_leaf_detector_config import (
    ARCHITECTURE,
    BATCH_SIZE,
    CLASS_NAMES,
    CHECKPOINT_PATH,
    CPU_THREADS,
    HISTORY_PATH,
    IMAGE_SIZE,
    RESULTS,
    SEED,
    TRAIN_CSV,
    VAL_CSV,
    WORKERS,
)
from .tomato_leaf_detector_dataset import (
    TomatoLeafDetectorDataset,
    make_source_balanced_sampler,
)
from .tomato_leaf_detector_model import (
    build_detector,
    checkpoint_metadata,
    set_training_mode,
)


def run_epoch(model, loader, criterion, optimizer=None, max_batches=None):
    training = optimizer is not None
    if training:
        set_training_mode(model)
    else:
        model.eval()
    total_loss = 0.0
    total = 0
    actual, predicted, sources = [], [], []
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        batches = loader if max_batches is None else islice(loader, max_batches)
        for images, labels, batch_sources in batches:
            images = images.to("cpu")
            labels = labels.to("cpu")
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total += batch_size
            actual.extend(labels.tolist())
            predicted.extend(logits.argmax(1).tolist())
            sources.extend(batch_sources)
    return total_loss / max(total, 1), actual, predicted, sources


def validation_metrics(actual, predicted, sources):
    macro_f1 = f1_score(actual, predicted, average="macro", zero_division=0)
    false_positive_rates = {}
    for source in ("plantvillage_non_tomato", "caltech101"):
        indices = [i for i, source_name in enumerate(sources) if source_name == source]
        negatives = [i for i in indices if actual[i] == 0]
        if not negatives:
            raise ValueError(f"Validation set contains no negative examples from {source}")
        false_positive_rates[source] = sum(predicted[i] == 1 for i in negatives) / len(negatives)
    worst_source_fpr = max(false_positive_rates.values())
    # Macro-F1 considers both classes; this penalty makes false acceptance of
    # either negative source directly reduce the checkpoint selection score.
    selection_score = macro_f1 - 0.25 * worst_source_fpr
    return {
        "macro_f1": macro_f1,
        "plantvillage_negative_fpr": false_positive_rates["plantvillage_non_tomato"],
        "caltech_negative_fpr": false_positive_rates["caltech101"],
        "worst_negative_source_fpr": worst_source_fpr,
        "selection_score": selection_score,
    }


def make_smoke_validation_subset(dataset, batch_size, max_batches, seed):
    """Build a deterministic, source-stratified validation subset for smoke tests."""
    group_keys = (
        ("plantvillage_tomato", "tomato_leaf"),
        ("plantvillage_non_tomato", "not_tomato_leaf"),
        ("caltech101", "not_tomato_leaf"),
    )
    grouped_indices = {key: [] for key in group_keys}
    for index, row in enumerate(dataset.rows):
        key = (row["source"], row["label"])
        if key in grouped_indices:
            grouped_indices[key].append(index)

    missing = [key for key, indices in grouped_indices.items() if not indices]
    if missing:
        raise ValueError(
            "Smoke-test validation is missing required source/class groups: "
            f"{missing}"
        )

    rng = random.Random(seed)
    for indices in grouped_indices.values():
        rng.shuffle(indices)

    target_size = min(len(dataset), batch_size * max_batches)
    selected = [grouped_indices[key].pop() for key in group_keys]
    while len(selected) < target_size:
        added = False
        for key in group_keys:
            if grouped_indices[key]:
                selected.append(grouped_indices[key].pop())
                added = True
                if len(selected) == target_size:
                    break
        if not added:
            break
    rng.shuffle(selected)
    return Subset(dataset, selected)


def write_history(rows, history_path=HISTORY_PATH, smoke_test=False):
    history_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "phase", "epoch", "train_loss", "val_loss", "val_macro_f1",
        "val_plantvillage_negative_fpr", "val_caltech_negative_fpr",
        "val_worst_negative_source_fpr", "val_selection_score",
    ]
    if smoke_test:
        fieldnames.extend(["evaluation_scope", "train_batches", "validation_batches"])
    with history_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def smoke_test_paths():
    """Return smoke-test paths without replacing an earlier smoke run."""
    smoke_models = CHECKPOINT_PATH.parent / "smoke_test"
    smoke_results = HISTORY_PATH.parent / "smoke_test"
    checkpoint_path = smoke_models / "tomato_leaf_detector_best.pth"
    history_path = smoke_results / "tomato_leaf_detector_history.csv"
    if checkpoint_path.exists() or history_path.exists():
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        checkpoint_path = smoke_models / f"tomato_leaf_detector_{run_id}.pth"
        history_path = smoke_results / f"tomato_leaf_detector_{run_id}.csv"
    return checkpoint_path, history_path


def fine_tuning_paths():
    """Return unique output paths for a fine-tuning experiment."""
    output_dir = CHECKPOINT_PATH.parent / "fine_tuning"
    history_dir = HISTORY_PATH.parent / "fine_tuning"
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    checkpoint_path = output_dir / f"tomato_leaf_detector_{run_id}.pth"
    history_path = history_dir / f"tomato_leaf_detector_{run_id}.csv"
    while checkpoint_path.exists() or history_path.exists():
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        checkpoint_path = output_dir / f"tomato_leaf_detector_{run_id}.pth"
        history_path = history_dir / f"tomato_leaf_detector_{run_id}.csv"
    return checkpoint_path, history_path


def load_initial_checkpoint(checkpoint_path, image_size):
    """Load and validate a detector checkpoint used for fine-tuning."""
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Initial checkpoint not found: {checkpoint_path}")
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except (OSError, RuntimeError, ValueError) as error:
        raise ValueError(f"Could not load checkpoint {checkpoint_path}: {error}") from error

    architecture = checkpoint.get("architecture")
    if not isinstance(architecture, dict):
        raise ValueError("Checkpoint is missing its architecture metadata")
    if architecture.get("name") != ARCHITECTURE:
        raise ValueError(
            f"Checkpoint architecture must be {ARCHITECTURE!r}, "
            f"got {architecture.get('name')!r}"
        )
    if architecture.get("num_classes") != len(CLASS_NAMES):
        raise ValueError(
            f"Checkpoint must contain {len(CLASS_NAMES)} classes, "
            f"got {architecture.get('num_classes')!r}"
        )
    if architecture.get("classifier_input_features") != 1280:
        raise ValueError(
            "Checkpoint classifier_input_features must be 1280 for MobileNetV2, "
            f"got {architecture.get('classifier_input_features')!r}"
        )
    if checkpoint.get("class_names") != CLASS_NAMES:
        raise ValueError(
            f"Checkpoint class_names must match {CLASS_NAMES!r}, "
            f"got {checkpoint.get('class_names')!r}"
        )
    checkpoint_image_size = checkpoint.get("image_size")
    if checkpoint_image_size is not None and checkpoint_image_size != image_size:
        raise ValueError(
            f"Checkpoint image_size is {checkpoint_image_size}, but --image-size is "
            f"{image_size}"
        )
    if not isinstance(checkpoint.get("model_state"), dict):
        raise ValueError("Checkpoint is missing its model_state")
    return checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head-epochs", type=int, default=5,
                        help="epochs with the pretrained backbone frozen")
    parser.add_argument("--fine-tune-epochs", type=int, default=0,
                        help="optional additional epochs for final backbone blocks")
    parser.add_argument("--fine-tune-last-blocks", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE)
    parser.add_argument("--threads", type=int, default=CPU_THREADS)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--fine-tune-lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--no-pretrained", action="store_true",
                        help="initialize MobileNetV2 without ImageNet weights")
    parser.add_argument(
        "--init-checkpoint", type=Path,
        help="existing detector checkpoint to initialize fine-tuning from",
    )
    parser.add_argument(
        "--fine-tune-only", action="store_true",
        help="skip head training and fine-tune weights loaded from --init-checkpoint",
    )
    parser.add_argument(
        "--smoke-test", action="store_true",
        help=("run a partial pipeline check using at most 20 training batches "
              "and 10 validation batches per epoch; results are not "
              "representative of final model performance"),
    )
    args = parser.parse_args()

    if args.head_epochs < 1 or args.fine_tune_epochs < 0:
        parser.error("--head-epochs must be >= 1 and --fine-tune-epochs must be >= 0")
    if args.fine_tune_epochs and args.fine_tune_last_blocks < 1:
        parser.error("fine-tuning requires --fine-tune-last-blocks >= 1")
    if args.fine_tune_only and args.init_checkpoint is None:
        parser.error("--fine-tune-only requires --init-checkpoint")
    if args.init_checkpoint is not None and not args.fine_tune_only:
        parser.error("--init-checkpoint currently requires --fine-tune-only")
    if args.fine_tune_only and args.fine_tune_epochs < 1:
        parser.error("--fine-tune-only requires --fine-tune-epochs >= 1")
    if args.smoke_test and args.fine_tune_only:
        parser.error("--smoke-test cannot be combined with --fine-tune-only")
    if args.batch_size < 1 or args.image_size < 1 or args.threads < 1:
        parser.error("batch size, image size, and thread count must be positive")

    checkpoint_path = CHECKPOINT_PATH
    history_path = HISTORY_PATH
    max_train_batches = None
    max_val_batches = None
    initial_checkpoint = None
    fine_tuning_from_checkpoint = False
    if args.smoke_test:
        checkpoint_path, history_path = smoke_test_paths()
        max_train_batches = 20
        max_val_batches = 10
        if args.batch_size != BATCH_SIZE:
            parser.error("--smoke-test requires --batch-size 8")
        if args.threads != CPU_THREADS:
            parser.error("--smoke-test requires --threads 2")
        print("SMOKE TEST: partial pipeline check; metrics are not representative "
              "of final model performance.")
    elif args.fine_tune_only:
        checkpoint_path, history_path = fine_tuning_paths()
        initial_checkpoint = load_initial_checkpoint(
            args.init_checkpoint, image_size=args.image_size
        )
        fine_tuning_from_checkpoint = True

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)

    train_ds = TomatoLeafDetectorDataset(
        TRAIN_CSV, training=True, image_size=args.image_size
    )
    val_ds = TomatoLeafDetectorDataset(
        VAL_CSV, training=False, image_size=args.image_size
    )
    val_loader_dataset = val_ds
    if args.smoke_test:
        val_loader_dataset = make_smoke_validation_subset(
            val_ds,
            batch_size=args.batch_size,
            max_batches=max_val_batches,
            seed=args.seed,
        )
    sampler = make_source_balanced_sampler(train_ds, args.seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=WORKERS,
        pin_memory=False,
    )
    val_loader = DataLoader(
        val_loader_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=WORKERS,
        pin_memory=False,
    )

    if fine_tuning_from_checkpoint:
        model = build_detector(
            pretrained=False,
            unfreeze_last_blocks=args.fine_tune_last_blocks,
        )
        try:
            model.load_state_dict(initial_checkpoint["model_state"])
        except RuntimeError as error:
            raise ValueError(
                "Initial checkpoint weights do not match the MobileNetV2 detector "
                f"architecture: {error}"
            ) from error
        print(
            "Fine-tuning initialized from "
            f"{Path(args.init_checkpoint)} with a fresh optimizer "
            "(optimizer state was not present in the checkpoint)."
        )
    else:
        model = build_detector(pretrained=not args.no_pretrained, unfreeze_last_blocks=0)
    model.to("cpu")
    if fine_tuning_from_checkpoint:
        trainable_names = [
            name for name, parameter in model.named_parameters()
            if parameter.requires_grad
        ]
        print(
            "Fine-tuning trainable parameter groups: classifier head and the last "
            f"{args.fine_tune_last_blocks} backbone blocks ({len(trainable_names)} tensors)."
        )
    history = []
    best_score = float("-inf")
    best_tiebreak_fpr = float("inf")
    best_macro_f1 = float("-inf")
    epochs = [] if fine_tuning_from_checkpoint else [
        ("head", args.head_epochs, args.head_lr, 0)
    ]
    if args.fine_tune_epochs and not fine_tuning_from_checkpoint:
        epochs.append(("fine_tune", args.fine_tune_epochs,
                       args.fine_tune_lr, args.fine_tune_last_blocks))
    if fine_tuning_from_checkpoint:
        epochs.append(("fine_tune", args.fine_tune_epochs,
                       args.fine_tune_lr, args.fine_tune_last_blocks))

    criterion = nn.CrossEntropyLoss()
    global_epoch = 0
    checkpoint_pretrained = (
        bool(initial_checkpoint.get("pretrained_weights"))
        if fine_tuning_from_checkpoint else not args.no_pretrained
    )
    for phase, phase_epochs, learning_rate, unfreeze_blocks in epochs:
        if phase == "fine_tune" and not fine_tuning_from_checkpoint:
            model = build_detector(
                pretrained=False,
                unfreeze_last_blocks=unfreeze_blocks,
            )
            # Carry the head-trained weights into the optional fine-tuning phase.
            model.load_state_dict(torch.load(checkpoint_path, map_location="cpu",
                                             weights_only=False)["model_state"])
        trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
        optimizer = torch.optim.Adam(trainable, lr=learning_rate)
        print(f"Phase {phase}: {phase_epochs} epoch(s), lr={learning_rate:g}, "
              f"trainable tensors={len(trainable)}")

        for phase_epoch in range(1, phase_epochs + 1):
            global_epoch += 1
            train_loss, _, _, _ = run_epoch(
                model, train_loader, criterion, optimizer, max_train_batches
            )
            val_loss, actual, predicted, sources = run_epoch(
                model, val_loader, criterion, max_batches=max_val_batches
            )
            metrics = validation_metrics(actual, predicted, sources)
            row = {
                "phase": phase,
                "epoch": global_epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_macro_f1": metrics["macro_f1"],
                "val_plantvillage_negative_fpr": metrics["plantvillage_negative_fpr"],
                "val_caltech_negative_fpr": metrics["caltech_negative_fpr"],
                "val_worst_negative_source_fpr": metrics["worst_negative_source_fpr"],
                "val_selection_score": metrics["selection_score"],
            }
            if args.smoke_test:
                row.update({
                    "evaluation_scope": "partial_smoke_test_not_representative",
                    "train_batches": max_train_batches,
                    "validation_batches": max_val_batches,
                })
            history.append(row)
            write_history(history, history_path, smoke_test=args.smoke_test)
            print(
                f"Epoch {global_epoch} | train_loss={train_loss:.4f} "
                f"val_loss={val_loss:.4f} macro_f1={metrics['macro_f1']:.4f} "
                f"PV_FPR={metrics['plantvillage_negative_fpr']:.4f} "
                f"Caltech_FPR={metrics['caltech_negative_fpr']:.4f} "
                f"selection={metrics['selection_score']:.4f}"
            )

            score = metrics["selection_score"]
            worst_fpr = metrics["worst_negative_source_fpr"]
            macro_f1 = metrics["macro_f1"]
            if (score > best_score or
                    (score == best_score and worst_fpr < best_tiebreak_fpr) or
                    (score == best_score and worst_fpr == best_tiebreak_fpr
                     and macro_f1 > best_macro_f1)):
                best_score = score
                best_tiebreak_fpr = worst_fpr
                best_macro_f1 = macro_f1
                metadata = checkpoint_metadata(
                    unfreeze_blocks,
                    args.image_size,
                    pretrained=checkpoint_pretrained,
                )
                checkpoint = {
                    **metadata,
                    "model_state": model.state_dict(),
                    "training": {
                        "seed": args.seed,
                        "phase": phase,
                        "epoch": global_epoch,
                        "validation_macro_f1": macro_f1,
                        "validation_worst_negative_source_fpr": worst_fpr,
                        "validation_selection_score": score,
                        "selection_criterion": (
                            "macro_f1 - 0.25 * max(PV_negative_FPR, Caltech_negative_FPR)"
                        ),
                    },
                }
                if fine_tuning_from_checkpoint:
                    checkpoint["training"].update({
                        "continuation_type": "weight_based_fine_tuning",
                        "initial_checkpoint": str(Path(args.init_checkpoint)),
                        "optimizer_state_resumed": False,
                    })
                if args.smoke_test:
                    checkpoint["training"].update({
                        "smoke_test": True,
                        "evaluation_scope": "partial_not_representative",
                        "train_batches": max_train_batches,
                        "validation_batches": max_val_batches,
                    })
                checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(checkpoint, checkpoint_path)

    print(f"Best validation selection score: {best_score:.4f}")
    print(f"Detector checkpoint: {checkpoint_path}")
    print(f"Training history: {history_path}")


if __name__ == "__main__":
    main()
