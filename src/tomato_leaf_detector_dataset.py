"""CSV-backed dataset and transforms for the binary detector."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset, WeightedRandomSampler
from torchvision import transforms

from .tomato_leaf_detector_config import (
    CLASS_NAMES,
    IMAGE_SIZE,
    NORMALIZE_MEAN,
    NORMALIZE_STD,
    ROOT,
)


def make_detector_transform(training: bool = False, image_size: int = IMAGE_SIZE):
    ops = [transforms.Resize((image_size, image_size))]
    if training:
        ops.extend([
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.08, contrast=0.08, saturation=0.08),
        ])
    ops.extend([
        transforms.ToTensor(),
        transforms.Normalize(NORMALIZE_MEAN, NORMALIZE_STD),
    ])
    return transforms.Compose(ops)


class TomatoLeafDetectorDataset(Dataset):
    """Load images lazily so the full image set is never held in RAM."""

    def __init__(self, csv_path: Path, training: bool = False,
                 image_size: int = IMAGE_SIZE):
        self.csv_path = Path(csv_path)
        if not self.csv_path.is_file():
            raise FileNotFoundError(f"Detector manifest not found: {self.csv_path}")
        with self.csv_path.open(newline="", encoding="utf-8") as stream:
            self.rows = list(csv.DictReader(stream))
        if not self.rows:
            raise ValueError(f"Detector manifest is empty: {self.csv_path}")
        self.class_to_idx = {name: index for index, name in enumerate(CLASS_NAMES)}
        self.transform = make_detector_transform(training, image_size)
        for row in self.rows:
            if row.get("label") not in self.class_to_idx:
                raise ValueError(f"Unknown detector label in {self.csv_path}: {row.get('label')}")
            if row.get("source") not in {
                "plantvillage_tomato", "plantvillage_non_tomato", "caltech101"
            }:
                raise ValueError(f"Unknown image source in {self.csv_path}: {row.get('source')}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image_path = Path(row["path"])
        if not image_path.is_absolute():
            image_path = ROOT / image_path
        with Image.open(image_path) as image_file:
            image = image_file.convert("RGB")
        return (
            self.transform(image),
            self.class_to_idx[row["label"]],
            row["source"],
        )


def make_source_balanced_sampler(dataset: TomatoLeafDetectorDataset, seed: int):
    """Balance positives against negatives and balance the two negative sources.

    Each sampled epoch assigns target probability 1/2 to tomato positives and
    1/4 to each negative source. The sampler uses replacement so the smaller
    Caltech-101 group can contribute equally without loading extra images.
    """
    strata = [
        ("plantvillage_tomato", "tomato_leaf"),
        ("plantvillage_non_tomato", "not_tomato_leaf"),
        ("caltech101", "not_tomato_leaf"),
    ]
    counts = Counter((row["source"], row["label"]) for row in dataset.rows)
    target_mass = {
        strata[0]: 0.50,
        strata[1]: 0.25,
        strata[2]: 0.25,
    }
    missing = [stratum for stratum in strata if counts[stratum] == 0]
    if missing:
        raise ValueError(f"Training data is missing required source/class groups: {missing}")

    weights = [
        target_mass[(row["source"], row["label"])]
        / counts[(row["source"], row["label"])]
        for row in dataset.rows
    ]
    return WeightedRandomSampler(
        weights=torch.as_tensor(weights, dtype=torch.double),
        num_samples=len(dataset),
        replacement=True,
        generator=torch.Generator().manual_seed(seed),
    )
