"""MobileNetV2 model definition for binary tomato-leaf validation."""

from __future__ import annotations

import torch.nn as nn
from torchvision import models

from .tomato_leaf_detector_config import CLASS_NAMES


WEIGHTS_NAME = "MobileNet_V2_Weights.IMAGENET1K_V2"


def build_detector(pretrained: bool = True, unfreeze_last_blocks: int = 0):
    """Build MobileNetV2 and replace its classifier with a two-class head.

    The feature extractor is frozen by default. ``unfreeze_last_blocks`` is
    reserved for the optional lower-learning-rate fine-tuning phase.
    """
    weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v2(weights=weights)
    model.classifier[1] = nn.Linear(model.last_channel, len(CLASS_NAMES))

    block_count = len(model.features)
    if not 0 <= unfreeze_last_blocks <= block_count:
        raise ValueError(f"unfreeze_last_blocks must be between 0 and {block_count}")
    for parameter in model.features.parameters():
        parameter.requires_grad = False
    for parameter in model.classifier.parameters():
        parameter.requires_grad = True
    if unfreeze_last_blocks:
        for block in model.features[-unfreeze_last_blocks:]:
            for parameter in block.parameters():
                parameter.requires_grad = True
    return model


def set_training_mode(model) -> None:
    """Train enabled blocks while keeping frozen BatchNorm statistics fixed."""
    model.train()
    for block in model.features:
        if not any(parameter.requires_grad for parameter in block.parameters()):
            block.eval()


def checkpoint_metadata(
    unfreeze_last_blocks: int = 0,
    image_size: int = 160,
    pretrained: bool = True,
) -> dict:
    """Return preprocessing and architecture metadata saved with checkpoints."""
    return {
        "architecture": {
            "name": "mobilenet_v2",
            "num_classes": len(CLASS_NAMES),
            "classifier_input_features": 1280,
        },
        "class_names": list(CLASS_NAMES),
        "image_size": image_size,
        "normalization": {
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
        },
        "pretrained_weights": WEIGHTS_NAME if pretrained else None,
        "unfreeze_last_blocks": unfreeze_last_blocks,
    }
