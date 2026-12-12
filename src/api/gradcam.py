"""Grad-CAM generation for the TomatoCare MobileNetV2 classifiers."""

from __future__ import annotations

import base64
from io import BytesIO

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def generate_gradcam(
    model: torch.nn.Module,
    input_tensor: torch.Tensor,
    class_index: int | None,
    output_size: tuple[int, int],
) -> tuple[torch.Tensor, np.ndarray, int]:
    """Return logits and an input-sized normalized CAM without updating weights."""
    model.eval()
    target_layer = model.features[-1]
    activations: dict[str, torch.Tensor] = {}
    gradients: dict[str, torch.Tensor] = {}
    handles = []

    def save_activation(_module, _inputs, output):
        activations["value"] = output
        handles.append(
            output.register_hook(lambda gradient: gradients.__setitem__("value", gradient))
        )

    handles.append(target_layer.register_forward_hook(save_activation))
    try:
        # Enable autograd only for the activation gradients used by Grad-CAM.
        with torch.enable_grad():
            model_input = input_tensor.detach().to("cpu").requires_grad_(True)
            logits = model(model_input)
            if "value" not in activations:
                raise RuntimeError("Grad-CAM target layer did not produce activations")
            if class_index is None:
                class_index = int(logits[0].argmax().item())
            if class_index < 0 or class_index >= logits.shape[1]:
                raise ValueError(f"Grad-CAM class index is out of range: {class_index}")
            target_score = logits[0, class_index]
            activation = activations["value"]
            torch.autograd.grad(
                target_score,
                activation,
                retain_graph=False,
                create_graph=False,
            )
            activation_gradient = gradients.get("value")
            if activation_gradient is None:
                raise RuntimeError("Grad-CAM target layer did not receive gradients")

        # Spatially average gradients to get one importance weight per channel.
        channel_weights = activation_gradient.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((channel_weights * activation).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=output_size, mode="bilinear", align_corners=False)
        cam = torch.nan_to_num(cam[0, 0], nan=0.0, posinf=0.0, neginf=0.0)
        maximum = cam.max()
        if maximum.item() > 0:
            cam = cam / maximum
        heatmap = cam.detach().clamp(0, 1).cpu().numpy().astype(np.float32)
        return logits.detach(), heatmap, class_index
    finally:
        for handle in handles:
            handle.remove()


def make_overlay_png_base64(image: Image.Image, heatmap: np.ndarray) -> str:
    """Colorize and blend a normalized heatmap, returning a base64 PNG string."""
    original = image.convert("RGB")
    if heatmap.shape != (original.height, original.width):
        raise ValueError("Heatmap dimensions must match the original image")
    heatmap_u8 = np.clip(heatmap * 255.0, 0, 255).astype(np.uint8)
    colored_bgr = cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_JET)
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)
    colored_image = Image.fromarray(colored_rgb)
    overlay = Image.blend(original, colored_image, alpha=0.4)
    buffer = BytesIO()
    overlay.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")

