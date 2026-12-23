"""Validation and inference Grad-CAM with reversible P2 geometry."""
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F


def target_layer(model):
    name = model.model_metadata["model_id"]
    if name == "waste_cnn":
        return model.features.block4.conv, "features.block4.conv"
    if name == "mobilenet_v3_large_pretrained":
        return model.network.features[-1][0], "network.features.16.0"
    raise ValueError("Grad-CAM supports the frozen WasteCNN and MobileNetV3-Large")


def normalize_heatmap(values):
    if not torch.isfinite(values).all():
        return torch.zeros_like(values), "nonfinite"
    maximum = values.max()
    if maximum <= 0:
        return torch.zeros_like(values), "zero"
    return values / maximum, "ok"


def gradcam(model, batch, target=None):
    if batch.shape != (1, 3, 224, 224) or model.training:
        raise ValueError("Grad-CAM requires an evaluation model and one P2 image")
    if target is not None and (type(target) is not int or not 0 <= target < 5):
        raise ValueError("Grad-CAM target must be a frozen class index 0–4")
    layer, name = target_layer(model)
    activations = []
    handle = layer.register_forward_hook(lambda module, inputs, output: activations.append(output))
    try:
        with torch.inference_mode(False), torch.enable_grad():
            image = batch.detach().clone().requires_grad_(True)
            logits = model(image)
            index = int(logits.argmax(1).item()) if target is None else target
            activation, = activations
            gradient, = torch.autograd.grad(logits[0, index], activation)
            cam = (gradient.mean(dim=(2, 3), keepdim=True) * activation).sum(1).relu()
            heatmap, status = normalize_heatmap(cam.detach())
    finally:
        handle.remove()
    return heatmap.cpu(), {"status": status, "target_class_index": index, "layer": name}


def unletterbox(heatmap, original_size, size=224):
    width, height = original_size
    scale = size / max(width, height)
    rw, rh = (max(1, round(side * scale)) for side in (width, height))
    top, left = (size - rh) // 2, (size - rw) // 2
    canvas = F.interpolate(heatmap[:, None], (size, size), mode="bilinear", align_corners=False)
    crop = canvas[:, :, top:top + rh, left:left + rw]
    return F.interpolate(crop, (height, width), mode="bilinear", align_corners=False)[0, 0].numpy()


def overlay(image, heatmap, status):
    if status != "ok":
        return image.copy()
    values = unletterbox(heatmap, image.size).clip(0, 1)
    rgb = np.asarray(image, dtype=np.float64)
    hot = np.stack((np.full_like(values, 255), 140 * (1 - values), 40 * (1 - values)), axis=-1)
    alpha = .65 * values[..., None]
    return Image.fromarray(np.round(rgb * (1 - alpha) + hot * alpha).astype(np.uint8))
