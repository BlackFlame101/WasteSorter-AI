"""Report leaf-layer shapes, parameter storage, and Conv/Linear compute."""

import torch
from torch import nn


def inspect_model(model: nn.Module, sample: torch.Tensor) -> dict:
    """Count Conv2d and Linear MACs for the entire supplied batch."""
    layers, hooks = [], []
    modes = [(module, module.training) for module in model.modules()]

    def capture(name):
        def hook(layer, inputs, output):
            parameters = tuple(layer.parameters(recurse=False))
            macs = 0
            if isinstance(layer, nn.Conv2d):
                macs = output.numel() * (layer.in_channels // layer.groups)
                macs *= layer.kernel_size[0] * layer.kernel_size[1]
            elif isinstance(layer, nn.Linear):
                macs = output.numel() * layer.in_features
            layers.append({
                "name": name, "type": type(layer).__name__, "input": list(inputs[0].shape),
                "output": list(output.shape),
                "trainable_parameters": sum(p.numel() for p in parameters if p.requires_grad),
                "total_parameters": sum(p.numel() for p in parameters),
                "parameter_bytes": sum(p.numel() * p.element_size() for p in parameters),
                "macs": macs, "flops": 2 * macs,
            })
        return hook

    try:
        model.eval()
        for name, layer in model.named_modules():
            if not any(layer.children()):
                hooks.append(layer.register_forward_hook(capture(name or "<root>")))
        with torch.inference_mode():
            output = model(sample)
    finally:
        for hook in hooks:
            hook.remove()
        for layer, mode in modes:
            layer.training = mode

    parameters = tuple(model.parameters())
    macs = sum(layer["macs"] for layer in layers)
    return {
        "input": list(sample.shape), "output": list(output.shape),
        "trainable_parameters": sum(p.numel() for p in parameters if p.requires_grad),
        "total_parameters": sum(p.numel() for p in parameters),
        "parameter_bytes": sum(p.numel() * p.element_size() for p in parameters),
        "buffer_bytes": sum(b.numel() * b.element_size() for b in model.buffers()),
        "macs": macs, "flops": 2 * macs, "layers": layers,
        "compute_convention": "Conv2d and Linear dot products only. One MAC equals two FLOPs.",
    }
