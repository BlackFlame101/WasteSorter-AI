"""Five-class model construction, signed-off weight sources and checkpoint recovery."""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from urllib.parse import urlparse

import torch
from torch import nn
import torchvision
from torchvision import models
from torchvision.models import WeightsEnum

from .acquire_datasets import sha256
from .init_project import ROOT
from .manifest_dataset import CLASS_NAMES
from .waste_cnn import WasteCNN

WEIGHT_CACHE = ROOT / "local/torch-weights"


@dataclass(frozen=True)
class ModelSpec:
    builder: Callable
    weights: WeightsEnum | None = None

    @property
    def initialization(self) -> str:
        return "imagenet" if self.weights is not None else "random"


MODEL_SPECS = {
    "waste_cnn": ModelSpec(WasteCNN),
    "mobilenet_v3_small_pretrained": ModelSpec(
        models.mobilenet_v3_small, models.MobileNet_V3_Small_Weights.IMAGENET1K_V1),
    "mobilenet_v3_large_pretrained": ModelSpec(
        models.mobilenet_v3_large, models.MobileNet_V3_Large_Weights.IMAGENET1K_V2),
    "efficientnet_b0_pretrained": ModelSpec(
        models.efficientnet_b0, models.EfficientNet_B0_Weights.IMAGENET1K_V1),
    "mobilenet_v3_small_scratch": ModelSpec(models.mobilenet_v3_small),
}


def official_weights(weights: WeightsEnum, cache: Path, *, download: bool) -> tuple[Path, str]:
    filename = Path(urlparse(weights.url).path).name
    path = cache / filename
    prefix = path.stem.rsplit("-", 1)[1]
    if not path.is_file():
        if not download:
            raise FileNotFoundError(f"Official weights absent at {path}. Source: {weights.url}")
        cache.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(weights.url, str(path), hash_prefix=prefix)
    digest = sha256(path)
    if not digest.startswith(prefix):
        raise ValueError(f"SHA-256 prefix mismatch for official weights: {path}")
    return path, digest


class TransferModel(nn.Module):
    class_names = CLASS_NAMES

    def __init__(self, network: nn.Module):
        super().__init__()
        self.network = network
        self.backbone_frozen = False

    @property
    def classifier(self) -> nn.Sequential:
        return self.network.classifier

    def set_backbone_trainable(self, trainable: bool) -> None:
        self.backbone_frozen = not trainable
        self.network.features.requires_grad_(trainable)
        if not trainable:
            for parameter in self.network.features.parameters():
                parameter.grad = None
        self.train(self.training)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.backbone_frozen:
            self.network.features.eval()
        return self

    def forward(self, images):
        return self.network(images)


def _construct(model_id: str, *, dropout: float | None,
               cache: Path, download: bool, use_imagenet: bool) -> nn.Module:
    try:
        spec = MODEL_SPECS[model_id]
    except KeyError:
        raise ValueError(f"Unknown WasteSort model ID: {model_id}") from None
    if dropout is not None and not 0 <= dropout < 1:
        raise ValueError("Dropout must be in [0, 1)")
    metadata = {
        "model_id": model_id, "initialization": spec.initialization,
        "weight_id": str(spec.weights) if spec.weights else None,
        "weight_url": spec.weights.url if spec.weights else None,
        "weight_sha256": None, "torchvision_version": torchvision.__version__,
        "class_names": CLASS_NAMES, "dropout_override": dropout,
    }
    if model_id == "waste_cnn":
        if dropout is not None:
            raise ValueError("WasteCNN V1 keeps the established dropout of 0.3")
        model = spec.builder()
    else:
        network = spec.builder(weights=None)
        if spec.weights is not None and use_imagenet:
            path, metadata["weight_sha256"] = official_weights(spec.weights, cache, download=download)
            network.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
        final = network.classifier[-1]
        network.classifier[-1] = nn.Linear(final.in_features, len(CLASS_NAMES))
        if dropout is not None:
            for layer in network.classifier:
                if isinstance(layer, nn.Dropout):
                    layer.p = dropout
        model = TransferModel(network)
    model.model_metadata = metadata
    return model


def build_model(model_id: str, *, dropout: float | None = None, cache: Path = WEIGHT_CACHE,
                download: bool = False) -> nn.Module:
    """Build a fresh CPU model. Pretrained IDs require verified official weights."""
    return _construct(model_id, dropout=dropout, cache=cache, download=download, use_imagenet=True)


def checkpoint_payload(model: nn.Module) -> dict:
    return {
        "metadata": dict(model.model_metadata),
        "state_dict": model.state_dict(),
        "backbone_frozen": getattr(model, "backbone_frozen", False),
    }


def restore_model(payload: dict) -> nn.Module:
    """Rebuild a complete state dict without consulting pretrained caches."""
    metadata = payload["metadata"]
    model = _construct(metadata["model_id"], dropout=metadata["dropout_override"],
                       cache=WEIGHT_CACHE, download=False, use_imagenet=False)
    for field in ("class_names", "initialization", "weight_id"):
        if model.model_metadata[field] != metadata[field]:
            raise ValueError(f"Incompatible model checkpoint metadata: {field}")
    model.load_state_dict(payload["state_dict"], strict=True)
    model.model_metadata = dict(metadata)
    if isinstance(model, TransferModel):
        model.set_backbone_trainable(not payload["backbone_frozen"])
    return model


def parameter_counts(model: nn.Module) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable, "frozen": total - trainable}


def optimizer_groups(model: nn.Module, *, backbone_lr: float, classifier_lr: float) -> list[dict]:
    backbone, classifier = (
        (model.network.features, model.classifier) if isinstance(model, TransferModel)
        else (model.features, model.head)
    )
    groups = []
    for name, module, lr in (("backbone", backbone, backbone_lr),
                             ("classifier", classifier, classifier_lr)):
        parameters = [p for p in module.parameters() if p.requires_grad]
        if parameters:
            groups.append({"name": name, "params": parameters, "lr": lr})
    return groups
