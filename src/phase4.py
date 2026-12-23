"""Verify mandatory architectures and produce the local Phase 4 report data."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import URLError
from uuid import uuid4

import torch
from torch import nn

from .experiment_log import ExperimentLog
from .init_project import ROOT
from .manifest_dataset import FrozenData, make_loader
from .model_factory import (
    MODEL_SPECS, WEIGHT_CACHE, TransferModel, _construct, build_model,
    checkpoint_payload, official_weights, optimizer_groups, parameter_counts, restore_model,
)
from .model_inspection import inspect_model

SEED = 42


def require(condition, description: str) -> None:
    if not condition:
        raise RuntimeError(description)


def update(model, images, labels, *, frozen: bool) -> dict:
    model.train()
    backbone = model.network.features if isinstance(model, TransferModel) else model.features
    classifier = model.classifier if isinstance(model, TransferModel) else model.head
    tracked = [layer for layer in backbone.modules() if isinstance(layer, nn.BatchNorm2d)]
    before = [(layer.running_mean.clone(), layer.running_var.clone(),
               layer.num_batches_tracked.clone()) for layer in tracked]
    backbone_weight = next(backbone.parameters())
    head_weight = classifier[-1].weight
    backbone_before = backbone_weight.detach().clone()
    head_before = head_weight.detach().clone()
    dropout = next(layer for layer in classifier.modules() if isinstance(layer, nn.Dropout))
    signal = torch.ones(4096, device=images.device)
    require(dropout.training and not torch.equal(dropout(signal.clone()), signal), "Training dropout inactive")
    groups = optimizer_groups(model, backbone_lr=0.0001, classifier_lr=0.001)
    require([group["name"] for group in groups] ==
            (["classifier"] if frozen else ["backbone", "classifier"]), "Optimizer groups mismatch")
    optimizer = torch.optim.AdamW(groups)
    optimizer.zero_grad(set_to_none=True)
    logits = model(images)
    require(logits.shape == (len(labels), 5) and torch.isfinite(logits).all(), "Invalid train logits")
    loss = nn.functional.cross_entropy(logits, labels)
    require(torch.isfinite(loss), "Nonfinite cross-entropy")
    loss.backward()
    for parameter in model.parameters():
        if parameter.requires_grad:
            require(parameter.grad is not None and torch.isfinite(parameter.grad).all(),
                    "Missing or nonfinite trainable gradient")
        else:
            require(parameter.grad is None, "Frozen parameter received a gradient")
    optimizer.step()
    require(not torch.equal(head_before, head_weight), "Classifier did not update")
    require(torch.equal(backbone_weight, backbone_before) == frozen, "Backbone update mismatch")
    for layer, (mean, variance, counter) in zip(tracked, before, strict=True):
        if frozen:
            require(not layer.training and torch.equal(layer.running_mean, mean)
                    and torch.equal(layer.running_var, variance)
                    and torch.equal(layer.num_batches_tracked, counter), "Frozen BatchNorm changed")
        else:
            require(layer.training and layer.num_batches_tracked.item() == counter.item() + 1,
                    "Unfrozen BatchNorm did not track the batch")
    model.eval()
    require(torch.equal(dropout(signal.clone()), signal), "Evaluation dropout active")
    return {"loss": loss.item(), "backbone_updated": not frozen, "classifier_updated": True,
            "batch_norm_verified": True, "dropout_verified": True, "optimizer_groups": [g["name"] for g in groups]}


def verify(model, real, device: str) -> dict:
    # Every device starts from the same pre-verification state.
    model = restore_model(checkpoint_payload(model)).to(device).eval()
    cases = []
    with torch.inference_mode():
        for batch in (1, 32):
            for size in (128, 160, 224):
                inputs = torch.zeros(batch, 3, size, size, device=device)
                logits = model(inputs)
                require(logits.shape == (batch, 5) and torch.isfinite(logits).all(),
                        f"Invalid logits for {device}, batch {batch}, size {size}")
                cases.append([batch, size])
    real_images, real_labels = real["image"].to(device), real["label"].to(device)
    with torch.inference_mode():
        logits = model(real_images)
        require(logits.shape == (len(real_labels), 5) and torch.isfinite(logits).all(),
                "Invalid real-data logits")
    results = {"synthetic_forward_cases": cases}
    if isinstance(model, TransferModel):
        model.set_backbone_trainable(False)
        results["frozen_real"] = update(model, real_images, real_labels, frozen=True)
        model.set_backbone_trainable(True)
    images = torch.randn(2, 3, 128, 128, device=device)
    labels = torch.tensor([0, 4], device=device)
    results["unfrozen_synthetic"] = update(model, images, labels, frozen=False)
    results["unfrozen_real"] = update(model, real_images, real_labels, frozen=False)
    with torch.inference_mode():
        expected = model(real_images)
        torch.testing.assert_close(model(real_images), expected, rtol=0, atol=0)
        with TemporaryDirectory(dir=ROOT / "local") as directory:
            path = Path(directory) / "model.pt"
            torch.save(checkpoint_payload(model), path)
            loaded = torch.load(path, map_location="cpu", weights_only=True)
            restored = restore_model(loaded).to(device).eval()
            torch.testing.assert_close(restored(real_images), expected, rtol=0, atol=0)
            results["checkpoint_bytes"] = path.stat().st_size
    return results


def load_for_verification(model_id, args):
    blocker = None
    try:
        model = build_model(model_id, download=args.download)
    except (FileNotFoundError, URLError, TimeoutError) as error:
        if not args.allow_missing_weights:
            raise
        blocker = str(error)
        model = _construct(model_id, dropout=None, cache=WEIGHT_CACHE,
                           download=False, use_imagenet=False)
    spec = MODEL_SPECS[model_id]
    if spec.weights is not None and blocker is None:
        path, digest = official_weights(spec.weights, WEIGHT_CACHE, download=False)
        official = torch.load(path, map_location="cpu", weights_only=True)
        require(model.model_metadata["weight_sha256"] == digest, "Unexpected source digest")
        require(all(torch.equal(value, official[f"features.{key}"])
                    for key, value in model.network.features.state_dict().items()),
                "Backbone tensors differ from the official checkpoint")
    return model, blocker


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Fetch only missing official weights")
    parser.add_argument("--allow-missing-weights", action="store_true",
                        help="Explicitly allow random architecture diagnostics when downloads fail")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    data = FrozenData()
    real = next(iter(make_loader(data.dataset("trashnet", "train", lineage=("P0",)), batch_size=2)))
    devices = ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)
    report = ROOT / "reports/phase4"
    report.mkdir(parents=True, exist_ok=True)
    ledger = ExperimentLog()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    summaries = {}
    shapes = {}
    for model_id in MODEL_SPECS:
        torch.manual_seed(SEED)
        model, blocker = load_for_verification(model_id, args)
        mode = "architecture_only_random" if blocker else model.model_metadata["initialization"]
        if blocker:
            print(f"{model_id}: official weights unavailable, architecture-only checks", flush=True)
        info = inspect_model(model, torch.zeros(1, 3, 224, 224))
        frozen = None
        if isinstance(model, TransferModel):
            model.set_backbone_trainable(False)
            frozen = parameter_counts(model)
            model.set_backbone_trainable(True)
        shapes[model_id] = {key: value.shape for key, value in model.state_dict().items()}
        config = {
            "purpose": "debugging_only", "model": model.model_metadata, "effective_initialization": mode,
            "seed": SEED, "devices": devices, "preprocessing": "P0",
            "backbone_lr": 0.0001, "classifier_lr": 0.001, "optimizer": "AdamW",
            "real_image_ids": real["metadata"]["image_id"],
        }
        run_id = ledger.start(
            seed=SEED, config_hash=hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
            dataset_hash=data.checksums["images.csv"], git_revision=revision,
            run_id=f"phase4-debug-{uuid4().hex}",
        )
        details = {"purpose": "debugging_only", "architecture_comparison": False,
                   "model_id": model_id, "effective_initialization": mode}
        try:
            verification = {}
            for device in devices:
                verification[device] = verify(model, real, device)
                print(f"{model_id}: {device} checks passed ({mode})", flush=True)
        except KeyboardInterrupt:
            ledger.finish(run_id, "interrupted", details=details)
            raise
        except Exception as error:
            ledger.finish(run_id, "failed", details={**details, "error": str(error)})
            raise
        ledger.finish(run_id, "completed", details={**details, "devices": devices})
        summaries[model_id] = {
            "run_id": run_id, "configuration": config, "effective_initialization": mode,
            "weight_blocker": blocker, "inspection": info,
            "frozen_backbone_counts": frozen, "verification": verification,
        }
    require(shapes["mobilenet_v3_small_pretrained"] == shapes["mobilenet_v3_small_scratch"],
            "MobileNetV3-Small architectures differ")
    require(data.checksums == FrozenData().checksums, "Frozen dataset artifacts changed")
    (report / "verification.json").write_text(
        json.dumps({"frozen_checksums": data.checksums, "models": summaries}, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
