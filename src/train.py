"""Shared WasteSort training CLI with validation and epoch-boundary recovery."""

import argparse
import hashlib
import json
import os
import random
import subprocess
import time
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
import yaml

from .acquire_datasets import sha256
from .adaptation_data import Exposure, adaptation_inputs
from .experiment_log import ExperimentLog
from .init_project import MANIFEST, ROOT
from .manifest_dataset import CLASS_NAMES, FrozenData, make_loader
from .model_factory import (
    MODEL_SPECS, TransferModel, build_model, checkpoint_payload, optimizer_groups, restore_model,
)
from .preprocessing import load_settings
from .training_checkpoint import atomic_write, capture_rng, restore_rng, save_checkpoint
from .training_metrics import EpochMetrics, make_loss

CATEGORIES = {"debugging", "preprocessing", "hyperparameter_search", "final", "domain_adaptation"}
VALIDATION_DOMAINS = {"trashnet", "realwaste"}


def config_from(path: Path) -> dict:
    base = yaml.safe_load((ROOT / "configs/training.yaml").read_text())
    requested = yaml.safe_load(path.read_text(encoding="utf-8"))
    return {
        "seed": base["exploration_seed"], "batch_size": base["batch_size"], "workers": 0,
        "patience": base["early_stopping_patience"], "weight_decay": base["weight_decay"],
        "device": "auto", "amp": True, "amp_initial_scale": 65536.0, "strict_determinism": False, "augment": True,
        "threads": 2, "loss": "cross_entropy", "smoothing": 0.1, "dropout": None,
        "scheduler": {"kind": "none"}, "preprocessing_settings": load_settings(),
        **requested,
    }


def config_hash(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def dump_json(path: Path, value: dict | list) -> None:
    data = (json.dumps(value, indent=2, allow_nan=False) + "\n").encode()
    atomic_write(path, lambda stream: stream.write(data))


def resolve_device(name: str) -> torch.device:
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if name == "auto" else name)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Select cpu, cuda, or auto.")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable.")
        return torch.device("cuda", torch.cuda.current_device() if device.index is None else device.index)
    return device


def seed_everything(config: dict) -> None:
    seed = config["seed"]
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    torch.set_num_threads(config["threads"])
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(config["strict_determinism"])


def select_debug_subset(dataset, count: int | None, seed: int) -> None:
    if count is None:
        return
    if type(count) is not int or count < 1:
        raise ValueError("samples_per_class must be a positive integer.")
    rng = random.Random(seed)
    dataset.rows = [row for label in range(len(CLASS_NAMES))
                    for row in rng.sample([sample for sample in dataset.rows
                                           if int(sample["class_id"]) == label], count)]


def make_inputs(config: dict, data: FrozenData, device: torch.device):
    if config["category"] not in CATEGORIES:
        raise ValueError("Unknown experiment category.")
    if "adaptation" in config and config["category"] in {"domain_adaptation", "debugging"}:
        return adaptation_inputs(config, data, device)
    if config["category"] == "domain_adaptation":
        raise ValueError("Domain adaptation requires a frozen Phase 7 configuration.")
    selection = config["train"]
    if "split" in selection or any("split" in value for value in config["validation"].values()):
        raise ValueError("Training and validation splits are determined by their domain and role.")
    domain = selection["domain"]
    split = "adaptation" if domain == "realwaste" else "train"
    options = {"lineage": tuple(config["preprocessing"]), "settings": config["preprocessing_settings"]}
    training = data.dataset(domain, split, fraction=selection.get("fraction"),
                            training=True, **options)
    # Keep training-mode shuffling even when the debug run disables augmentation.
    training.transform.training = config["augment"]
    select_debug_subset(training, selection.get("samples_per_class"), config["seed"])
    loader_options = {"batch_size": config["batch_size"], "workers": config["workers"],
                      "seed": config["seed"], "device": str(device)}
    train_loader = make_loader(training, **loader_options)
    domains = config["validation"]
    if not domains or not set(domains) <= VALIDATION_DOMAINS or (config["monitor"] not in domains and config["monitor"] != "mean_macro_f1"):
        raise ValueError("Select a validation monitor among the configured TrashNet and RealWaste validations.")
    if config["monitor"] == "mean_macro_f1" and set(domains) != VALIDATION_DOMAINS:
        raise ValueError("Mean macro F1 requires both validation domains.")
    validators = {}
    for name, selection in domains.items():
        dataset = data.dataset(name, "validation", **options)
        select_debug_subset(dataset, selection.get("samples_per_class"), config["seed"])
        validators[name] = make_loader(dataset, **loader_options)
    return train_loader, validators


def set_stage(model, stage: dict, config: dict):
    if stage["mode"] not in {"frozen", "full"}:
        raise ValueError("Training mode must be frozen or full.")
    if isinstance(model, TransferModel):
        model.set_backbone_trainable(stage["mode"] == "full")
    elif stage["mode"] == "frozen":
        raise ValueError("WasteCNN uses full-network training.")
    groups = optimizer_groups(model, backbone_lr=stage["backbone_lr"],
                              classifier_lr=stage["classifier_lr"])
    optimizer = torch.optim.AdamW(groups, weight_decay=config["weight_decay"])
    settings = config["scheduler"]
    kind = settings["kind"]
    if kind == "none":
        scheduler = None
    elif kind == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=settings["step_size"], gamma=settings["gamma"])
    elif kind == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=settings["factor"], patience=settings["patience"],
            threshold=0.0, threshold_mode="abs")
    else:
        raise ValueError(f"Unsupported scheduler: {kind}")
    return optimizer, scheduler


def run_epoch(model, loader, criterion, device, *, optimizer=None, scaler=None, amp=False,
              progress=None, exposure=None) -> dict:
    training = optimizer is not None
    model.train(training)
    metrics = EpochMetrics()
    steps, skipped = 0, 0
    with torch.set_grad_enabled(training):
        for index, batch in enumerate(loader, 1):
            images = batch["image"].to(device, non_blocking=amp)
            labels = batch["label"].to(device, non_blocking=amp)
            retry = 0
            if exposure is not None and amp:
                # Restore stochastic and running-buffer state before replaying a skipped AMP step.
                rng = torch.cuda.get_rng_state(device)
                buffers = [(buffer, buffer.clone()) for buffer in model.buffers()]
            while True:
                if training:
                    optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                    logits = model(images)
                    loss = criterion(logits, labels)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite cross-entropy loss.")
                if not training:
                    break
                scale_before = scaler.get_scale() if amp else 1.0
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                if not amp or scaler.get_scale() >= scale_before:
                    steps += 1
                    break
                skipped += 1
                if exposure is None:
                    break
                retry += 1
                if retry == 8:
                    raise FloatingPointError("Adaptation AMP could not complete a fixed-budget update.")
                torch.cuda.set_rng_state(rng, device)
                for buffer, original in buffers:
                    buffer.copy_(original)
            if exposure is not None:
                exposure.observe(index, batch["metadata"], retry)
            denominator = (len(labels) if criterion.weight is None
                           else criterion.weight[labels].sum().item())
            metrics.add(labels, logits, loss.item(), denominator)
            if progress:
                progress(index, metrics.loss_sum / metrics.denominator)
    result = metrics.result()
    if training:
        result.update(optimizer_steps=steps, amp_skipped_steps=skipped)
    if exposure is not None:
        if steps != len(loader):
            raise RuntimeError("Adaptation optimizer budget differs from its batch plan")
        result["exposures"] = exposure.summary()
    return result


def selection_score(validation: dict, monitor: str) -> float:
    if monitor == "mean_macro_f1":
        return (validation["trashnet"]["macro_f1"] + validation["realwaste"]["macro_f1"]) / 2
    return validation[monitor]["macro_f1"]


def learning_curves(path: Path, history: list, monitor: str) -> None:
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "local/matplotlib"))
    from matplotlib import pyplot as plt

    figure, (loss, score) = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    epochs = [row["epoch"] for row in history]
    loss.plot(epochs, [row["train"]["loss"] for row in history], label="Train")
    for domain in history[0]["validation"]:
        loss.plot(epochs, [row["validation"][domain]["loss"] for row in history], label=domain)
    score.plot(epochs, [selection_score(row["validation"], monitor) for row in history],
               label=monitor)
    loss.set(xlabel="Epoch", ylabel="Cross-entropy")
    score.set(xlabel="Epoch", ylabel="Macro F1", ylim=(0, 1))
    loss.legend()
    score.legend()
    try:
        atomic_write(path, lambda stream: figure.savefig(stream, format="png", dpi=145))
    finally:
        plt.close(figure)


def fit(config: dict, data: FrozenData, attempt: Path, run_id: str, frozen_hash: str,
        *, resume: dict | None = None, stop_after: int | None = None) -> tuple[dict, bool]:
    device = resolve_device(config["device"])
    amp = config["amp"] and device.type == "cuda"
    seed_everything(config)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    spec = MODEL_SPECS[config["model"]]
    if config["initialization"] != spec.initialization:
        raise ValueError("Initialization does not match the model factory ID.")

    adaptation = config.get("adaptation")
    stages = config["schedule"]
    if (not stages or any(type(stage["epochs"]) is not int or stage["epochs"] < 1 for stage in stages)
            or type(config["patience"]) is not int or config["patience"] < 1):
        raise ValueError("Schedule epochs and patience must be positive integers.")
    epochs = [index for index, stage in enumerate(stages) for _ in range(stage["epochs"])]
    if resume:
        if (resume["schema"] != 1 or resume["config_hash"] != config_hash(config)
                or resume["frozen_hash"] != frozen_hash or resume["dataset_checksums"] != data.checksums
                or tuple(resume["classes"]) != CLASS_NAMES or resume["device"] != str(device)):
            raise ValueError("Resume checkpoint is incompatible with the configuration, device or frozen data.")
        if (resume["completed_epoch"] > len(epochs)
                or (not adaptation and resume["completed_epoch"] == len(epochs))
                or resume["stale_epochs"] >= config["patience"]):
            raise ValueError("Checkpoint is from a finished training schedule.")
        if not (ROOT / resume["best_checkpoint"]).is_file():
            raise FileNotFoundError("The checkpoint's referenced best snapshot is missing.")
    train_loader, validators = make_inputs(config, data, device)
    loaders = {"train": train_loader, **validators}
    criterion = make_loss(config["loss"], (int(row["class_id"]) for row in train_loader.dataset.rows),
                          device, smoothing=config["smoothing"])
    if resume and spec.weights is not None and not resume["model"]["metadata"]["weight_sha256"]:
        raise ValueError("Pretrained training resume requires checkpoint weight provenance.")
    if resume:
        model = restore_model(resume["model"])
    elif adaptation:
        parent_path = ROOT / adaptation["parent_path"]
        if sha256(parent_path) != adaptation["parent_sha256"]:
            raise ValueError("Adaptation parent checkpoint hash differs")
        parent = torch.load(parent_path, map_location="cpu", weights_only=True)
        if (parent["config"]["model"] != config["model"] or parent["config"]["seed"] != config["seed"]
                or parent["dataset_checksums"] != data.checksums or "adaptation" in parent["config"]):
            raise ValueError("Adaptation must start from its original model/seed checkpoint")
        model = restore_model(parent["model"])
    else:
        model = build_model(config["model"], dropout=config["dropout"])
    model = model.to(device)
    scaler = torch.amp.GradScaler(device.type, init_scale=config["amp_initial_scale"], enabled=amp)
    start = resume["completed_epoch"] if resume else 0
    history = list(resume["history"]) if resume else []
    best = resume["best_score"] if resume else None
    best_path = resume["best_checkpoint"] if resume else None
    stale = resume["stale_epochs"] if resume else 0
    origin = resume["origin_run_id"] if resume else run_id
    epoch_seconds = list(resume.get("epoch_seconds", [])) if resume else []
    cuda_peak = resume.get("cuda_peak_allocated_bytes", 0) or 0 if resume else 0
    active_stage = None
    start_time = time.perf_counter()
    planned_stop = False
    early_stopped = False
    epoch = start
    tag = f"{config['name']} [{config['model']}]"
    print(f"{tag}: {device}, AMP={amp}, epochs {start + 1}–{len(epochs)}", flush=True)

    for position in range(start, len(epochs)):
        epoch_started = time.perf_counter()
        epoch = position + 1
        stage = epochs[position]
        if active_stage != stage:
            optimizer, scheduler = set_stage(model, stages[stage], config)
            active_stage = stage
        if resume and position == start:
            if resume["stage"] == stage:
                optimizer.load_state_dict(resume["optimizer"])
                if scheduler is not None:
                    scheduler.load_state_dict(resume["scheduler"])
            scaler.load_state_dict(resume["scaler"])
            restore_rng(resume["rng"], loaders, device)

        def progress(index, loss):
            total = len(train_loader)
            if index == 1 or index == total or index % max(10, total // 5) == 0:
                elapsed = time.perf_counter() - start_time
                rates = "/".join(f"{g['lr']:.3g}" for g in optimizer.param_groups)
                print(f"{tag} epoch {epoch}/{len(epochs)} batch {index}/{total} "
                      f"loss={loss:.4f} lr={rates} elapsed={elapsed:.1f}s", flush=True)

        rates = {group["name"]: group["lr"] for group in optimizer.param_groups}
        if adaptation:
            train_loader.batch_sampler.set_epoch(epoch)
        train = run_epoch(model, train_loader, criterion, device, optimizer=optimizer,
                          scaler=scaler, amp=amp, progress=progress,
                          exposure=Exposure(train_loader) if adaptation else None)
        validation = {name: run_epoch(model, loader, criterion, device, amp=amp)
                      for name, loader in validators.items()}
        score = selection_score(validation, config["monitor"])
        improved = best is None or score > best
        if improved:
            best, stale = score, 0
            best_path = str((attempt / f"best-epoch-{epoch:03d}.pt").relative_to(ROOT))
        else:
            stale += 1
        if train["amp_skipped_steps"]:
            print(f"{tag} epoch {epoch}: AMP skipped {train['amp_skipped_steps']} optimizer steps.",
                  flush=True)
        if scheduler is not None and train["optimizer_steps"]:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(score)
            else:
                scheduler.step()
        history.append({"epoch": epoch, "stage": stage, "learning_rates": rates,
                        "train": train, "validation": validation, "best_score": best,
                        "stale_epochs": stale, "selection_score": score})
        epoch_seconds.append(time.perf_counter() - epoch_started)
        if device.type == "cuda":
            cuda_peak = max(cuda_peak, torch.cuda.max_memory_allocated(device))
        payload = {
            "schema": 1, "config": config, "config_hash": config_hash(config),
            "classes": CLASS_NAMES, "dataset_checksums": data.checksums, "frozen_hash": frozen_hash,
            "run_id": run_id, "origin_run_id": origin, "device": str(device),
            "completed_epoch": epoch, "stage": stage, "model": checkpoint_payload(model),
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict() if scheduler else None,
            "scaler": scaler.state_dict(), "rng": capture_rng(loaders, device), "history": history,
            "best_score": best, "best_checkpoint": best_path, "stale_epochs": stale,
            "epoch_seconds": epoch_seconds, "cuda_peak_allocated_bytes": cuda_peak,
        }
        if improved:
            save_checkpoint(ROOT / best_path, payload)
        save_checkpoint(attempt / "latest.pt", payload)
        dump_json(attempt / "history.json", history)
        elapsed = time.perf_counter() - start_time
        eta = f" eta~{elapsed / (epoch - start) * (len(epochs) - epoch):.1f}s" if epoch - start >= 2 else ""
        scores = " ".join(f"{name}: loss={v['loss']:.4f} acc={v['accuracy']:.3f} F1={v['macro_f1']:.3f}"
                          for name, v in validation.items())
        print(f"{tag} epoch {epoch}/{len(epochs)} train_acc={train['accuracy']:.3f} "
              f"{scores} elapsed={elapsed:.1f}s{eta}", flush=True)
        if adaptation:
            updates = sum(row["train"]["optimizer_steps"] for row in history)
            domains = train["exposures"]["domain_classes"]
            draws = "/".join(str(sum(domains[domain].values())) for domain in ("trashnet", "realwaste"))
            print(f"{tag}: cumulative updates={updates}, epoch TN/RW draws={draws}, "
                  f"AMP skips={train['amp_skipped_steps']}, peak CUDA MiB={cuda_peak / 2**20:.1f}", flush=True)
        if improved:
            print(f"Best checkpoint: {best_path}", flush=True)
        early_stopped = stale >= config["patience"]
        if early_stopped:
            print(f"Early stopping: {stale} epochs without a strict macro F1 improvement.", flush=True)
            break
        if stop_after is not None and epoch >= stop_after and epoch < len(epochs):
            planned_stop = True
            print(f"Paused after completed epoch {epoch}.", flush=True)
            break

    if adaptation and start == len(epochs):
        save_checkpoint(attempt / "latest.pt", {**resume, "run_id": run_id})
        dump_json(attempt / "history.json", history)
    learning_curves(attempt / "learning_curves.png", history, config["monitor"])
    return {
        "completed_epoch": epoch, "best_score": best, "best_checkpoint": best_path,
        "latest_checkpoint": str((attempt / "latest.pt").relative_to(ROOT)),
        "history": str((attempt / "history.json").relative_to(ROOT)), "early_stopped": early_stopped,
        "amp": amp, "device": str(device), "training_seconds": sum(epoch_seconds),
        "cuda_peak_allocated_bytes": cuda_peak if device.type == "cuda" else None,
        "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None,
        "origin_run_id": origin,
    }, planned_stop


def execute(config: dict, *, resume_path: Path | None = None, stop_after: int | None = None) -> dict:
    marker = (ROOT / MANIFEST).with_name("phase1_checksums.json")
    marker_bytes = marker.read_bytes()
    reported_hash = json.loads(marker_bytes)["outputs"]["images.csv"]
    frozen_hash = hashlib.sha256(marker_bytes).hexdigest()
    ledger = ExperimentLog()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    phase = "phase7" if "adaptation" in config else "phase5a"
    run_id = ledger.start(seed=config["seed"], config_hash=config_hash(config), dataset_hash=reported_hash,
                          git_revision=revision, run_id=f"{phase}-{uuid4().hex}")
    directory = ROOT / "experiments" / phase / run_id
    context = {"category": config["category"], "model_id": config["model"],
               "kind": "resumed_attempt" if resume_path is not None else "independent_attempt",
               "resume_checkpoint": str(resume_path) if resume_path is not None else None,
               "configuration": str((directory / "configuration.json").relative_to(ROOT))}
    if config["category"] == "debugging":
        context["architecture_comparison"] = False
    try:
        directory.mkdir(parents=True)
        dump_json(directory / "configuration.json", config)
        data = FrozenData()
        resume = torch.load(resume_path, map_location="cpu", weights_only=True) if resume_path else None
        if resume:
            context.update(resumed_from_run_id=resume["run_id"], origin_run_id=resume["origin_run_id"])
        result, paused = fit(config, data, directory, run_id, frozen_hash, resume=resume, stop_after=stop_after)
        if hashlib.sha256(marker.read_bytes()).hexdigest() != frozen_hash or FrozenData().checksums != data.checksums:
            raise RuntimeError("Frozen dataset artifacts changed during the run.")
        status = "interrupted" if paused else "completed"
        summary = {**context, **result, "run_id": run_id, "status": status}
        dump_json(directory / "summary.json", summary)
    except (Exception, KeyboardInterrupt) as error:
        latest = directory / "latest.pt"
        details = {**context, "error": str(error), "error_type": type(error).__name__,
                   "latest_checkpoint": str(latest.relative_to(ROOT)) if latest.exists() else None}
        if isinstance(error, torch.cuda.OutOfMemoryError):
            details["retry_policy"] = "Revise the configuration explicitly. No automatic batch-size change."
            configured = config["device"]
            if torch.cuda.is_initialized() and configured != "cpu":
                device = torch.device("cuda" if configured == "auto" else configured)
                details["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
                details["cuda_peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
        ledger.finish(run_id, "interrupted" if isinstance(error, KeyboardInterrupt) else "failed", details=details)
        raise
    ledger.finish(run_id, status, details=summary)
    print(f"Run {run_id}: {status}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--stop-after", type=int, help="Pause at this completed epoch for recovery verification")
    args = parser.parse_args()
    if args.stop_after is not None and args.stop_after < 1:
        parser.error("--stop-after must be positive.")
    execute(config_from(args.config), resume_path=args.resume, stop_after=args.stop_after)


if __name__ == "__main__":
    main()
