"""Inspect WasteCNN and run the Phase 3 training-only debugging experiment."""

import hashlib
import json
import os
import random
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import torch
import yaml
from torch import nn

from .experiment_log import ExperimentLog
from .init_project import ROOT
from .manifest_dataset import FrozenData, make_loader
from .model_inspection import inspect_model
from .preprocessing import load_settings
from .waste_cnn import WasteCNN

SEED = 42
PER_CLASS = 4
MAX_EPOCHS = 60
TARGET_ACCURACY = 0.95


def check(condition, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def step(model, optimizer, inputs, labels) -> float:
    optimizer.zero_grad(set_to_none=True)
    logits = model(inputs)
    check(logits.shape == (len(labels), 5) and torch.isfinite(logits).all(),
          "Unexpected or nonfinite logits")
    loss = nn.functional.cross_entropy(logits, labels)
    check(torch.isfinite(loss), "Nonfinite loss")
    loss.backward()
    check(all(param.grad is not None and torch.isfinite(param.grad).all()
              for param in model.parameters()), "Missing or nonfinite gradients")
    optimizer.step()
    return loss.item()


def verify_device(device: str, real: dict) -> dict:
    torch.manual_seed(SEED)
    model = WasteCNN().to(device)
    bn = model.features.block1.bn
    dropout = model.head.dropout
    check(not torch.equal(dropout(torch.ones(1024, device=device)),
                          torch.ones(1024, device=device)), "Dropout inactive in train")
    metrics = {}
    bn_before = bn.running_mean.clone()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    for kind, images, labels in (
        ("synthetic", torch.randn(2, 3, 224, 224), torch.tensor([0, 4])),
        ("trashnet_train", real["image"], real["label"]),
    ):
        images, labels = images.to(device), labels.to(device)
        weight_before = model.features.block1.conv.weight.detach().clone()
        metrics[kind] = {"loss": step(model, optimizer, images, labels), "shape": [len(labels), 5]}
        check(not torch.equal(weight_before, model.features.block1.conv.weight),
              "Optimizer left convolution weights unchanged")
    check(bn.num_batches_tracked.item() == 2 and not torch.equal(bn_before, bn.running_mean),
          "BatchNorm did not update during training")

    model.eval()
    bn_before = bn.running_mean.clone()
    with torch.inference_mode():
        before = model(images)
        check(torch.equal(before, model(images)), "Evaluation is nondeterministic")
        check(torch.equal(bn_before, bn.running_mean) and bn.num_batches_tracked.item() == 2,
              "Evaluation changed BatchNorm statistics")
        check(torch.equal(dropout(images), images), "Dropout modified evaluation input")
        with TemporaryDirectory(dir=ROOT / "local") as directory:
            path = Path(directory) / "model.pt"
            torch.save(model.state_dict(), path)
            restored = WasteCNN().to(device).eval()
            restored.load_state_dict(torch.load(path, map_location=device, weights_only=True))
            torch.testing.assert_close(restored(images), before, rtol=0, atol=0)
            metrics["checkpoint_bytes"] = path.stat().st_size
    metrics.update(optimizer_update=True, finite_gradients=True, deterministic_eval=True,
                   checkpoint_round_trip=True, dropout_modes=True, batch_norm_modes=True)
    return metrics


def debug_batch(dataset) -> tuple[list[str], torch.Tensor, torch.Tensor]:
    rng = random.Random(SEED)
    selected = []
    for label in range(len(WasteCNN.class_names)):
        indices = [index for index, row in enumerate(dataset.rows) if int(row["class_id"]) == label]
        selected.extend(rng.sample(indices, PER_CLASS))
    samples = [dataset[index] for index in selected]
    return ([sample["metadata"]["image_id"] for sample in samples],
            torch.stack([sample["image"] for sample in samples]),
            torch.tensor([sample["label"] for sample in samples], dtype=torch.long))


def evaluate(model, inputs, labels) -> dict:
    model.eval()
    with torch.inference_mode():
        logits = model(inputs)
        loss = nn.functional.cross_entropy(logits, labels)
        check(torch.isfinite(loss), "Nonfinite debugging evaluation")
        correct = logits.argmax(1).eq(labels).sum().item()
        return {"eval_loss": loss.item(), "accuracy": correct / len(labels), "correct": correct}


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def curve(history, path: Path) -> None:
    cache = ROOT / "local/matplotlib"
    cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache))
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    figure, (loss_axis, accuracy_axis) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    epochs = [row["epoch"] for row in history]
    loss_axis.plot(epochs, [row["eval_loss"] for row in history], label="Eval mode")
    loss_axis.plot(epochs[1:], [row["optimization_loss"] for row in history[1:]],
                   label="Train mode, before update", alpha=0.8)
    loss_axis.set(xlabel="Optimizer steps", ylabel="Cross-entropy", title="Loss")
    loss_axis.legend()
    accuracy_axis.plot(epochs, [100 * row["accuracy"] for row in history], label="Fixed subset")
    accuracy_axis.axhline(100 * TARGET_ACCURACY, linestyle="--", color="gray", label="Target")
    accuracy_axis.set(xlabel="Optimizer steps", ylabel="Accuracy (%)", ylim=(0, 103),
                      title="Same-subset accuracy")
    accuracy_axis.legend()
    figure.suptitle("WasteCNN V1 debugging run • TrashNet training subset")
    figure.savefig(path, dpi=160)
    plt.close(figure)


def run_debug(dataset, checksums, device: str, reports: Path) -> dict:
    train_config = yaml.safe_load((ROOT / "configs/training.yaml").read_text())
    ids, inputs, labels = debug_batch(dataset)
    config = {
        "purpose": "debugging_only", "seed": SEED, "model": "WasteCNN V1", "device": device,
        "classes": WasteCNN.class_names, "image_size": train_config["image_size"],
        "preprocessing_lineage": ["P0"], "preprocessing_settings": load_settings(),
        "random_augmentation": False, "loss": "cross_entropy", "optimizer": "AdamW",
        "learning_rate": train_config["scratch_lr"], "weight_decay": train_config["weight_decay"],
        "per_class": PER_CLASS, "batch_size": len(ids), "max_epochs": MAX_EPOCHS,
        "target_accuracy": TARGET_ACCURACY, "image_ids": ids,
        "model_source_sha256": hashlib.sha256((ROOT / "src/waste_cnn.py").read_bytes()).hexdigest(),
    }
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    ledger = ExperimentLog()
    run_id = ledger.start(seed=SEED, config_hash=config_hash, dataset_hash=checksums["images.csv"],
                          git_revision=revision, run_id=f"phase3-debug-{uuid4().hex}")
    details = {"purpose": "debugging_only", "architecture_comparison": False}
    try:
        run_dir = reports / run_id
        run_dir.mkdir()
        write_json(run_dir / "configuration.json", config)
        torch.manual_seed(SEED)
        model = WasteCNN().to(device)
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                      weight_decay=config["weight_decay"])
        history = [{"epoch": 0, **evaluate(model, inputs, labels)}]
        for epoch in range(1, MAX_EPOCHS + 1):
            model.train()
            loss = step(model, optimizer, inputs, labels)
            history.append({"epoch": epoch, "optimization_loss": loss, **evaluate(model, inputs, labels)})
            print(f"Step {epoch}: train loss {loss:.4f}, subset eval accuracy {history[-1]['accuracy']:.1%}",
                  flush=True)
            if history[-1]["accuracy"] >= TARGET_ACCURACY:
                break
        curve(history, run_dir / "learning_curves.png")
        checkpoint = ROOT / "checkpoints" / f"{run_id}.pt"
        checkpoint.parent.mkdir(exist_ok=True)
        torch.save(model.state_dict(), checkpoint)
        results = {"run_id": run_id, "subset_size": len(ids), "per_class": PER_CLASS,
                   "target_met": history[-1]["accuracy"] >= TARGET_ACCURACY,
                   "checkpoint_bytes": checkpoint.stat().st_size, "history": history}
        write_json(run_dir / "results.json", results)
        details.update(relative_report=str(run_dir.relative_to(ROOT)), epochs=history[-1]["epoch"],
                       accuracy=history[-1]["accuracy"], target_met=results["target_met"],
                       loss=history[-1]["eval_loss"])
    except KeyboardInterrupt:
        ledger.finish(run_id, "interrupted", details=details)
        raise
    except Exception as error:
        ledger.finish(run_id, "failed", details={**details, "error": str(error)})
        raise
    ledger.finish(run_id, "completed", details=details)
    return results


def main() -> None:
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    data = FrozenData()
    dataset = data.dataset("trashnet", "train", lineage=("P0",), training=False)
    report = ROOT / "reports/phase3"
    report.mkdir(parents=True, exist_ok=True)
    inspection = inspect_model(WasteCNN(), torch.zeros(1, 3, 224, 224))
    check(inspection["trainable_parameters"] == 390181, "WasteCNN parameter count changed")
    write_json(report / "model_inspection.json", inspection)
    real = next(iter(make_loader(dataset, batch_size=2)))
    devices = ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)
    verification = {}
    for device in devices:
        verification[device] = verify_device(device, real)
        print(f"{device.upper()} synthetic and TrashNet checks passed", flush=True)
    write_json(report / "verification.json", verification)
    results = run_debug(dataset, data.checksums, devices[-1], report)
    check(data.checksums == FrozenData().checksums, "Frozen manifest or split digests changed")
    print(f"Debugging run: {results['run_id']}", flush=True)


if __name__ == "__main__":
    main()
