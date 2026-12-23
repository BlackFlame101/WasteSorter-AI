"""Bounded Phase 5A diagnostics. Every execute call goes through the run ledger."""

import json
from collections import Counter
from unittest.mock import patch

import torch
from torch.utils.data import Dataset

from .init_project import ROOT
from .manifest_dataset import make_loader
from .model_factory import build_model
from .preprocessing import Preprocess
from .train import config_from, dump_json, execute


class SyntheticSamples(Dataset):
    def __init__(self, settings: dict, *, training: bool):
        self.training_mode = training
        self.transform = Preprocess(settings, ("P0",), training=False)
        generator = torch.Generator().manual_seed(9 if training else 10)
        self.images = torch.randn(5, 3, 64, 64, generator=generator)
        self.rows = [{"class_id": str(index)} for index in range(5)]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return {"image": self.images[index], "label": index}


def synthetic_inputs(config, data, device):
    settings = config["preprocessing_settings"]
    train = make_loader(SyntheticSamples(settings, training=True), batch_size=5, seed=config["seed"])
    validation = make_loader(SyntheticSamples(settings, training=False), batch_size=5, seed=config["seed"])
    return train, {"trashnet": validation}


def read_checkpoint(summary, field="latest_checkpoint"):
    return torch.load(ROOT / summary[field], map_location="cpu", weights_only=True)


def assert_same_state(a, b):
    if isinstance(a, torch.Tensor):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            assert_same_state(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for first, second in zip(a, b, strict=True):
            assert_same_state(first, second)
    else:
        assert a == b


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to complete the Phase 5A device verification.")
    base = config_from(ROOT / "configs/training_debug.yaml")
    runs = [execute(base)]
    uninterrupted = read_checkpoint(runs[0])
    for name, initialization, loss in (
        ("mobilenet_v3_small_pretrained", "imagenet", "cross_entropy"),
        ("mobilenet_v3_small_scratch", "random", "cross_entropy"),
        ("mobilenet_v3_large_pretrained", "imagenet", "weighted_cross_entropy"),
        ("efficientnet_b0_pretrained", "imagenet", "label_smoothing"),
    ):
        frozen = name == "mobilenet_v3_large_pretrained"
        config = {**base, "name": name + "-debug", "model": name, "initialization": initialization,
                  "loss": loss, "device": "cuda", "amp": True, "amp_initial_scale": 1024.0, "strict_determinism": False,
                  "train": {"domain": "trashnet", "samples_per_class": 1},
                  "patience": 1 if frozen else 5,
                  "schedule": [{"mode": "frozen" if frozen else "full", "epochs": 3 if frozen else 1,
                                "backbone_lr": 0.0001, "classifier_lr": 0.0 if frozen else 0.001}]}
        summary = execute(config)
        checkpoint = read_checkpoint(summary)
        assert summary["amp"] and checkpoint["scaler"]["scale"] > 0
        assert sum(epoch["train"]["optimizer_steps"] for epoch in checkpoint["history"]) > 0
        if initialization == "imagenet":
            assert checkpoint["model"]["metadata"]["weight_sha256"]
        if frozen:
            torch.manual_seed(config["seed"])
            original = build_model(name).state_dict()
            backbone = "network.features."
            assert checkpoint["model"]["backbone_frozen"]
            assert all(torch.equal(value, checkpoint["model"]["state_dict"][key])
                       for key, value in original.items() if key.startswith(backbone))
            assert summary["early_stopped"] and summary["completed_epoch"] == 2
        runs.append(summary)

    transfer = {
        **base, "name": "frozen-to-full-cuda-debug", "model": "mobilenet_v3_large_pretrained",
        "initialization": "imagenet", "device": "cuda", "amp": True, "amp_initial_scale": 1024.0,
        "strict_determinism": False, "train": {"domain": "trashnet", "samples_per_class": 1},
        "schedule": [
            {"mode": "frozen", "epochs": 1, "backbone_lr": 0.0001, "classifier_lr": 0.001},
            {"mode": "full", "epochs": 1, "backbone_lr": 0.0001, "classifier_lr": 0.001},
        ],
    }
    transfer_paused = execute(transfer, stop_after=1)
    transfer_resumed = execute(transfer, resume_path=ROOT / transfer_paused["latest_checkpoint"])
    frozen_state = read_checkpoint(transfer_paused)
    full_state = read_checkpoint(transfer_resumed)
    assert frozen_state["model"]["backbone_frozen"] and not full_state["model"]["backbone_frozen"]
    torch.manual_seed(transfer["seed"])
    initial = build_model(transfer["model"]).state_dict()
    frozen_weights = frozen_state["model"]["state_dict"]
    full_weights = full_state["model"]["state_dict"]
    stem = "network.features.0.0.weight"
    classifier = "network.classifier.3.weight"
    assert torch.equal(frozen_weights[stem], initial[stem])
    assert not torch.equal(frozen_weights[classifier], initial[classifier])
    assert not torch.equal(full_weights[stem], frozen_weights[stem])

    paused = execute(base, stop_after=1)
    paused_checkpoint = ROOT / paused["latest_checkpoint"]
    resumed = execute(base, resume_path=paused_checkpoint)
    recovered = read_checkpoint(resumed)
    assert paused["status"] == "interrupted" and resumed["kind"] == "resumed_attempt"
    assert resumed["resumed_from_run_id"] == paused["run_id"]
    assert recovered["origin_run_id"] == paused["run_id"]
    for field in ("model", "optimizer", "scheduler", "scaler", "rng", "history"):
        assert_same_state(recovered[field], uninterrupted[field])
    assert [row["learning_rates"]["backbone"] for row in recovered["history"]] == [0.001, 0.0005, 0.00025]
    assert runs[0]["best_checkpoint"] != runs[0]["latest_checkpoint"]
    assert read_checkpoint(runs[0], "best_checkpoint")["completed_epoch"] < uninterrupted["completed_epoch"]

    synthetic = {**base, "name": "synthetic-scratch-and-cpu-fallback",
                 "model": "mobilenet_v3_small_scratch", "amp": True,
                 "validation": {"trashnet": {}},
                 "schedule": [{"mode": "full", "epochs": 1, "backbone_lr": 0.001, "classifier_lr": 0.001}]}
    with patch("src.train.make_inputs", side_effect=synthetic_inputs):
        synthetic_run = execute(synthetic)
        assert not synthetic_run["amp"]
        for name, error in (
            ("simulated-oom", torch.cuda.OutOfMemoryError("Simulated CUDA allocation failure")),
            ("simulated-keyboard-interrupt", KeyboardInterrupt("Simulated keyboard interrupt")),
        ):
            with patch("src.train.run_epoch", side_effect=error):
                try:
                    execute({**synthetic, "name": name})
                except type(error):
                    pass
                else:
                    raise AssertionError(f"Expected {name} to propagate.")
    try:
        execute({**base, "seed": base["seed"] + 1}, resume_path=paused_checkpoint)
    except ValueError as error:
        assert "incompatible" in str(error)
    else:
        raise AssertionError("Changed resume configuration was accepted.")

    entries = [json.loads(line) for line in (ROOT / "experiments/run_log.jsonl").read_text().splitlines()]
    ends = [e for e in entries if e["status"] != "started"]
    faults = [e for e in ends if e["details"].get("error") in (
        "Simulated CUDA allocation failure", "Simulated keyboard interrupt",
        "Resume checkpoint is incompatible with the configuration, device or frozen data.",
    )]
    expected = Counter({"failed": 2, "interrupted": 1})
    assert Counter(e["status"] for e in faults[-3:]) == expected
    assert "No automatic batch-size change" in faults[-3]["details"]["retry_policy"]

    report = ROOT / "reports/phase5a"
    report.mkdir(parents=True, exist_ok=True)
    dump_json(report / "verification.json", {
        "models": runs, "paused": paused, "resumed": resumed,
        "synthetic": synthetic_run, "faults": faults[-3:],
        "transfer_paused": transfer_paused, "transfer_resumed": transfer_resumed,
        "equal_resume_state": ["model", "optimizer", "scheduler", "scaler", "rng", "history"],
        "phase1_checksum": uninterrupted["frozen_hash"],
    })
    print("Phase 5A diagnostics passed.", flush=True)


if __name__ == "__main__":
    main()
