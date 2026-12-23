"""Audit the frozen scratch control and run the V3 multi-seed matrix."""
import argparse
import subprocess
from uuid import uuid4

import torch
from torch import nn

from .acquire_datasets import sha256
from .experiment_log import ExperimentLog, _locked
from .init_project import ROOT
from .manifest_dataset import FrozenData
from .model_factory import build_model, restore_model
from .phase2b import run_or_recover
from .phase2b_report import read_snapshot
from .phase5b1 import read, validate_run
from .phase5b2 import prepare as prepare_search
from .train import config_hash, dump_json, make_inputs, resolve_device, seed_everything, set_stage

OUT = ROOT / "reports/phase5b3"
SEARCH = ROOT / "reports/phase5b2"
SCRATCH = "mobilenet_v3_small_scratch"
SEEDS = (42, 123, 2027)


def prepare():
    prior, _ = prepare_search()
    if read(SEARCH / "frozen_plan.json") != prior:
        raise ValueError("Accepted search plan no longer matches frozen inputs.")
    selected_path = SEARCH / "selected_configurations.json"
    selected = read(selected_path)
    runs = read(SEARCH / "runs.json")
    slots = {}
    rates = {"waste_cnn": .002, "mobilenet_v3_small_pretrained": .0002,
             "mobilenet_v3_large_pretrained": .0002, "efficientnet_b0_pretrained": .0002,
             SCRATCH: .00005}
    if set(selected) != set(rates):
        raise ValueError("Frozen selections do not cover the five mandatory models.")
    for model, rate in rates.items():
        row = selected[model]
        key = row["slot"]
        source = prior["slots"][key]
        config = source["config"]
        run = runs[key]
        if (config["model"] != model or config["seed"] != 42 or config != row["config"]
                or config_hash(config) != row["config_sha256"]
                or any(stage["backbone_lr"] != rate or stage["classifier_lr"] != rate
                       for stage in config["schedule"])
                or any(row[field] != run[field] for field in ("run_id", "best_checkpoint", "best_score"))
                or sha256(ROOT / run["best_checkpoint"]) != row["checkpoint_sha256"]):
            raise ValueError(f"Frozen selection or checkpoint mismatch for {model}.")
        validate_run(config, run, {**prior, "weight_sha256": source["weight_sha256"]})
        for seed in SEEDS:
            slot = f"{model}-{seed}"
            effective = config if seed == 42 else {**config, "seed": seed, "category": "final",
                                                   "name": f"phase5b3-{slot}"}
            slots[slot] = {"config": effective, "config_sha256": config_hash(effective),
                           "weight_sha256": source["weight_sha256"], "source_slot": key,
                           "reused_run_id": run["run_id"] if seed == 42 else None}
    hashes = {key: prior[key] for key in ("protocol_sha256", "preprocessing_sha256", "loss_sha256",
                                          "dataset_checksums")}
    return {**hashes, "slots": slots, "selection": prior["selection"],
            "selected_configurations_sha256": sha256(selected_path)}, prior, runs


def scratch_probe(config, data):
    device = resolve_device(config["device"])
    seed_everything(config)
    loader, _ = make_inputs(config, data, device)
    model = build_model(SCRATCH, dropout=config["dropout"]).to(device).train()
    optimizer, _ = set_stage(model, config["schedule"][0], config)
    parameters = list(model.parameters())
    covered = [p for group in optimizer.param_groups for p in group["params"]]
    if (not all(p.requires_grad for p in parameters) or len(covered) != len(parameters)
            or {id(p) for p in covered} != {id(p) for p in parameters}):
        raise RuntimeError("Scratch optimizer does not cover every parameter exactly once.")
    bn = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    before = [m.num_batches_tracked.item() for m in bn]
    original = {name: p.detach().clone() for name, p in model.named_parameters()}
    batch = next(iter(loader))
    images, labels = batch["image"].to(device), batch["label"].to(device)
    scaler = torch.amp.GradScaler(device.type, init_scale=config["amp_initial_scale"])
    with torch.autocast(device.type, dtype=torch.float16):
        loss = nn.functional.cross_entropy(model(images), labels)
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    diagnostics = {}
    for group in optimizer.param_groups:
        gradients = [p.grad for p in group["params"]]
        if any(g is None or not g.isfinite().all() for g in gradients):
            raise RuntimeError("Scratch replay found missing or nonfinite gradients.")
        diagnostics[group["name"]] = {"gradient_l2": sum(g.square().sum().item() for g in gradients)**.5,
                                      "parameters": sum(p.numel() for p in group["params"])}
    scaler.step(optimizer)
    scaler.update()
    for name, p in model.named_parameters():
        group = "backbone" if name.startswith("network.features.") else "classifier"
        current = diagnostics[group]
        current["max_abs_update"] = max(current.get("max_abs_update", 0),
                                        (p.detach() - original[name]).abs().max().item())
    trained = [m.num_batches_tracked.item() for m in bn]
    model.eval()
    with torch.no_grad():
        model(images)
    if (trained != [count + 1 for count in before]
            or trained != [m.num_batches_tracked.item() for m in bn]
            or any(min(group["gradient_l2"], group["max_abs_update"]) <= 0
                   for group in diagnostics.values())):
        raise RuntimeError("Scratch replay failed optimizer update or BatchNorm checks.")
    return {"loss": loss.item(), "batchnorm_layers": len(bn), "groups": diagnostics,
            "initialization": model.model_metadata, "images": batch["metadata"]["image_id"]}


def audit(prior, runs):
    evidence = {}
    data = FrozenData()
    for index in (1, 2, 3):
        key = f"{SCRATCH}-H{index}"
        config = prior["slots"][key]["config"]
        run = validate_run(config, runs[key], {**prior, "weight_sha256": None})
        best, latest = (read_snapshot(run[name]) for name in ("best_checkpoint", "latest_checkpoint"))
        metadata = best["model"]["metadata"]
        if (metadata["initialization"] != "random" or metadata["weight_id"] is not None
                or best["model"]["backbone_frozen"] or latest["model"]["backbone_frozen"]):
            raise RuntimeError("Scratch initialization or trainability differs from the protocol.")
        seed_everything(config)
        initial = build_model(SCRATCH, dropout=config["dropout"])
        model = restore_model(latest["model"])
        optimizer, _ = set_stage(model, config["schedule"][0], config)
        optimizer.load_state_dict(latest["optimizer"])
        history = latest["history"]
        steps = sum(epoch["train"]["optimizer_steps"] for epoch in history)
        counters = {int(m.num_batches_tracked) for m in model.modules() if isinstance(m, nn.BatchNorm2d)}
        if counters != {steps + run["amp_skips"]}:
            raise RuntimeError("Historical BatchNorm batch counters differ from the training history.")
        changed = {name: (p.detach() - start.detach()).abs().max().item()
                   for (name, p), (_, start) in zip(model.named_parameters(), initial.named_parameters(), strict=True)}
        if (min(changed.values()) <= 0 or not all(p.requires_grad and int(optimizer.state[p]["step"]) == steps
                                                  for p in model.parameters())):
            raise RuntimeError("Historical scratch checkpoint has missing parameter updates.")
        stage = config["schedule"][0]
        if any(epoch["learning_rates"] != {"backbone": stage["backbone_lr"],
                                           "classifier": stage["classifier_lr"]} for epoch in history):
            raise RuntimeError("Historical learning rates differ from the frozen schedule.")
        distributions = {domain: torch.tensor(metrics["confusion_matrix"]).sum(0).tolist()
                         for domain, metrics in best["history"][-1]["validation"].items()}
        evidence[key] = {"run_id": run["run_id"], "checkpoint": run["best_checkpoint"],
                         "initialization": metadata, "history": history, "optimizer_steps": steps,
                         "amp_skips": run["amp_skips"], "max_parameter_change": max(changed.values()),
                         "batchnorm_training_batches": counters.pop(), "prediction_counts": distributions}
    probe_settings = {**config, "name": "phase5b3-scratch-amp-probe", "category": "debugging",
                      "probe_batches": 1, "schedule": prior["slots"][f"{SCRATCH}-H1"]["config"]["schedule"]}
    ledger = ExperimentLog()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    run_id = ledger.start(seed=42, config_hash=config_hash(probe_settings),
                          dataset_hash=data.checksums["images.csv"], git_revision=revision,
                          run_id=f"phase5b3-debug-{uuid4().hex}")
    details = {"category": "debugging", "architecture_comparison": False,
               "configuration": probe_settings}
    try:
        probe = scratch_probe(probe_settings, data)
    except (Exception, KeyboardInterrupt) as error:
        ledger.finish(run_id, "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                      details={**details, "error": str(error)})
        raise
    ledger.finish(run_id, "completed", details={**details, "gradient_probe": str(OUT / "scratch_audit.json")})
    return {"trials": evidence, "probe": probe, "debug_run_id": run_id}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostic-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with _locked(OUT / "runner.lock"):
        plan, prior, runs = prepare()
        path = OUT / "frozen_plan.json"
        if path.exists() and read(path) != plan:
            raise ValueError("Frozen multi-seed plan differs.")
        if not path.exists():
            dump_json(path, plan)
        diagnostic = OUT / "scratch_audit.json"
        if not diagnostic.exists():
            print("Gate A: investigating scratch MobileNetV3-Small", flush=True)
            dump_json(diagnostic, audit(prior, runs))
        from .phase5b3_report import describe_audit, finalize
        describe_audit(read(diagnostic), OUT)
        if args.diagnostic_only:
            return
        results = {}
        for index, (key, slot) in enumerate(plan["slots"].items(), 1):
            print(f"Phase 5B.3 slot {index}/15: {key}", flush=True)
            reused = slot["reused_run_id"] is not None
            run = runs[slot["source_slot"]] if reused else run_or_recover(slot["config"])
            results[key] = {**validate_run(slot["config"], run, slot | plan), "reused": reused}
            dump_json(OUT / "runs.json", results)
        if prepare()[0] != plan:
            raise ValueError("Frozen inputs changed during training.")
        finalize(results, plan, prior, runs, OUT)


if __name__ == "__main__":
    main()
