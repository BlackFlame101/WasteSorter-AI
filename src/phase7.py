"""Freeze, verify, run and report the 24 Phase 7 adaptation experiments."""
import argparse
from collections import Counter, defaultdict
import json

import torch

from .acquire_datasets import sha256
from .adaptation_data import FRACTIONS, adaptation_inputs
from .experiment_log import _locked
from .init_project import LEDGER, ROOT
from .manifest_dataset import CLASS_NAMES, FrozenData
from .phase2b import run_or_recover
from .phase5b1_report import acceptance_checks
from .phase5b3_report import export_predictions
from .phase6 import BASELINE, LARGE, DOMAINS, SEEDS, read
from .statistical_evaluation import align_predictions, evaluate
from .train import config_hash, dump_json, execute, selection_score

OUT = ROOT / "reports/phase7"
ORIGINAL = ROOT / "reports/phase5b3"
CODE = ("src/adaptation_data.py", "src/train.py", "src/phase2b.py", "src/phase7.py",
        "src/phase7_report.py", "src/phase5b3_report.py", "tests/test_phase7.py",
        "src/statistical_evaluation.py", "src/phase6.py", "docs/PHASE7.md")


def snapshot(path):
    return torch.load(ROOT / path, map_location="cpu", weights_only=True)


def ladder():
    records = defaultdict(list)
    for line in (ROOT / LEDGER).read_bytes().splitlines():
        event = json.loads(line)
        records[event["run_id"]].append(event)
    return records


def training_rows(data):
    return {
        domain: {row["image_id"]: row for row in data.rows
                 if (row["dataset"], row["split"], row["label_kind"], row["status"])
                 == (domain, split, "supported", "valid")}
        for domain, split in (("trashnet", "train"), ("realwaste", "adaptation"))
    }


def freeze(data):
    inputs = {
        "protocol": ROOT / "docs/EXPERIMENTAL_PROTOCOL.md",
        "preprocessing": ROOT / "reports/phase2b/selected_preprocessing.json",
        "loss": ROOT / "reports/phase5b1/selected_loss.json",
        "selection": ROOT / "reports/phase5b2/selected_configurations.json",
        "parent_metrics": ORIGINAL / "metrics.json",
        "parent_plan": ORIGINAL / "frozen_plan.json",
        "phase6_statistics": ROOT / "reports/phase6/statistics.json",
        "phase1_marker": data.directory / "phase1_checksums.json",
    }
    hashes = {name: sha256(path) for name, path in inputs.items()}
    original_plan = read(inputs["parent_plan"])
    phase6 = read(inputs["phase6_statistics"])
    preprocessing, loss = read(inputs["preprocessing"]), read(inputs["loss"])
    selected = read(inputs["selection"])
    if (original_plan["dataset_checksums"] != data.checksums
            or phase6["dataset_checksums"] != data.checksums or phase6["split"] != "validation"
            or phase6["protocol_sha256"] != hashes["protocol"]
            or original_plan["protocol_sha256"] != hashes["protocol"]
            or original_plan["preprocessing_sha256"] != hashes["preprocessing"]
            or original_plan["loss_sha256"] != hashes["loss"]
            or original_plan["selected_configurations_sha256"] != hashes["selection"]
            or preprocessing["variant"] != "P2" or loss["variant"] != "L0"):
        raise ValueError("Frozen input fingerprints or selections differ")
    for directory in (ORIGINAL, ROOT / "reports/phase6"):
        if "**PASS.**" not in (directory / "ACCEPTANCE.md").read_text(encoding="utf-8"):
            raise ValueError(f"Required acceptance is missing for {directory.name}")
    models = phase6["domains"]["realwaste"]["models"]
    if max((key for key in models if key.endswith("_pretrained")),
           key=lambda key: models[key]["macro_f1"]["mean"]) != LARGE:
        raise ValueError("The frozen selection rule does not yield MobileNetV3-Large")

    rows = training_rows(data)
    if (len(rows["trashnet"]), len(rows["realwaste"])) != (1668, 1547):
        raise ValueError("Unexpected frozen training/adaptation pool sizes")
    previous = set()
    pool = rows["realwaste"]
    groups = defaultdict(set)
    for image_id, row in pool.items():
        groups[row["group_id"] or image_id].add(image_id)
    for fraction, size in list(FRACTIONS.items())[1:]:
        ids = data.subsets[fraction]
        if (len(ids) != size or not previous < ids <= pool.keys()
                or any(group & ids and group - ids for group in groups.values())):
            raise ValueError("RealWaste subsets must remain nested, isolated, and group-preserving")
        previous = ids

    baseline = read(inputs["parent_metrics"])["runs"]
    ledger = ladder()
    slots, parents = {}, {}
    for model in (BASELINE, LARGE):
        for seed in SEEDS:
            key = f"{model}-{seed}"
            parent = baseline[key]
            original = original_plan["slots"][key]
            state = snapshot(parent["best_checkpoint"])
            reference = ORIGINAL / model / f"predictions-{seed}.json"
            events = ledger[parent["run_id"]]
            if ([event["status"] for event in events] != ["started", "completed"]
                    or events[0]["seed"] != seed or events[0]["config_hash"] != original["config_sha256"]
                    or events[0]["dataset_hash"] != data.checksums["images.csv"]
                    or state["config"] != original["config"]
                    or state["config_hash"] != original["config_sha256"]
                    or state["dataset_checksums"] != data.checksums
                    or state["history"][-1]["validation"] != parent["validation"]
                    or sha256(ROOT / parent["best_checkpoint"]) != parent["checkpoint_sha256"]
                    or sha256(reference) != phase6["prediction_sha256"][key]
                    or state["config"]["preprocessing"] != preprocessing["lineage"]
                    or state["config"]["preprocessing_settings"] != preprocessing["preprocessing_settings"]
                    or state["config"]["loss"] != loss["loss"]
                    or state["model"]["metadata"]["weight_sha256"] != original["weight_sha256"]):
                raise ValueError(f"Original checkpoint or prediction provenance differs for {key}")
            parents[key] = {"run_id": parent["run_id"], "path": parent["best_checkpoint"],
                            "sha256": parent["checkpoint_sha256"], "predictions_sha256": sha256(reference)}
            for fraction in FRACTIONS:
                name = f"{key}-{fraction}"
                slots[name] = {
                    **state["config"], "name": f"phase7-{name}", "category": "domain_adaptation",
                    "train": {"domain": "trashnet"}, "validation": {"trashnet": {}, "realwaste": {}},
                    "batch_size": 32, "workers": 0, "device": "cuda", "amp": True,
                    "amp_initial_scale": 1024.0, "patience": 4, "augment": True,
                    "monitor": "mean_macro_f1", "scheduler": {"kind": "none"},
                    "schedule": [{"mode": "full", "epochs": 3, "backbone_lr": .0001,
                                  "classifier_lr": .0001}],
                    "adaptation": {"fraction": fraction, "updates_per_epoch": 25,
                                   "parent_path": parent["best_checkpoint"],
                                   "parent_sha256": parent["checkpoint_sha256"]},
                }
    return {"inputs": hashes, "dataset_checksums": data.checksums, "parents": parents, "slots": slots}


def verify_run(config, result, data, ledger):
    latest = snapshot(result["latest_checkpoint"])
    best = snapshot(result["best_checkpoint"])
    digest = config_hash(config)
    events = ledger[result["run_id"]]
    if ([event["status"] for event in events] != ["started", "completed"]
            or events[1]["details"] != result or events[0]["config_hash"] != digest
            or events[0]["seed"] != config["seed"]
            or events[0]["dataset_hash"] != data.checksums["images.csv"]
            or result["early_stopped"] or result["completed_epoch"] != config["schedule"][0]["epochs"]
            or result["amp"] != (config["device"] == "cuda" and config["amp"])
            or result["status"] != "completed"):
        raise ValueError("Run record or optimization schedule is inconsistent")
    for checkpoint in (latest, best):
        if (checkpoint["config"] != config or checkpoint["config_hash"] != digest
                or checkpoint["dataset_checksums"] != data.checksums
                or checkpoint["origin_run_id"] != result["origin_run_id"]
                or tuple(checkpoint["classes"]) != CLASS_NAMES):
            raise ValueError("Checkpoint provenance differs")
    origin = ledger[result["origin_run_id"]][0]
    if origin["config_hash"] != digest or origin["seed"] != config["seed"]:
        raise ValueError("Run origin differs")
    history = latest["history"]
    expected_epochs = list(range(1, config["schedule"][0]["epochs"] + 1))
    if [epoch["epoch"] for epoch in history] != expected_epochs:
        raise ValueError("Missing or duplicate adaptation epochs")
    expected_best = max(history, key=lambda epoch: selection_score(epoch["validation"], config["monitor"]))
    if (best["history"][-1] != expected_best or result["best_score"] != expected_best["selection_score"]
            or latest["best_checkpoint"] != result["best_checkpoint"]):
        raise ValueError("Best checkpoint failed fixed-opportunity selection rule")
    sampling, validators = adaptation_inputs(config, data, torch.device("cpu"))
    exposure = Counter()
    replays = Counter()
    classes = {"trashnet": Counter(), "realwaste": Counter()}
    for epoch in history:
        sampling.batch_sampler.set_epoch(epoch["epoch"])
        planned = [sampling.dataset.rows[index] for batch in sampling.batch_sampler for index in batch]
        counts = Counter(row["image_id"] for row in planned)
        stats = epoch["train"]
        observed = stats["exposures"]
        expected_classes = {domain: Counter(row["class_id"] for row in planned if row["dataset"] == domain)
                            for domain in DOMAINS}
        replay = observed["amp_replayed_images"]
        if (stats["optimizer_steps"] != len(sampling) or stats["samples"] != len(planned)
                or observed["images"] != counts or observed["domain_classes"] != expected_classes
                or set(replay) - counts.keys()
                or any(not 0 < value <= 7 * counts[key] for key, value in replay.items())
                or sum(replay.values()) != stats["amp_skipped_steps"] * config["batch_size"]
                or epoch["learning_rates"] != {"backbone": config["schedule"][0]["backbone_lr"],
                                               "classifier": config["schedule"][0]["classifier_lr"]}
                or {name: values["samples"] for name, values in epoch["validation"].items()}
                != {name: len(loader.dataset) for name, loader in validators.items()}):
            raise ValueError("Actual Phase 7 training or validation coverage deviates from the plan")
        exposure.update(counts)
        replays.update(replay)
        for domain in DOMAINS:
            classes[domain].update(expected_classes[domain])
    expected_steps = len(sampling) * len(history)
    if any(int(state["step"]) != expected_steps for state in latest["optimizer"]["state"].values()):
        raise ValueError("Optimizer state does not match the fixed step count")
    return best, latest, {"images": dict(exposure), "amp_replayed_images": dict(replays),
                          "domain_classes": {domain: dict(counts) for domain, counts in classes.items()}}


def diagnostic(config, *, name, fraction, device, amp):
    return {**config, "name": name, "category": "debugging", "device": device, "amp": amp,
            "amp_initial_scale": 65536.0 if amp else 1024.0,
            "validation": {domain: {"samples_per_class": 1} for domain in DOMAINS},
            "schedule": [{**config["schedule"][0], "epochs": 2}],
            "adaptation": {**config["adaptation"], "fraction": fraction, "updates_per_epoch": 2}}


def verify_gates(plan, data):
    path = OUT / "verification.json"
    signature = {"plan_sha256": config_hash(plan),
                 "source_files": {name: sha256(ROOT / name) for name in CODE}}
    if path.exists():
        prior = read(path)
        if prior["signature"] != signature:
            raise ValueError("Gate verification no longer matches the frozen plan and implementation")
        evidence = (prior["probes"]["cpu"], prior["probes"]["cpu_resumed"], prior["probes"]["cuda"])
        for result in evidence:
            if [item["status"] for item in ladder()[result["run_id"]]] != ["started", "completed"]:
                raise ValueError("Missing completed debugging evidence")
        for name, digest in prior["check_log_sha256"].items():
            if sha256(OUT / f"{name}.log") != digest:
                raise ValueError("Gate verification log changed")
        return

    cpu = diagnostic(plan["slots"][f"{BASELINE}-42-0"], name="phase7-debug-cpu",
                     fraction="0", device="cpu", amp=False)
    cuda = diagnostic(plan["slots"][f"{LARGE}-42-0.1"], name="phase7-debug-cuda",
                      fraction="0.1", device="cuda", amp=True)
    plain = execute(cpu)
    recovery = {**cpu, "name": "phase7-debug-recovery"}
    paused = execute(recovery, stop_after=1)
    resumed = run_or_recover(recovery)
    mixed = execute(cuda)
    records = ladder()
    _, uninterrupted, _ = verify_run(cpu, plain, data, records)
    _, recovered, _ = verify_run(recovery, resumed, data, records)
    _, final_cuda, _ = verify_run(cuda, mixed, data, records)
    if (paused["status"] != "interrupted" or resumed["origin_run_id"] != paused["run_id"]
            or uninterrupted["history"] != recovered["history"]
            or any(not torch.equal(value, recovered["model"]["state_dict"][key])
                   for key, value in uninterrupted["model"]["state_dict"].items())
            or not mixed["amp"] or not final_cuda["scaler"]):
        raise ValueError("Bounded checkpoint recovery or CUDA AMP verification failed")
    checks = acceptance_checks(OUT)
    if not all(checks.values()):
        raise RuntimeError("Phase 7 gates stopped before scientific training. See local check logs.")
    dump_json(path, {"signature": signature, "probes": {"cpu": plain, "cpu_paused": paused,
                                                       "cpu_resumed": resumed, "cuda": mixed},
                     "checks": checks, "check_log_sha256": {
                         name: sha256(OUT / f"{name}.log") for name in checks}})


def validate_exports(predictions, expected, data):
    from .phase6 import validation_rows

    if set(predictions) != set(DOMAINS):
        raise ValueError("Only both authorized validation domains may be exported")
    for domain in DOMAINS:
        labels = {key: int(row["class_id"]) for key, row in validation_rows(data, domain).items()}
        aligned = align_predictions(predictions[domain], labels)
        _, confusion, _ = evaluate(aligned)
        if confusion[0].tolist() != expected[domain]["confusion_matrix"]:
            raise ValueError("Export differs from checkpoint validation")


def run_matrix(plan, data):
    results = {}
    for number, (key, config) in enumerate(plan["slots"].items(), 1):
        print(f"Phase 7 slot {number}/24: {key}", flush=True)
        result = run_or_recover(config)
        best, latest, exposures = verify_run(config, result, data, ladder())
        reference = {"run_id": result["run_id"], "parent": config["adaptation"]["parent_path"],
                     "parent_sha256": config["adaptation"]["parent_sha256"],
                     "checkpoint": result["best_checkpoint"],
                     "checkpoint_sha256": sha256(ROOT / result["best_checkpoint"]),
                     "config_sha256": config_hash(config), "dataset_checksums": data.checksums,
                     "classes": list(CLASS_NAMES)}
        destination = OUT / "predictions" / f"{key}.json"
        expected = best["history"][-1]["validation"]
        if destination.exists():
            payload = read(destination)
            if payload["reference"] != reference:
                raise ValueError(f"Saved export provenance differs for {key}")
        else:
            payload = {"reference": reference, "validation": export_predictions(best, data, expected)}
            validate_exports(payload["validation"], expected, data)
            dump_json(destination, payload)
        validate_exports(payload["validation"], expected, data)
        results[key] = {**result, "validation": expected, "best_epoch": best["completed_epoch"],
                        "exposures": exposures, "optimizer_updates": sum(
                            row["train"]["optimizer_steps"] for row in latest["history"]),
                        "amp_skips": sum(row["train"]["amp_skipped_steps"] for row in latest["history"]),
                        "predictions_sha256": sha256(destination)}
        dump_json(OUT / "runs.json", results)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "predictions").mkdir(exist_ok=True)
    with _locked(OUT / "runner.lock"):
        data = FrozenData()
        plan = freeze(data)
        path = OUT / "frozen_plan.json"
        if path.exists() and read(path) != plan:
            raise ValueError("Phase 7 plan already exists and differs from current inputs")
        if not path.exists():
            dump_json(path, plan)
        acceptance = OUT / "ACCEPTANCE.md"
        acceptance.write_text("# Phase 7 acceptance\n\n**PENDING.**\n", encoding="utf-8")
        verify_gates(plan, data)
        if args.verify_only:
            print("Phase 7 gates A–C verified. No scientific training launched.", flush=True)
            return
        results = run_matrix(plan, data)
        if len(results) != 24 or freeze(FrozenData()) != plan:
            raise ValueError("Phase 7 matrix or frozen inputs changed")
        from .phase7_report import report

        report(plan, results, data, OUT)
        acceptance.write_text(
            "# Phase 7 acceptance\n\n**PASS.**\n\n"
            "- All 24 scientific slots completed with 75 successful updates and three validation opportunities each.\n"
            "- The six original checkpoints and baseline exports, ledger lineage, P2/L0 settings and frozen data hashes were verified.\n"
            "- Per-image training exposures, half-source/half-target mixed batches, source-only controls and validation exports were checked.\n"
            "- Bounded CPU, CUDA AMP and recovery probes, Phase 0 and the regression suite passed before scientific training.\n"
            "- Only authorized training and development validation splits were used.\n"
            "- Statistical report and plots generated.\n", encoding="utf-8")


if __name__ == "__main__":
    main()
