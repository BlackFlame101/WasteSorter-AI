"""Run the controlled Phase 5B.1 loss comparison and recover interrupted attempts."""

import json
from collections import Counter

from .acquire_datasets import sha256
from .experiment_log import _locked
from .init_project import LEDGER, ROOT
from .manifest_dataset import CLASS_NAMES, FrozenData
from .model_factory import MODEL_SPECS, WEIGHT_CACHE, official_weights
from .phase2b import OUT as PREPROCESSING_REPORTS, run_or_recover
from .phase2b_report import read_snapshot
from .train import config_hash, dump_json, selection_score

OUT = ROOT / "reports/phase5b1"
LOSSES = {"L0": "cross_entropy", "L1": "weighted_cross_entropy", "L2": "label_smoothing"}


def read(path):
    return json.loads(path.read_bytes())


def validate_run(config, run, plan):
    if run["status"] != "completed":
        raise RuntimeError(f"Run {run['run_id']} did not complete.")
    digest = config_hash(config)
    selected = read_snapshot(run["best_checkpoint"])
    latest = read_snapshot(run["latest_checkpoint"])
    for snapshot in (selected, latest):
        if (snapshot["config"] != config or snapshot["config_hash"] != digest
                or snapshot["dataset_checksums"] != plan["dataset_checksums"]
                or snapshot["model"]["metadata"]["weight_sha256"] != plan["weight_sha256"]):
            raise ValueError(f"Configuration or provenance differs for {run['run_id']}.")
    history = latest["history"]
    if any(row["train"]["samples"] != 1668
           or row["validation"]["trashnet"]["samples"] != 359
           or row["validation"]["realwaste"]["samples"] != 618 for row in history):
        raise ValueError("Training or validation split coverage differs.")
    best = max(history, key=lambda row: selection_score(row["validation"], config["monitor"]))
    if (best != selected["history"][-1]
            or selected["completed_epoch"] != best["epoch"]
            or run["best_score"] != selection_score(best["validation"], config["monitor"])):
        raise ValueError("Best checkpoint differs from the frozen selection rule.")
    entries = [json.loads(line) for line in (ROOT / LEDGER).read_text().splitlines()]
    events = [event for event in entries if event["run_id"] == run["run_id"]]
    if ([event["status"] for event in events] != ["started", "completed"]
            or events[0]["config_hash"] != digest):
        raise ValueError("Run ledger does not match the verified configuration.")
    return {**run, "config_sha256": digest, "best_epoch": best["epoch"],
            "amp_skips": sum(row["train"]["amp_skipped_steps"] for row in history),
            "lineage": config["preprocessing"], "loss": config["loss"]}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with _locked(OUT / "runner.lock"):
        chosen_path = PREPROCESSING_REPORTS / "selected_preprocessing.json"
        chosen = read(chosen_path)
        prior = read(PREPROCESSING_REPORTS / "frozen_plan.json")
        p2 = read(PREPROCESSING_REPORTS / "runs.json")["P2"]
        data = FrozenData()
        if chosen["variant"] != "P2" or chosen["lineage"] != ["P1", "P2"]:
            raise ValueError("Expected the accepted P2 preprocessing lineage.")
        base = {**prior["base_configuration"], "name": "phase2b-P2",
                "preprocessing": chosen["lineage"]}
        if base["preprocessing_settings"] != chosen["preprocessing_settings"] or base["smoothing"] != 0.1:
            raise ValueError("Frozen preprocessing or smoothing differs.")
        protocol_hash = sha256(ROOT / "docs/EXPERIMENTAL_PROTOCOL.md")
        _, weight_hash = official_weights(MODEL_SPECS[base["model"]].weights, WEIGHT_CACHE, download=False)
        if (protocol_hash != prior["protocol_sha256"] or data.checksums != prior["dataset_checksums"]
                or weight_hash != prior["weight_sha256"]):
            raise ValueError("The frozen protocol, dataset or pretrained weights changed.")
        train = data.dataset("trashnet", "train")
        counts = Counter(int(row["class_id"]) for row in train.rows)
        if len(train) != 1668 or any(counts[i] == 0 for i in range(len(CLASS_NAMES))):
            raise ValueError("Invalid frozen TrashNet training distribution.")

        reuse = (chosen["training_config_sha256"] == p2["config_sha256"] == config_hash(base)
                 and chosen["run_id"] == p2["run_id"] and chosen["checkpoint"] == p2["best_checkpoint"]
                 and sha256(ROOT / chosen["checkpoint"]) == chosen["checkpoint_sha256"])
        if reuse:
            validate_run(base, p2, prior)
        configs = {"L0": base if reuse else {**base, "name": "phase5b1-L0"}}
        for name in ("L1", "L2"):
            configs[name] = {**base, "name": f"phase5b1-{name}", "loss": LOSSES[name]}
        plan = {
            "configurations": configs, "config_sha256": {k: config_hash(v) for k, v in configs.items()},
            "dataset_checksums": data.checksums, "protocol_sha256": protocol_hash, "weight_sha256": weight_hash,
            "preprocessing_sha256": sha256(chosen_path),
            "train_class_counts": {name: counts[i] for i, name in enumerate(CLASS_NAMES)},
            "class_weights": {name: len(train) / (len(CLASS_NAMES) * counts[i])
                              for i, name in enumerate(CLASS_NAMES)},
            "label_smoothing": 0.1, "selection": prior["selection"], "tie_policy": "Earliest epoch, then earliest loss.",
            "reused_l0": p2["run_id"] if reuse else None,
        }
        plan_path = OUT / "frozen_plan.json"
        if plan_path.exists() and read(plan_path) != plan:
            raise ValueError("The existing loss comparison plan differs.")
        if not plan_path.exists():
            dump_json(plan_path, plan)
        results = {}
        for name, config in configs.items():
            print(f"Phase 5B.1 {name}: {config['loss']}", flush=True)
            if name == "L0" and reuse:
                result = p2
                print(f"Reusing verified P2 run {p2['run_id']}", flush=True)
            else:
                result = run_or_recover(config)
            results[name] = validate_run(config, result, plan)
            dump_json(OUT / "runs.json", results)
        from .phase5b1_report import finalize

        finalize(results, plan, OUT)


if __name__ == "__main__":
    main()
