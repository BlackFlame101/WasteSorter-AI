"""Freeze and execute the single-seed V3 search matrix."""
import argparse

from .acquire_datasets import sha256
from .experiment_log import _locked
from .init_project import ROOT
from .manifest_dataset import FrozenData
from .model_factory import MODEL_SPECS, WEIGHT_CACHE, official_weights
from .phase2b import run_or_recover
from .phase5b1 import read, validate_run
from .train import config_hash, dump_json

OUT = ROOT / "reports/phase5b2"


def prepare():
    prior = read(ROOT / "reports/phase5b1/frozen_plan.json")
    loss_path = ROOT / "reports/phase5b1/selected_loss.json"
    prep_path = ROOT / "reports/phase2b/selected_preprocessing.json"
    loss, prep = read(loss_path), read(prep_path)
    base = prior["configurations"]["L0"]
    protocol = sha256(ROOT / "docs/EXPERIMENTAL_PROTOCOL.md")
    data = FrozenData()
    if (loss["variant"] != "L0" or loss["loss"] != "cross_entropy"
            or loss["training_config_sha256"] != config_hash(base)
            or loss["preprocessing_sha256"] != sha256(prep_path)
            or prep["lineage"] != ["P1", "P2"] or base["preprocessing"] != prep["lineage"]
            or base["preprocessing_settings"] != prep["preprocessing_settings"]
            or base["train"] != {"domain": "trashnet"}
            or base["validation"] != {"trashnet": {}, "realwaste": {}}
            or base["monitor"] != "mean_macro_f1"
            or protocol != prior["protocol_sha256"] or data.checksums != prior["dataset_checksums"]
            or sha256(ROOT / loss["checkpoint"]) != loss["checkpoint_sha256"]):
        raise ValueError("Accepted configuration or frozen provenance differs.")
    reference = read(ROOT / "reports/phase5b1/runs.json")["L0"]
    validate_run(base, reference, prior)
    if (reference["run_id"] != loss["run_id"] or reference["best_checkpoint"] != loss["checkpoint"]):
        raise ValueError("L0 run does not match the selected loss.")
    slots = {}
    for model, spec in MODEL_SPECS.items():
        digest = official_weights(spec.weights, WEIGHT_CACHE, download=False)[1] if spec.weights else None
        center = 0.001 if model == "waste_cnn" else 0.0001
        for index, multiplier in enumerate((0.5, 1.0, 2.0), 1):
            key = f"{model}-H{index}"
            rate = center * multiplier
            config = {**base, "name": f"phase5b2-{key}", "category": "hyperparameter_search",
                      "model": model, "initialization": spec.initialization,
                      "schedule": [{"mode": "full", "epochs": 30,
                                    "backbone_lr": rate, "classifier_lr": rate}]}
            reuse = (digest == prior["weight_sha256"] and
                     {**config, "name": base["name"], "category": base["category"]} == base)
            if reuse:
                config = base
            slots[key] = {"config": config, "config_sha256": config_hash(config),
                          "weight_sha256": digest, "reused_run_id": loss["run_id"] if reuse else None}
    return {"slots": slots, "dataset_checksums": data.checksums, "protocol_sha256": protocol,
            "preprocessing_sha256": sha256(prep_path), "loss_sha256": sha256(loss_path),
            "selection": "Equal-weight mean of TrashNet and RealWaste validation macro F1",
            "tie_policy": "Earliest epoch, then lowest learning rate within each model"}, reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with _locked(OUT / "runner.lock"):
        plan, reference = prepare()
        path = OUT / "frozen_plan.json"
        if path.exists() and read(path) != plan:
            raise ValueError("The frozen search plan differs.")
        if not path.exists():
            dump_json(path, plan)
        print("Frozen matrix (ascending learning rate within each model):", flush=True)
        for key, slot in plan["slots"].items():
            rate = slot["config"]["schedule"][0]["backbone_lr"]
            print(f"{key}: {rate:g}" + (" [reuse L0]" if slot["reused_run_id"] else ""), flush=True)
        if args.plan_only:
            return
        results = {}
        for index, (key, slot) in enumerate(plan["slots"].items(), 1):
            print(f"Phase 5B.2 slot {index}/15: {key}", flush=True)
            config = slot["config"]
            result = reference if slot["reused_run_id"] else run_or_recover(config)
            results[key] = validate_run(config, result, {**plan, "weight_sha256": slot["weight_sha256"]})
            dump_json(OUT / "runs.json", results)
        from .phase5b2_report import finalize
        finalize(results, plan, OUT)


if __name__ == "__main__":
    main()

