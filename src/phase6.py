"""Phase 6 runner. Uses frozen validation metadata and exported logits only."""
from collections import Counter, defaultdict
import hashlib
import json
import os
import subprocess
import sys

import numpy as np
import torch

from .acquire_datasets import sha256
from .experiment_log import _locked
from .init_project import LEDGER, ROOT
from .manifest_dataset import CLASS_NAMES, FrozenData, verified_bytes
from .statistical_evaluation import (
    BOOTSTRAP_SEED, ECE_BINS, RESAMPLES, align_predictions, bootstrap_weights, evaluate,
    interval, seed_summary,
)
from .train import config_hash, dump_json

SOURCE = ROOT / "reports/phase5b3"
OUT = ROOT / "reports/phase6"
DOMAINS = ("trashnet", "realwaste")
SEEDS = (42, 123, 2027)
BASELINE = "waste_cnn"
SMALL = "mobilenet_v3_small_pretrained"
LARGE = "mobilenet_v3_large_pretrained"
EFFICIENT = "efficientnet_b0_pretrained"
SCRATCH = "mobilenet_v3_small_scratch"
MODELS = (BASELINE, SMALL, LARGE, EFFICIENT, SCRATCH)
PAIRS = ((LARGE, EFFICIENT), (LARGE, SMALL), (EFFICIENT, SMALL),
         (SMALL, BASELINE), (LARGE, BASELINE), (EFFICIENT, BASELINE), (SMALL, SCRATCH))


def read(path):
    return json.loads(path.read_bytes())


def validation_rows(data, domain, split="validation"):
    if split != "validation":
        raise PermissionError("Phase 6 permits supported validation only")
    if domain not in DOMAINS:
        raise ValueError("Phase 6 permits only TrashNet and RealWaste")
    return {row["image_id"]: row for row in data.rows
            if (row["dataset"], row["split"], row["label_kind"], row["status"])
            == (domain, split, "supported", "valid")}


def dependency_units(rows, groups, *, precautionary=False):
    """Respect confirmed components and keep split-only links optional."""
    by_id = {group["group_id"]: group for group in groups}
    units = {}
    for image_id, row in rows.items():
        group_id = row["group_id"]
        if not group_id:
            units[image_id] = f"image:{image_id}"
            continue
        group = by_id[group_id]
        components = group.get("identity_components", [group["image_ids"]])
        matches = [component for component in components if image_id in component]
        if len(matches) != 1 or group["exclusion"] or set(group["image_ids"]) - rows.keys():
            raise ValueError("Inconsistent validation dependency group")
        component, = matches
        units[image_id] = f"split:{group_id}" if precautionary else f"component:{min(component)}"
    return [units[image_id] for image_id in sorted(rows)]


def load_inputs():
    data = FrozenData()
    plan = read(SOURCE / "frozen_plan.json")
    if (plan["dataset_checksums"] != data.checksums
            or sha256(ROOT / "docs/EXPERIMENTAL_PROTOCOL.md") != plan["protocol_sha256"]
            or "**PASS.**" not in (SOURCE / "ACCEPTANCE.md").read_text(encoding="utf-8")):
        raise ValueError("Phase 5B.3 acceptance or frozen hashes failed verification")
    groups = json.loads(verified_bytes(data.directory / "duplicate_groups.json",
                                       data.checksums["duplicate_groups.json"]))
    rows = {domain: validation_rows(data, domain) for domain in DOMAINS}
    labels = {domain: {key: int(row["class_id"]) for key, row in values.items()}
              for domain, values in rows.items()}
    runs = read(SOURCE / "runs.json")
    accepted = read(SOURCE / "metrics.json")["runs"]
    expected = {f"{model}-{seed}" for model in MODELS for seed in SEEDS}
    if any(set(matrix) != expected for matrix in (runs, accepted, plan["slots"])):
        raise ValueError("Expected exactly 15 frozen slots")
    if len({run["run_id"] for run in runs.values()}) != len(expected):
        raise ValueError("Expected a distinct run per frozen slot")
    ledger = defaultdict(list)
    for line in (ROOT / LEDGER).read_bytes().splitlines():
        event = json.loads(line)
        ledger[event["run_id"]].append(event)

    exports = {domain: {} for domain in DOMAINS}
    optimization, fingerprints = {}, {}
    for model in MODELS:
        for seed in SEEDS:
            slot = f"{model}-{seed}"
            run, frozen, metric = runs[slot], plan["slots"][slot], accepted[slot]
            start, end = ledger[run["run_id"]]
            digest = config_hash(frozen["config"])
            expected_start = ("started", seed, digest, data.checksums["images.csv"])
            if ((start["status"], start["seed"], start["config_hash"], start["dataset_hash"])
                    != expected_start or end["status"] != "completed" or run["status"] != "completed"
                    or run["config_sha256"] != digest or frozen["config_sha256"] != digest
                    or (frozen["config"]["model"], frozen["config"]["seed"]) != (model, seed)):
                raise ValueError(f"Ledger or frozen configuration mismatch for {slot}")
            path = SOURCE / model / f"predictions-{seed}.json"
            payload = path.read_bytes()
            fingerprints[slot] = hashlib.sha256(payload).hexdigest()
            export = json.loads(payload)
            best_path = ROOT / run["best_checkpoint"]
            best_hash = sha256(best_path)
            reference = {
                "run_id": run["run_id"], "checkpoint": run["best_checkpoint"],
                "checkpoint_sha256": best_hash, "config_sha256": digest,
                "dataset_checksums": data.checksums, "classes": list(CLASS_NAMES),
            }
            if (export["reference"] != reference or metric["checkpoint_sha256"] != best_hash
                    or set(export) != {"reference", "validation"}
                    or set(export["validation"]) != set(DOMAINS)):
                raise ValueError(f"Prediction provenance or split mismatch for {slot}")
            best = torch.load(best_path, map_location="cpu", weights_only=True)
            latest = torch.load(ROOT / run["latest_checkpoint"], map_location="cpu", weights_only=True)
            if any(checkpoint["config"] != frozen["config"] or checkpoint["config_hash"] != digest
                   or checkpoint["dataset_checksums"] != data.checksums
                   for checkpoint in (best, latest)):
                raise ValueError(f"Checkpoint configuration mismatch for {slot}")
            steps = sum(epoch["train"]["optimizer_steps"] for epoch in latest["history"])
            if steps != metric["optimizer_steps"]:
                raise ValueError(f"Optimizer update counts disagree for {slot}")
            optimization[slot] = {"schedule": best["config"]["schedule"], "optimizer_steps": steps}
            for domain in DOMAINS:
                aligned = align_predictions(export["validation"][domain], labels[domain])
                scores, confusion, _ = evaluate(aligned)
                validation = best["history"][-1]["validation"][domain]
                if (confusion[0].tolist() != validation["confusion_matrix"]
                        or validation != metric["validation"][domain]
                        or any(not np.isclose(scores[name][0], validation[name], atol=1e-12, rtol=0)
                               for name in ("accuracy", "macro_f1", "weighted_f1"))):
                    raise ValueError(f"Checkpoint validation metrics disagree for {slot}/{domain}")
                exports[domain][slot] = aligned
    return rows, groups, exports, optimization, fingerprints, plan


def analyze_domain(predictions, units, seed):
    weights = bootstrap_weights(units, seed=seed)
    checkpoints, models, draws, points = {}, {}, {}, {}
    for model in MODELS:
        by_seed = []
        for training_seed in SEEDS:
            slot = f"{model}-{training_seed}"
            prediction = predictions[slot]
            point, confusion, bins = evaluate(prediction)
            sampled, _, _ = evaluate(prediction, weights)
            by_seed.append((point, sampled))
            checkpoints[slot] = {
                "metrics": {name: {"estimate": float(value[0]), "ci95": interval(sampled[name])}
                            for name, value in point.items()},
                "confusion_matrix": confusion[0].astype(int).tolist(),
                "reliability": dict(zip(("count", "confidence_sum", "correct_sum"),
                                        (array[0].tolist() for array in bins), strict=True)),
            }
        models[model] = {
            name: seed_summary([point[name][0] for point, _ in by_seed],
                               [sampled[name] for _, sampled in by_seed])
            for name in point
        }
        draws[model] = np.stack([sampled["macro_f1"] for _, sampled in by_seed])
        points[model] = np.array([point["macro_f1"][0] for point, _ in by_seed])
    paired = [{"first": first, "second": second,
               **seed_summary(points[first] - points[second], draws[first] - draws[second])}
              for first, second in PAIRS]
    sizes = Counter(units)
    result = {"images": len(units), "units": len(sizes),
              "multi_image_units": sum(size > 1 for size in sizes.values()),
              "largest_unit": max(sizes.values()), "bootstrap_seed": seed,
              "checkpoints": checkpoints, "models": models, "paired": paired}
    return result, points, draws


def matched_rates():
    search = ROOT / "reports/phase5b2"
    plan = read(search / "frozen_plan.json")["slots"]
    runs = read(search / "runs.json")
    result = []
    for index in (1, 2, 3):
        pretrained, scratch = (f"{model}-H{index}" for model in (SMALL, SCRATCH))
        rate = plan[pretrained]["config"]["schedule"][0]["backbone_lr"]
        if rate != plan[scratch]["config"]["schedule"][0]["backbone_lr"]:
            raise ValueError("Original learning rates are not matched")
        result.append({"lr": rate, "pretrained": runs[pretrained]["best_score"],
                       "scratch": runs[scratch]["best_score"],
                       "pretrained_epochs": runs[pretrained]["completed_epoch"],
                       "scratch_epochs": runs[scratch]["completed_epoch"]})
    return result


def main():
    if len(sys.argv) != 1:
        raise SystemExit("Usage: python -m src.phase6 (supported validation exports only)")
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "local/matplotlib"))
    from .phase6_report import write_report

    OUT.mkdir(parents=True, exist_ok=True)
    with _locked(OUT / "runner.lock"):
        acceptance = OUT / "ACCEPTANCE.md"
        acceptance.write_text("# Phase 6 acceptance\n\n**PENDING.**\n", encoding="utf-8")
        print("Verifying frozen validation inputs and checkpoint provenance", flush=True)
        rows, groups, exports, training, fingerprints, plan = load_inputs()
        result = {"classes": list(CLASS_NAMES), "split": "validation", "resamples": RESAMPLES,
                  "ece_bins": ECE_BINS, "protocol_sha256": plan["protocol_sha256"],
                  "dataset_checksums": plan["dataset_checksums"], "prediction_sha256": fingerprints,
                  "optimization": training, "matched_rates_seed_42": matched_rates(),
                  "domains": {}, "precautionary_sensitivity": {}}
        points, draws = {}, {}
        for index, domain in enumerate(DOMAINS):
            print(f"Bootstrapping {domain} validation", flush=True)
            units = dependency_units(rows[domain], groups)
            domain_seed = BOOTSTRAP_SEED + index
            result["domains"][domain], points[domain], draws[domain] = analyze_domain(
                exports[domain], units, domain_seed)
            precautionary = dependency_units(rows[domain], groups, precautionary=True)
            if len(set(precautionary)) < len(set(units)):
                sensitivity, _, _ = analyze_domain(exports[domain], precautionary, domain_seed)
                result["precautionary_sensitivity"][domain] = {
                    **{name: sensitivity[name] for name in ("units", "multi_image_units", "largest_unit")},
                    "model_macro_f1": {model: metrics["macro_f1"]
                                       for model, metrics in sensitivity["models"].items()},
                    "paired": sensitivity["paired"],
                }
        first, second = DOMAINS
        result["domain_gap"] = {
            model: seed_summary(points[first][model] - points[second][model],
                                draws[first][model] - draws[second][model]) for model in MODELS
        }
        dump_json(OUT / "statistics.json", result)
        write_report(result, OUT)

        checks = {}
        for name, args in {"phase_0": ["src.check_protocol"],
                           "regression_suite": ["unittest", "discover", "-s", "tests", "-v"]}.items():
            print(f"Running {name}", flush=True)
            check = subprocess.run([sys.executable, "-m", *args], cwd=ROOT,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            (OUT / f"{name}.log").write_bytes(check.stdout)
            checks[name] = check.returncode == 0
        if FrozenData().checksums != plan["dataset_checksums"]:
            raise ValueError("Frozen dataset changed during evaluation")
        passing = all(checks.values())
        lines = ["# Phase 6 acceptance", "", f"**{'PASS' if passing else 'FAIL'}.**", "",
                 "- Frozen V3 protocol, split metadata and all 15 ledger/checkpoint/export links verified.",
                 "- Every export matches its checkpoint confusion matrix and summary scores.",
                 "- Only existing TrashNet and RealWaste validation predictions were evaluated.",
                 "- Statistical report, reliability diagrams and forest plots generated.",
                 "- Completed without training, calibration fitting, threshold tuning or final-test access."]
        lines.extend(f"- {name}: {'PASS' if ok else 'FAIL'}." for name, ok in checks.items())
        acceptance.write_text("\n".join(lines) + "\n", encoding="utf-8")
        if not passing:
            raise SystemExit("Phase 6 verification failed. See local logs.")


if __name__ == "__main__":
    main()
