"""Apply V3 deployment selection and freeze the Phase 12 checkpoint references."""
from decimal import Decimal
import io
import json
import os
import sys
from unittest.mock import patch

import cv2
import torch
import yaml

from .acquire_datasets import sha256
from .benchmark_host import inventory
from .benchmarking import Pipeline, configure_threads, prepare, summarize
from .experiment_log import _locked
from .init_project import ROOT
from .manifest_dataset import CLASS_NAMES, FrozenData, verified_bytes
from .model_factory import checkpoint_payload, restore_model
from .phase5b1_report import acceptance_checks
from .phase6 import DOMAINS, read
from .phase7 import ladder
from .phase8 import OUT as BENCHMARK, encoded_images, freeze, load_model, verify_output
from .preprocessing import Preprocess
from .train import config_hash, dump_json
from .training_checkpoint import atomic_write

OUT = ROOT / "reports/phase9"
ATOL, RTOL = 1e-6, 1e-5
RULE = {"primary_metric": "mean_realwaste_validation_macro_f1", "require_primary_latency_target": True,
        "macro_f1_margin": .01, "relative_latency_margin": .05,
        "prefer_smaller_model_within_latency_margin": True}


def selection(candidates, limit, rule):
    """Use decimal arithmetic so exact protocol boundaries are inclusive."""
    def score(key):
        return Decimal(str(candidates[key]["accuracy"]["realwaste"]["mean"]))

    def latency(key):
        return Decimal(str(candidates[key]["cpu_primary_p95_ms"]))

    eligible = sorted((key for key in candidates if latency(key) <= Decimal(str(limit))),
                      key=score, reverse=True)
    trace = {"primary_limit_ms": limit, "eligible_ranked_by_realwaste_f1": eligible,
             "excluded_by_latency": [key for key in candidates if key not in eligible],
             "accuracy_shortlist_by_latency": [], "weights_tiebreak_pool": [], "selected": None}
    if not eligible:
        return trace
    maximum = score(eligible[0])
    cutoff = maximum - Decimal(str(rule["macro_f1_margin"]))
    shortlist = sorted((key for key in eligible if score(key) >= cutoff), key=latency)
    fastest = latency(shortlist[0])
    latency_cutoff = fastest * (1 + Decimal(str(rule["relative_latency_margin"])))
    pool = [key for key in shortlist if latency(key) <= latency_cutoff]

    def preference(key):
        return candidates[key]["weights_bytes"], latency(key)

    best_tuple = min(map(preference, pool))
    winners = [key for key in pool if preference(key) == best_tuple]
    if len(winners) != 1:
        raise ValueError("V3 leaves an exact storage and latency tie unresolved")
    trace.update(best_realwaste_f1=float(maximum), minimum_shortlist_f1=float(cutoff),
                 fastest_shortlist_p95_ms=float(fastest), maximum_tiebreak_p95_ms=float(latency_cutoff),
                 accuracy_shortlist_by_latency=shortlist, weights_tiebreak_pool=pool, selected=winners[0])
    return trace


def frozen_checkpoints(plan, data):
    """Bind every accepted baseline/control/adapted best snapshot to its ledger and export."""
    records = ladder()
    groups = {}
    for phase in ("phase5b3", "phase7"):
        source = ROOT / "reports" / phase
        frozen = read(source / "frozen_plan.json")
        if phase == "phase5b3":
            runs = read(source / "metrics.json")["runs"]
            export_hashes = read(ROOT / "reports/phase6/statistics.json")["prediction_sha256"]
        else:
            runs = read(source / "runs.json")
            export_hashes = {key: run["predictions_sha256"] for key, run in runs.items()}
        if (len(runs) != (15 if phase == "phase5b3" else 24) or set(runs) != set(frozen["slots"])
                or frozen["dataset_checksums"] != data.checksums or set(export_hashes) != set(runs)):
            raise ValueError(f"Unexpected checkpoint matrix in {phase}")
        entries = {}
        for key, run in runs.items():
            config = frozen["slots"][key]
            if phase == "phase5b3":
                config = config["config"]
                export_path = source / config["model"] / f"predictions-{config['seed']}.json"
            else:
                export_path = source / "predictions" / f"{key}.json"
            prediction = json.loads(verified_bytes(export_path, export_hashes[key]))
            reference = prediction["reference"]
            digest = config_hash(config)
            checkpoint = (ROOT / run["best_checkpoint"]).resolve()
            if not checkpoint.is_relative_to((ROOT / "experiments").resolve()):
                raise ValueError(f"Invalid checkpoint path for {key}")
            events = records[run["run_id"]]
            if (run["status"] != "completed" or set(prediction["validation"]) != set(DOMAINS)
                    or [event["status"] for event in events] != ["started", "completed"]
                    or events[0]["seed"] != config["seed"] or events[0]["config_hash"] != digest
                    or events[0]["dataset_hash"] != data.checksums["images.csv"]
                    or events[1]["details"]["best_checkpoint"] != run["best_checkpoint"]
                    or reference["run_id"] != run["run_id"] or reference["config_sha256"] != digest
                    or reference["checkpoint"] != run["best_checkpoint"]
                    or reference["dataset_checksums"] != data.checksums
                    or reference["classes"] != list(CLASS_NAMES)
                    or config["preprocessing"] != plan["lineage"]
                    or config["preprocessing_settings"] != plan["preprocessing"]
                    or config["loss"] != "cross_entropy"):
                raise ValueError(f"Frozen lineage or configuration differs for {key}")
            state = torch.load(io.BytesIO(verified_bytes(checkpoint, reference["checkpoint_sha256"])),
                               map_location="cpu", weights_only=True)
            if (state["config"] != config or state["config_hash"] != digest
                    or state["dataset_checksums"] != data.checksums or tuple(state["classes"]) != CLASS_NAMES
                    or state["history"][-1]["validation"] != run["validation"]
                    or state["model"]["metadata"]["model_id"] != config["model"]):
                raise ValueError(f"Checkpoint payload differs for {key}")
            if phase == "phase7":
                parent = groups["phase5b3"][f"{config['model']}-{config['seed']}"]
                if (reference["parent"] != parent["checkpoint"]
                        or reference["parent_sha256"] != parent["checkpoint_sha256"]
                        or config["adaptation"]["parent_path"] != parent["checkpoint"]
                        or config["adaptation"]["parent_sha256"] != parent["checkpoint_sha256"]
                        or state["origin_run_id"] != run["origin_run_id"]):
                    raise ValueError(f"Original adaptation parent differs for {key}")
            entries[key] = {**reference, "config": config, "validation_metrics": run["validation"],
                            "best_epoch": state["completed_epoch"], "prediction_export_sha256": export_hashes[key]}
        groups[phase] = entries
    return groups


def load_deployment(weights, manifest):
    """Restore the FP32 model using only local state and its deployment manifest."""
    state = torch.load(io.BytesIO(verified_bytes(weights, manifest["weights_sha256"])),
                       map_location="cpu", weights_only=True)
    if set(manifest["model_payload"]) != {"metadata", "backbone_frozen"}:
        raise ValueError("Deployment manifest contains unexpected model state")
    payload = dict(manifest["model_payload"])
    payload["metadata"] = {**payload["metadata"], "class_names": tuple(payload["metadata"]["class_names"])}
    with patch("src.model_factory.official_weights", side_effect=AssertionError("Offline load required")):
        return restore_model({**payload, "state_dict": state}).float().eval()


def validate_logits(original, exported, images, transform, device):
    original.to(device)
    exported.to(device)
    max_error = 0.
    with torch.inference_mode():
        for encoded in images:
            image = prepare(encoded, transform)
            if not torch.equal(image, prepare(encoded, transform)):
                raise ValueError("P2 evaluation preprocessing is nondeterministic")
            image = image.to(device)
            expected, actual = original(image), exported(image)
            if (actual.shape != (1, len(CLASS_NAMES)) or actual.dtype != torch.float32
                    or not torch.isfinite(actual).all() or not torch.equal(expected.argmax(1), actual.argmax(1))):
                raise ValueError("Invalid raw logits or changed predicted class")
            torch.testing.assert_close(actual, expected, rtol=RTOL, atol=ATOL)
            max_error = max(max_error, (expected - actual).abs().max().item())
    return {"matching_top1": len(images), "max_abs_logit_error": max_error}


def verify_deployment(original, model, data, plan):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required to verify the deployment artifact")
    spec = plan["scenarios"]["cpu_primary"]
    configure_threads(spec["threads"])
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if inventory() != read(BENCHMARK / "hardware_private.json"):
        raise ValueError("Verification host settings differ from Phase 8")
    warmup, measured = (encoded_images(data, plan["images"][name]) for name in ("warmup", "measured"))
    transform = Preprocess(plan["preprocessing"], tuple(plan["lineage"]), training=False)
    print("Verifying exported FP32 logits on CPU and CUDA", flush=True)
    equivalence = {name: validate_logits(original, model, warmup + measured, transform, torch.device(name))
                   for name in ("cpu", "cuda:0")}
    original.cpu()
    model.cpu()
    pipeline = Pipeline(model, transform, torch.device("cpu"))
    # Reuse the Phase 8 per-image workload so the checks have the same stage timing context.
    trials = []
    with torch.inference_mode():
        for index in range(plan["benchmark"]["repeats"]):
            print(f"Export CPU latency verification {index + 1}/3", flush=True)
            for encoded in warmup:
                pipeline.measure(encoded)
            trials.append([pipeline.measure(encoded)["end_to_end"] for encoded in measured])
    summary = summarize([elapsed for trial in trials for elapsed in trial])
    limit = plan["benchmark"]["primary"]["p95_ms_max"]
    return {"equivalence": equivalence, "atol": ATOL, "rtol": RTOL, "scenarios": ["cpu", "cuda:0"],
            "warmup_per_repeat": len(warmup), "repeat_samples_ms": trials,
            "repeat_p95_ms": [summarize(trial)["p95_ms"] for trial in trials],
            "cpu_threads": spec["threads"], "end_to_end": summary,
            "primary_limit_ms": limit, "primary_pass": summary["p95_ms"] <= limit}


def freeze_file(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError(f"Existing freeze differs for {path.name}")
    else:
        dump_json(path, value)


def main():
    if sys.argv[1:]:
        raise SystemExit("Usage: python -m src.phase9")
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "local/matplotlib"))
    from .phase9_report import report

    OUT.mkdir(parents=True, exist_ok=True)
    with _locked(OUT / "runner.lock"):
        acceptance = OUT / "ACCEPTANCE.md"
        acceptance.write_text("# Phase 9 acceptance\n\n**PENDING.**\n", encoding="utf-8")
        if "**PASS.**" not in (BENCHMARK / "ACCEPTANCE.md").read_text(encoding="utf-8"):
            raise ValueError("Phase 8 must have passed acceptance")
        data = FrozenData()
        plan = read(BENCHMARK / "frozen_plan.json")
        if freeze(data) != plan or len(plan["candidates"]) != 13:
            raise ValueError("Phase 8 frozen plan changed")
        rule = yaml.safe_load((ROOT / "configs/experiments.yaml").read_bytes())["selection"]
        if rule != RULE:
            raise ValueError("V3 selection settings differ")
        print("Verifying 39 checkpoint references and 13 benchmark records", flush=True)
        checkpoints = frozen_checkpoints(plan, data)
        results = {}
        for identifier, candidate in plan["candidates"].items():
            directory = BENCHMARK / "candidates" / identifier
            raw = read(directory / "benchmark.json")
            verify_output(raw, candidate, plan, directory)
            phase = "phase7" if "-adapt-" in identifier else "phase5b3"
            reference = checkpoints[phase][candidate["key"]]
            if any(candidate[field] != reference[field] for field in (
                    "checkpoint", "checkpoint_sha256", "config_sha256", "run_id")):
                raise ValueError(f"Benchmark and Phase 12 freeze disagree for {identifier}")
            config = reference["config"]
            results[identifier] = {**candidate, "adaptation_fraction": config.get("adaptation", {}).get("fraction"),
                                   "benchmark_sha256": sha256(directory / "benchmark.json"),
                                   "benchmark": {name: scenario["summary"] for name, scenario in raw["scenarios"].items()},
                                   "complexity": raw["complexity"], "weights_bytes": raw["storage"]["inference_weights_bytes"],
                                   "weights_sha256": raw["storage"]["weights_sha256"],
                                   **{f"{name}_p95_ms": scenario["summary"]["end_to_end"]["p95_ms"]
                                      for name, scenario in raw["scenarios"].items()}}
        primary = plan["benchmark"]["primary"]["p95_ms_max"]
        secondary = plan["benchmark"]["secondary"]["p95_ms_max"]
        for value in results.values():
            value.update(primary_pass=value["cpu_primary_p95_ms"] <= primary,
                         secondary_pass=value["cpu_secondary_p95_ms"] <= secondary)
        trace = selection(results, primary, rule)
        freeze_file(OUT / "selection_trace.json", trace)
        winner = trace["selected"]
        if winner is None:
            raise RuntimeError("No configuration meets the primary latency target")
        selected = results[winner]
        phase = "phase7" if "-adapt-" in winner else "phase5b3"
        reference = checkpoints[phase][selected["key"]]
        print(f"V3 selected {winner}, seed {selected['seed']}", flush=True)
        original = load_model(ROOT / reference["checkpoint"], selected, plan)
        payload = checkpoint_payload(original)
        payload.pop("state_dict")
        payload["metadata"]["class_names"] = list(payload["metadata"]["class_names"])
        manifest = {"schema": 1, "selected_candidate": winner, "seed": selected["seed"],
                    "model_identifier": selected["model"], "architecture": "MobileNetV3-Large" if
                    selected["model"].startswith("mobilenet_v3_large") else selected["model"],
                    "adaptation_fraction": selected["adaptation_fraction"],
                    "target_training_images": {"0": 0, "0.1": 154, "0.25": 386, "0.5": 772}.get(
                        selected["adaptation_fraction"], 0),
                    "class_order": list(CLASS_NAMES), "model_payload": payload,
                    "checkpoint": reference["checkpoint"], "checkpoint_sha256": reference["checkpoint_sha256"],
                    "parent_checkpoint": reference.get("parent"), "parent_checkpoint_sha256": reference.get("parent_sha256"),
                    "config": reference["config"], "config_sha256": reference["config_sha256"],
                    "protocol_sha256": plan["protocol_sha256"], "dataset_checksums": data.checksums,
                    "preprocessing_sha256": sha256(ROOT / "reports/phase2b/selected_preprocessing.json"),
                    "loss_sha256": sha256(ROOT / "reports/phase5b1/selected_loss.json"),
                    "seed_42_validation_metrics": reference["validation_metrics"],
                    "three_seed_validation_macro_f1": selected["accuracy"],
                    "phase8_fp32_benchmark": selected["benchmark"], "phase8_raw_benchmark_sha256": selected["benchmark_sha256"],
                    "weights_file": "deployment_weights.pt", "weights_bytes": selected["weights_bytes"],
                    "weights_sha256": selected["weights_sha256"], "rule": rule, "selection_trace": trace,
                    "selection_justification": "V3 latency filter, RealWaste F1 shortlist, then primary p95 and weights tolerance.",
                    "export_verification_file": "deployment_verification.json"}

        weights = OUT / manifest["weights_file"]
        original_bytes = verified_bytes(BENCHMARK / "candidates" / winner / "weights.pt", selected["weights_sha256"])
        if weights.exists():
            verified_bytes(weights, selected["weights_sha256"])
        else:
            atomic_write(weights, lambda stream: stream.write(original_bytes))
        model = load_deployment(weights, manifest)
        evidence = verify_deployment(original, model, data, plan)
        evidence["weights_sha256"] = selected["weights_sha256"]
        dump_json(OUT / "deployment_verification.json", evidence)
        report(results, trace, evidence, OUT)
        checks = acceptance_checks(OUT)
        if FrozenData().checksums != plan["dataset_checksums"]:
            raise ValueError("Frozen data changed during verification")
        passing = all(checks.values()) and evidence["primary_pass"]
        if passing:
            freeze_file(OUT / "phase12_checkpoints.json", {"schema": 1, "dataset_checksums": data.checksums,
                                                          "baseline_and_adapted": checkpoints})
            freeze_file(OUT / "deployment_manifest.json", manifest)
        lines = ["# Phase 9 acceptance", "", f"**{'PASS' if passing else 'FAIL'}.**", "",
                 "- Verified 13 benchmark records and 39 accepted baseline, control and adaptation checkpoint references.",
                 "- Applied the frozen V3 selection rule and computed the three-objective validation Pareto frontier.",
                 "- Verified the local weights-only artifact and five FP32 logits against its parent checkpoint on CPU and CUDA.",
                 f"- Exported primary p95 {evidence['end_to_end']['p95_ms']:.3f} ms. "
                 f"Target: {'PASS' if evidence['primary_pass'] else 'FAIL'}.",
                 "- Only supported development validation photographs were opened."]
        lines.extend(f"- {name}: {'PASS' if ok else 'FAIL'}." for name, ok in checks.items())
        acceptance.write_text("\n".join(lines) + "\n", encoding="utf-8")
        if not passing:
            raise RuntimeError("Phase 9 verification failed. See local reports and logs.")


if __name__ == "__main__":
    main()
