"""Run Phase 10 using only frozen supported and unknown development validation."""
import io
import os
import sys
from pathlib import Path

import numpy as np
import torch

from .acquire_datasets import sha256
from .benchmarking import configure_threads, summarize, timed
from .calibrated_inference import Inference, configure_fp32, decode
from .calibration import fit_temperature, metrics, probabilities, rejection, threshold_for
from .experiment_log import _locked
from .gradcam import gradcam, overlay
from .init_project import ROOT
from .manifest_dataset import CLASS_NAMES, FrozenData, verified_bytes
from .model_factory import restore_model
from .phase5b1_report import acceptance_checks
from .phase6 import DOMAINS, read
from .phase8 import OUT as BENCHMARK
from .phase9 import OUT as DEPLOYMENT, freeze_file, load_deployment
from .preprocessing import Preprocess
from .statistical_evaluation import Predictions
from .train import config_hash, dump_json

OUT = ROOT / "reports/phase10"
COUNTS = {"trashnet": (359, 41), "realwaste": (618, 498)}
POLICY = {"threshold_aggregation": "Pooled image-micro over both supported and unknown validation domains.",
          "threshold_rule": "Highest inclusive threshold retaining ceil(0.95 * pooled correct) examples.",
          "calibration_selection": "Lowest RealWaste supported validation NLL; exact ties C0, C1, C2.",
          "minimum_correct_retention": .95, "negative_unknown_rejection_below": .30}


def validation_sets(data, split):
    if split not in ("validation", "unknown_validation"):
        raise PermissionError("Phase 10 permits only public development validation splits")
    kinds = ("supported",) if split == "validation" else ("unsupported", "ambiguous")
    sets = {}
    for domain in DOMAINS:
        rows = [row for row in data.rows if (row["dataset"], row["split"], row["status"], row["label_kind"]) in
                {(domain, split, "valid", kind) for kind in kinds}]
        rows.sort(key=lambda row: row["image_id"])
        if len(rows) != COUNTS[domain][split == "unknown_validation"]:
            raise ValueError(f"Unexpected validation coverage for {domain}/{split}")
        sets[domain] = rows
    return sets


def image_bytes(data, row):
    domain, split = row["dataset"], row["split"]
    if domain not in DOMAINS or split not in ("validation", "unknown_validation"):
        raise PermissionError("Image falls outside public development validation")
    path = (data.root / row["relative_path"]).resolve()
    if not path.is_relative_to(data.root / "data/raw" / domain):
        raise ValueError("Image path escapes its frozen public dataset")
    return verified_bytes(path, row["sha256"])


def collect(inference, data, supported, unknown):
    result = {}
    for domain in DOMAINS:
        rows = supported[domain] + unknown[domain]
        scores = np.stack([inference.logits(inference.tensor(decode(image_bytes(data, row)))) for row in rows])
        if scores.shape != (len(rows), 5) or not np.isfinite(scores).all():
            raise ValueError("Unexpected model logits")
        count = len(supported[domain])
        labels = np.array([int(row["class_id"]) for row in supported[domain]])
        result[domain] = (Predictions(tuple(row["image_id"] for row in supported[domain]), labels, scores[:count]),
                          scores[count:])
    return result


def joined(arrays):
    return tuple(np.concatenate(entries) for entries in zip(*arrays, strict=True))


def analyze(logits, unknown_rows):
    temperatures = {"C0": 1.}
    for code, domain in zip(("C1", "C2"), DOMAINS, strict=True):
        prediction, _ = logits[domain]
        temperatures[code] = fit_temperature(prediction.logits, prediction.labels)
    results, curves = {}, {}
    for code, temp in temperatures.items():
        arrays, per_domain = {}, {}
        for domain, (prediction, u_logits) in logits.items():
            predicted = prediction.logits.argmax(axis=1)
            confidence = probabilities(prediction.logits, temp).max(axis=1)
            u_confidence = probabilities(u_logits, temp).max(axis=1)
            arrays[domain] = prediction.labels, predicted, confidence, u_confidence
            per_domain[domain] = metrics(prediction, temp)
        pooled = joined(arrays.values())
        labels, preds, scores, _ = pooled
        cutoff = threshold_for(scores[labels == preds])
        pooled_result = rejection(*pooled, cutoff)
        if 100 * pooled_result["accepted_correct_count"] < 95 * pooled_result["correct_count"]:
            raise RuntimeError("Pooled retention requirement failed")
        domains = {}
        for domain, values in arrays.items():
            by_category = {}
            for key in sorted({(row["label_kind"], row["source_label"]) for row in unknown_rows[domain]}):
                category = [index for index, row in enumerate(unknown_rows[domain])
                            if (row["label_kind"], row["source_label"]) == key]
                selections = values[-1][category]
                by_category[" / ".join(key)] = {"count": len(category),
                                               "rejection": float((selections < cutoff).mean())}
            domains[domain] = {**per_domain[domain], **rejection(*values, cutoff), "unknown_categories": by_category}
        results[code] = {"temperature": temp, "threshold": cutoff, "pooled": pooled_result, "domains": domains}
        curves[code] = {"pooled": pooled, **arrays}
    return results, curves


def examples(inference, data, supported, unknown, logits, code, out):
    records = []
    for domain, (pred, u_logits) in logits.items():
        labels, top = pred.labels, pred.logits.argmax(axis=1)
        confidence = probabilities(pred.logits, inference.policy["temperature"]).max(axis=1)
        correct, wrong = np.flatnonzero(labels == top), np.flatnonzero(labels != top)
        # Difficult here means a correctly classified example with the lowest confidence.
        selected = [("correct", supported[domain][int(correct[np.argmax(confidence[correct])])]),
                    ("difficult", supported[domain][int(correct[np.argmin(confidence[correct])])])]
        if len(wrong):
            selected.append(("incorrect", supported[domain][int(wrong[np.argmax(confidence[wrong])])]))
        for kind in ("unsupported", "ambiguous"):
            indexes = [index for index, row in enumerate(unknown[domain]) if row["label_kind"] == kind]
            if indexes:
                unknown_scores = probabilities(u_logits[indexes], inference.policy["temperature"]).max(axis=1)
                selected.append((kind, unknown[domain][indexes[int(unknown_scores.argmax())]]))
        for category, row in selected:
            result = inference.classify(image_bytes(data, row), explain=True)
            explanation = result.pop("gradcam")
            image = explanation.pop("overlay")
            filename = f"{code}-{domain}-{category}.jpg"
            image.save(out / filename, quality=90)
            records.append({"file": filename, "domain": domain, "example_type": category,
                            "source_label": row["source_label"], "image_id": row["image_id"],
                            **{key: result[key] for key in ("predicted_class", "confidence", "accepted")},
                            **explanation})
    return records


def latency(model, data, supported, plan, policy):
    lookups = {domain: {row["image_id"]: row for row in rows} for domain, rows in supported.items()}
    cached = {key: [image_bytes(data, lookups[domain][image_id]) for domain, image_id in entries]
              for key, entries in plan["images"].items()}
    configure_threads(plan["scenarios"]["cpu_primary"]["threads"])
    transform = Preprocess(policy["preprocessing_settings"], ("P1", "P2"), training=False)
    infer = Inference(model, torch.device("cpu"), transform, policy)

    def uncalibrated(contents):
        logits = infer.logits(infer.tensor(decode(contents)))
        scores = probabilities(logits)
        return int(scores.argmax()), float(scores.max())

    raw, calibrated = [], []
    for _ in range(3):
        for contents in cached["warmup"]:
            uncalibrated(contents)
            infer.classify(contents)
        for index, contents in enumerate(cached["measured"]):
            operations = [(uncalibrated, raw), (infer.classify, calibrated)]
            for operation, times in (operations if index % 2 == 0 else reversed(operations)):
                times.append(timed(lambda: operation(contents))[1])
    # Grad-CAM includes end-to-end calibrated classification, map generation and overlay.
    selected = cached["measured"][:30]
    for contents in cached["warmup"][:5]:
        infer.classify(contents, explain=True)
    cams = [timed(lambda: infer.classify(contents, explain=True))[1] for contents in selected]
    raw_stats, calibrated_stats = summarize(raw), summarize(calibrated)
    return {"cpu_threads": torch.get_num_threads(), "warmup_per_repeat": 50, "repeats": 3,
            "uncalibrated": raw_stats, "calibrated": calibrated_stats,
            "paired_mean_overhead_ms": float(np.mean(np.asarray(calibrated) - raw)),
            "p95_difference_ms": calibrated_stats["p95_ms"] - raw_stats["p95_ms"],
            "gradcam_end_to_end": summarize(cams), "gradcam_warmups": 5,
            "samples_ms": {"uncalibrated": raw, "calibrated": calibrated, "gradcam": cams},
            "limit_ms": plan["benchmark"]["primary"]["p95_ms_max"]}


def main():
    if sys.argv[1:]:
        raise SystemExit("Usage: python -m src.phase10")
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "local/matplotlib"))
    from .phase10_report import report

    OUT.mkdir(parents=True, exist_ok=True)
    with _locked(OUT / "runner.lock"):
        acceptance = OUT / "ACCEPTANCE.md"
        acceptance.write_text("# Phase 10 acceptance\n\n**PENDING.**\n", encoding="utf-8")
        if "**PASS.**" not in (DEPLOYMENT / "ACCEPTANCE.md").read_text(encoding="utf-8"):
            raise ValueError("Phase 9 acceptance is required")
        manifest_path = DEPLOYMENT / "deployment_manifest.json"
        manifest = read(manifest_path)
        frozen = read(DEPLOYMENT / "phase12_checkpoints.json")
        plan = read(BENCHMARK / "frozen_plan.json")
        data = FrozenData()
        if (any(source["dataset_checksums"] != data.checksums for source in (manifest, frozen, plan))
                or sha256(ROOT / "docs/EXPERIMENTAL_PROTOCOL.md") != manifest["protocol_sha256"]
                or sha256(ROOT / "reports/phase2b/selected_preprocessing.json") != manifest["preprocessing_sha256"]
                or sha256(ROOT / "reports/phase5b1/selected_loss.json") != manifest["loss_sha256"]
                or read(ROOT / "reports/phase9/selection_trace.json")["selected"] != manifest["selected_candidate"]):
            raise ValueError("Phase 10 frozen inputs differ")
        scope = frozen["baseline_and_adapted"]
        selected = scope["phase7"]["mobilenet_v3_large_pretrained-42-0.25"]
        baseline = scope["phase5b3"]["waste_cnn-42"]
        if any(selected[field] != manifest[field] for field in ("checkpoint", "checkpoint_sha256", "config_sha256")):
            raise ValueError("Deployment checkpoint differs from the Phase 12 freeze")
        freeze_file(OUT / "validation_protocol.json", {
            **POLICY, "classes": list(CLASS_NAMES), "checkpoint_hashes": {
                "waste_cnn": baseline["checkpoint_sha256"], "deployment": selected["checkpoint_sha256"]},
            "manifest_sha256": sha256(manifest_path), "dataset_checksums": data.checksums})
        supported, unknown = (validation_sets(data, split) for split in ("validation", "unknown_validation"))
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for Phase 10 compatibility verification")
        torch.set_num_interop_threads(1)
        configure_threads(plan["scenarios"]["cpu_primary"]["threads"])
        configure_fp32()
        reference = Path(baseline["checkpoint"])
        if not (ROOT / reference).resolve().is_relative_to(ROOT / "experiments"):
            raise ValueError("Baseline checkpoint escapes experiment directory")
        snapshot = torch.load(io.BytesIO(verified_bytes(ROOT / reference, baseline["checkpoint_sha256"])),
                              map_location="cpu", weights_only=True)
        if (config_hash(snapshot["config"]) != baseline["config_sha256"]
                or snapshot["dataset_checksums"] != data.checksums or tuple(snapshot["classes"]) != CLASS_NAMES
                or snapshot["config"]["preprocessing"] != manifest["config"]["preprocessing"]
                or snapshot["config"]["preprocessing_settings"] != manifest["config"]["preprocessing_settings"]):
            raise ValueError("Frozen WasteCNN snapshot differs")
        settings = manifest["config"]["preprocessing_settings"]
        weights_path = DEPLOYMENT / manifest["weights_file"]
        models = {"waste_cnn": restore_model(snapshot["model"]).float().eval(),
                  "deployment": load_deployment(weights_path, manifest)}
        torch_device = torch.device("cuda:0")
        all_results, all_curves, example_records = {}, {}, {}
        examples_path = OUT / "gradcam"
        examples_path.mkdir(exist_ok=True)
        for code, model in models.items():
            print(f"Collecting FP32 validation logits and fitting temperatures for {code}", flush=True)
            infer = Inference(model, torch_device, Preprocess(settings, ("P1", "P2"), training=False), {})
            logits = collect(infer, data, supported, unknown)
            dump_json(OUT / f"{code}_validation_logits.json", {
                domain: {"supported": [{"image_id": key, "label": int(label), "logits": values.tolist()}
                                       for key, label, values in zip(p.image_ids, p.labels, p.logits, strict=True)],
                         "unknown": [{"image_id": row["image_id"], "kind": row["label_kind"],
                                      "category": row["source_label"], "logits": values.tolist()}
                                     for row, values in zip(unknown[domain], u, strict=True)]}
                for domain, (p, u) in logits.items()})
            all_results[code], all_curves[code] = analyze(logits, unknown)
            preferred = min(all_results[code], key=lambda key: all_results[code][key]["domains"]["realwaste"]["nll"])
            choice = all_results[code][preferred]
            infer.policy = {"configuration": preferred, "temperature": choice["temperature"],
                            "threshold": choice["threshold"]}
            example_records[code] = examples(infer, data, supported, unknown, logits, code, examples_path)
            model.cpu()
        result = all_results["deployment"][preferred]
        policy = {"schema": 1, **POLICY, "deployment_manifest_sha256": sha256(manifest_path),
                  "weights_sha256": manifest["weights_sha256"], "checkpoint_sha256": manifest["checkpoint_sha256"],
                  "model": manifest["model_identifier"], "candidate": manifest["selected_candidate"],
                  "seed": manifest["seed"], "class_order": list(CLASS_NAMES), "configuration": preferred,
                  "temperature": result["temperature"], "threshold": result["threshold"],
                  "preprocessing_settings": settings, "fit_split": {"C0": None, "C1": "trashnet/validation",
                                                                   "C2": "realwaste/validation"}[preferred]}
        print("Measuring paired CPU classification and optional Grad-CAM latency", flush=True)
        timings = latency(models["deployment"], data, supported, plan, policy)
        dump_json(OUT / "latency.json", timings)
        dump_json(OUT / "metrics.json", all_results)
        dump_json(OUT / "gradcam_examples.json", example_records)
        report(all_results, all_curves, example_records, timings, policy, OUT)
        checks = acceptance_checks(OUT)
        if sha256(weights_path) != manifest["weights_sha256"] or FrozenData().checksums != data.checksums:
            raise ValueError("Frozen weights or dataset changed during execution")
        pass_latency = timings["calibrated"]["p95_ms"] <= timings["limit_ms"]
        passed = all(checks.values()) and pass_latency
        if passed:
            freeze_file(OUT / "calibration_policy.json", policy)
        acceptance.write_text(
            "# Phase 10 acceptance\n\n" + ("**PASS.**" if passed else "**FAIL.**") + "\n\n"
            "- Verified frozen weights and both permitted public validation partitions.\n"
            "- C0/C1/C2 preserved all supported argmax predictions and classification metrics.\n"
            "- Every optimized threshold preserved at least 95% pooled correct retention.\n"
            f"- Calibrated CPU p95 {timings['calibrated']['p95_ms']:.3f} ms. "
            f"Primary target: {'PASS' if pass_latency else 'FAIL'}.\n"
            "- Phase 0 protocol and regression suite: "
            f"{'PASS' if all(checks.values()) else 'FAIL'}.\n"
            "- Final-test and personal images were excluded.\n", encoding="utf-8")
        if not passed:
            raise RuntimeError("Phase 10 verification failed")


if __name__ == "__main__":
    main()
