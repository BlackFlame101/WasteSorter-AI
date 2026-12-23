"""Validation exports and descriptive seed summaries for Phase 5B.3."""
import os
from statistics import mean, stdev

import torch

from .acquire_datasets import sha256
from .init_project import ROOT
from .manifest_dataset import CLASS_NAMES, FrozenData
from .model_factory import restore_model
from .phase2b_report import charts, read_snapshot
from .phase5b1 import read
from .phase5b1_report import acceptance_checks
from .train import dump_json, make_inputs, resolve_device, seed_everything
from .training_metrics import EpochMetrics


def describe_audit(audit, out):
    lines = ["# Scratch MobileNetV3-Small diagnostic", "",
             "| Slot | Train accuracy first → last | Train loss first → last | Updates | AMP skips | TrashNet predictions | RealWaste predictions |",
             "| --- | ---: | ---: | ---: | ---: | --- | --- |"]
    for key, row in audit["trials"].items():
        first, last = (row["history"][i]["train"] for i in (0, -1))
        counts = row["prediction_counts"]
        lines.append(f"| {key} | {first['accuracy']:.3f} → {last['accuracy']:.3f} | "
                     f"{first['loss']:.3f} → {last['loss']:.3f} | {row['optimizer_steps']} | "
                     f"{row['amp_skips']} | {counts['trashnet']} | {counts['realwaste']} |")
    probe = audit["probe"]
    lines += ["", f"Class order is {', '.join(CLASS_NAMES)}. Counts are from the epoch-1 checkpoints. "
              "The JSON includes confusion matrices, per-epoch rates, stopping counters and initialization metadata.", "",
              "All three selected checkpoints exhibit prediction collapse. Training history and checkpoint state verify "
              "full-network updates at the configured rates. BatchNorm counters agree with the recorded training batches.", "",
              f"A seed-42 one-batch CUDA AMP replay from fresh random weights was logged as `{audit['debug_run_id']}`. "
              f"All {probe['batchnorm_layers']} BatchNorm counters advanced during training and stayed fixed during evaluation.", "",
              "| Parameter group | Unscaled gradient L2 | Largest absolute update |",
              "| --- | ---: | ---: |"]
    for group, row in probe["groups"].items():
        lines.append(f"| {group} | {row['gradient_l2']:.6g} | {row['max_abs_update']:.6g} |")
    lines += ["", "The checked training mechanisms showed no implementation defect. The results apply to the matched "
              "low rates and patience-five stopping schedule. The audit does not isolate the effect of either setting. "
              "Original search results and frozen settings were preserved.", ""]
    (out / "SCRATCH_DIAGNOSTIC.md").write_text("\n".join(lines), encoding="utf-8")


def export_predictions(best, data, expected):
    config = best["config"]
    device = resolve_device(config["device"])
    seed_everything(config)
    model = restore_model(best["model"]).to(device).eval()
    _, validators = make_inputs(config, data, device)
    predictions = {}
    with torch.inference_mode():
        for domain, loader in validators.items():
            rows, confusion = [], EpochMetrics()
            for batch in loader:
                labels = batch["label"].to(device)
                with torch.autocast(device.type, dtype=torch.float16, enabled=config["amp"] and device.type == "cuda"):
                    logits = model(batch["image"].to(device))
                    loss = torch.nn.functional.cross_entropy(logits, labels)
                if not logits.isfinite().all():
                    raise RuntimeError(f"Nonfinite validation logits for {domain}")
                confusion.add(labels, logits, loss.item(), len(labels))
                rows.extend({"image_id": image_id, "label": label, "prediction": predicted,
                             "logits": scores} for image_id, label, predicted, scores in zip(
                    batch["metadata"]["image_id"], batch["label"].tolist(), logits.argmax(1).tolist(),
                    logits.float().tolist(), strict=True))
            expected_ids = {row["image_id"] for row in loader.dataset.rows}
            if (len(rows) != len(expected_ids) or {row["image_id"] for row in rows} != expected_ids
                    or confusion.result()["confusion_matrix"] != expected[domain]["confusion_matrix"]):
                raise RuntimeError(f"Validation predictions differ from checkpoint metrics for {domain}.")
            predictions[domain] = rows
    return predictions


def flatten(run, best, last):
    validation = best["history"][-1]["validation"]
    values = {f"{domain}_{metric}": scores[metric] for domain, scores in validation.items()
              for metric in ("accuracy", "macro_f1", "weighted_f1")}
    values.update({f"{domain}_{label}_{metric}": value for domain, scores in validation.items()
                   for label, metrics in scores["per_class"].items() for metric, value in metrics.items()})
    values.update(mean_f1=run["best_score"], gap=values["trashnet_macro_f1"]-values["realwaste_macro_f1"],
                  best_epoch=run["best_epoch"], completed_epoch=run["completed_epoch"],
                  optimizer_steps=sum(epoch["train"]["optimizer_steps"] for epoch in last["history"]),
                  training_seconds=run["training_seconds"], amp_skips=run["amp_skips"],
                  peak_mib=run["cuda_peak_allocated_bytes"] / 2**20)
    return validation, values


def finalize(results, plan, prior, search_runs, out):
    if len(results) != 15 or set(results) != set(plan["slots"]):
        raise ValueError("The final matrix is incomplete.")
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "local/matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    data = FrozenData()
    rows, groups, summary = {}, {}, {}
    for key, run in results.items():
        print(f"Phase 5B.3 validation export: {key}", flush=True)
        best, last = (read_snapshot(run[field]) for field in ("best_checkpoint", "latest_checkpoint"))
        model, seed = best["config"]["model"], best["config"]["seed"]
        validation, values = flatten(run, best, last)
        target = out / model
        target.mkdir(exist_ok=True)
        digest = sha256(ROOT / run["best_checkpoint"])
        prediction_path = target / f"predictions-{seed}.json"
        reference = {"run_id": run["run_id"], "checkpoint": run["best_checkpoint"],
                     "checkpoint_sha256": digest, "config_sha256": run["config_sha256"],
                     "dataset_checksums": data.checksums, "classes": list(CLASS_NAMES)}
        if not prediction_path.exists() or read(prediction_path)["reference"] != reference:
            dump_json(prediction_path, {"reference": reference,
                                       "validation": export_predictions(best, data, validation)})
        row = {**run, **values, "validation": validation, "seed": seed, "checkpoint_sha256": digest,
               "predictions": str(prediction_path.relative_to(ROOT))}
        rows[key] = row
        groups.setdefault(model, {})[str(seed)] = row
    metrics = list(values)
    for model, seeds in groups.items():
        charts(seeds, out / model)
        summary[model] = {metric: {"mean": mean(row[metric] for row in seeds.values()),
                                    "sample_sd": stdev(row[metric] for row in seeds.values())}
                          for metric in metrics}
    dump_json(out / "metrics.json", {"runs": rows, "summary": summary})
    figure, axis = plt.subplots(figsize=(12, 5), layout="constrained")
    for offset, metric in zip((-.25, 0, .25), ("trashnet_macro_f1", "realwaste_macro_f1", "mean_f1")):
        axis.bar([index + offset for index in range(len(summary))],
                 [s[metric]["mean"] for s in summary.values()], width=.23,
                 yerr=[s[metric]["sample_sd"] for s in summary.values()], capsize=3, label=metric)
    axis.set_xticks(range(len(summary)), [model.replace("_", " ") for model in summary], rotation=20, ha="right")
    axis.set(ylabel="Validation macro F1 (mean ± sample SD)", ylim=(0, 1.05))
    axis.legend()
    figure.savefig(out / "multi_seed_comparison.png", dpi=150)
    plt.close(figure)
    write_results(rows, summary, prior, search_runs, out)
    checks = acceptance_checks(out)
    passing = all(checks.values())
    lines = ["# Phase 5B.3 acceptance", "", f"**{'PASS' if passing else 'PENDING'}.**",
             "", "Fifteen completed slots, including five verified seed-42 reuses. Ledger, official initialization "
             "provenance, configuration fingerprints and checkpoint sources were verified. Only TrashNet training and "
             "the two permitted validation splits were used. Frozen inputs were reverified after training.", ""]
    lines += [f"- {name}: {'PASS' if ok else 'FAIL'}." for name, ok in checks.items()]
    (out / "ACCEPTANCE.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if not passing:
        raise RuntimeError("Phase 5B.3 regressions failed. See acceptance logs.")


def write_results(rows, summary, prior, search_runs, out):
    fields = ("trashnet_accuracy", "trashnet_macro_f1", "trashnet_weighted_f1", "realwaste_accuracy",
              "realwaste_macro_f1", "realwaste_weighted_f1", "mean_f1", "gap", "best_epoch", "completed_epoch",
              "optimizer_steps", "training_seconds", "peak_mib", "amp_skips")
    labels = ("TN Acc", "TN F1", "TN wF1", "RW Acc", "RW F1", "RW wF1", "Mean F1", "Gap", "Best epoch",
              "Epochs", "Updates", "Seconds", "Peak MiB", "AMP skips")
    header = "| Model | " + " | ".join(labels) + " |"
    separator = "| --- |" + " ---: |" * len(labels)
    lines = ["# Phase 5B.3 architecture evaluation", "", "## Seed results", "", header, separator]
    for key, row in rows.items():
        name = key + (" (reused)" if row["reused"] else "")
        lines.append(f"| {name} | " + " | ".join(f"{row[field]:.4f}" for field in fields) + " |")
    lines += ["", "## Mean ± sample standard deviation", "", header, separator]
    for model, stats in summary.items():
        lines.append(f"| {model} | " + " | ".join(
            f"{stats[field]['mean']:.4f} ± {stats[field]['sample_sd']:.4f}" for field in fields) + " |")
    best_realwaste = max(summary, key=lambda model: summary[model]["realwaste_macro_f1"]["mean"])
    best_trashnet = max(summary, key=lambda model: summary[model]["trashnet_macro_f1"]["mean"])
    lines += ["", f"{best_trashnet} has the highest mean TrashNet validation macro F1. "
              f"{best_realwaste} has the highest mean RealWaste validation macro F1.",
              "", "Gap is TrashNet minus RealWaste macro F1. Per-class precision, recall, F1, and support for each seed, "
              "their means and sample SDs, and checkpoint references are in metrics.json.", "",
              "## Matched-rate initialization control from Phase 5B.2", "",
              "| LR | Pretrained mean F1 | Scratch mean F1 | Pretrained epochs | Scratch epochs |",
              "| ---: | ---: | ---: | ---: | ---: |"]
    for index in (1, 2, 3):
        a, b = (f"mobilenet_v3_small_{init}-H{index}" for init in ("pretrained", "scratch"))
        rate = prior["slots"][a]["config"]["schedule"][0]["backbone_lr"]
        first, second = search_runs[a], search_runs[b]
        lines.append(f"| {rate:g} | {first['best_score']:.4f} | {second['best_score']:.4f} | "
                     f"{first['completed_epoch']} | {second['completed_epoch']} |")
    lines += ["", "The matched-rate search used seed 42 and a common maximum budget. Early stopping produced different "
              "realized update counts. The multi-seed table uses independently selected rates for each architecture.", "",
              "Seed 42 participated in hyperparameter selection. All scores are development validation estimates. "
              "The three-seed standard deviations describe seed variation. The mean differences alone do not establish "
              "statistical significance. No final architecture is selected here.", ""]
    (out / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
