"""Phase 7 validation statistics, paired contrasts and scientific plots."""
import json
import os

import numpy as np

from .adaptation_data import FRACTIONS
from .init_project import ROOT
from .manifest_dataset import CLASS_NAMES, verified_bytes
from .phase6 import BASELINE, LARGE, DOMAINS, SEEDS, dependency_units, read, validation_rows
from .phase6_report import NAMES, bounds, formatted, table
from .statistical_evaluation import (
    BOOTSTRAP_SEED, RESAMPLES, align_predictions, bootstrap_weights, evaluate, seed_summary,
)
from .train import dump_json

CONDITIONS = ("original", *FRACTIONS)
LABELS = {"original": "Original checkpoint", "0": "Continued TrashNet",
          "0.1": "10% adaptation", "0.25": "25% adaptation", "0.5": "50% adaptation"}


def statistics(plan, runs, data, out):
    groups = json.loads(verified_bytes(data.directory / "duplicate_groups.json",
                                       data.checksums["duplicate_groups.json"]))
    stats = {"dataset_checksums": data.checksums, "classes": list(CLASS_NAMES), "resamples": RESAMPLES,
             "split": "validation", "domains": {}, "gaps": {}}
    domain_arrays = {}
    for index, domain in enumerate(DOMAINS):
        rows = validation_rows(data, domain)
        labels = {image_id: int(row["class_id"]) for image_id, row in rows.items()}
        units = dependency_units(rows, groups)
        resampling_seed = BOOTSTRAP_SEED + index
        weights = bootstrap_weights(units, seed=resampling_seed)
        result = {"images": len(units), "units": len(set(units)), "bootstrap_seed": resampling_seed,
                  "models": {}, "pairs": {}}
        domain_arrays[domain] = {}
        for model in (BASELINE, LARGE):
            curves = {}
            domain_arrays[domain][model] = curves
            for condition in CONDITIONS:
                points, samples = [], []
                for seed in SEEDS:
                    parent_key = f"{model}-{seed}"
                    if condition == "original":
                        path = ROOT / "reports/phase5b3" / model / f"predictions-{seed}.json"
                        expected = plan["parents"][parent_key]["predictions_sha256"]
                    else:
                        key = f"{parent_key}-{condition}"
                        path = out / "predictions" / f"{key}.json"
                        expected = runs[key]["predictions_sha256"]
                    prediction = align_predictions(json.loads(verified_bytes(path, expected))["validation"][domain],
                                                   labels)
                    points.append(evaluate(prediction)[0])
                    samples.append(evaluate(prediction, weights)[0])
                curves[condition] = {
                    name: (np.array([point[name][0] for point in points]),
                           np.stack([sample[name] for sample in samples]))
                    for name in points[0]
                }
            result["models"][model] = {condition: {
                name: seed_summary(*arrays) for name, arrays in metrics.items()
            } for condition, metrics in curves.items()}
            result["pairs"][model] = {}
            for condition in CONDITIONS[1:]:
                controls = ("original",) if condition == "0" else ("original", "0")
                for control in controls:
                    result["pairs"][model][f"{condition}-{control}"] = {
                        metric: seed_summary(*(a - b for a, b in zip(
                            curves[condition][metric], curves[control][metric], strict=True)))
                        for metric in ("accuracy", "macro_f1")
                    }
        stats["domains"][domain] = result

    for model in (BASELINE, LARGE):
        stats["gaps"][model] = {
            condition: seed_summary(*(a - b for a, b in zip(
                domain_arrays["trashnet"][model][condition]["macro_f1"],
                domain_arrays["realwaste"][model][condition]["macro_f1"], strict=True)))
            for condition in CONDITIONS
        }
    return stats


def plots(stats, runs, out):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    figure, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for row, model in enumerate((BASELINE, LARGE)):
        for condition in CONDITIONS[1:]:
            trials = [read(ROOT / runs[f"{model}-{seed}-{condition}"]["history"]) for seed in SEEDS]
            updates = np.cumsum([entry["train"]["optimizer_steps"] for entry in trials[0]])
            axes[row, 0].plot(updates, np.mean([[entry["train"]["loss"] for entry in trial]
                                               for trial in trials], axis=0), marker="o", label=LABELS[condition])
            for domain, style in zip(DOMAINS, ("--", "-"), strict=True):
                means = np.mean([[entry["validation"][domain]["macro_f1"] for entry in trial]
                                 for trial in trials], axis=0)
                axes[row, 1].plot(updates, means, style, marker="o", label=f"{LABELS[condition]} / {domain}")
        axes[row, 0].set(title=NAMES[model], xlabel="Optimizer updates", ylabel="Training cross-entropy")
        axes[row, 1].set(title=NAMES[model], xlabel="Optimizer updates", ylabel="Validation macro F1", ylim=(0, 1))
        for axis in axes[row]:
            axis.legend(fontsize=7)
            axis.grid(alpha=.2)
    figure.savefig(out / "learning-curves.png", dpi=150)
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for axis, model in zip(axes, (BASELINE, LARGE), strict=True):
        for domain, color in zip(DOMAINS, ("tab:blue", "tab:orange"), strict=True):
            metrics = stats["domains"][domain]["models"][model]
            x = list(FRACTIONS.values())
            axis.plot(x, [metrics[key]["macro_f1"]["mean"] for key in FRACTIONS], marker="o",
                      color=color, label=domain)
            for n, key in zip(x, FRACTIONS, strict=True):
                axis.vlines(n, *metrics[key]["macro_f1"]["ci95"], color=color)
            axis.axhline(metrics["original"]["macro_f1"]["mean"], color=color, linestyle=":", alpha=.7)
        axis.set(title=NAMES[model], xlabel="Unique RealWaste images available", ylabel="Validation macro F1",
                 xticks=list(FRACTIONS.values()), ylim=(0, 1))
        axis.legend()
        axis.grid(alpha=.2)
    figure.savefig(out / "sample-efficiency.png", dpi=150)
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for axis, model in zip(axes, (BASELINE, LARGE), strict=True):
        for condition in CONDITIONS:
            source, target = (stats["domains"][domain]["models"][model][condition]["macro_f1"]["mean"]
                              for domain in DOMAINS)
            axis.scatter(source, target, label=LABELS[condition])
        axis.set(title=NAMES[model], xlabel="TrashNet validation macro F1", ylabel="RealWaste validation macro F1",
                 xlim=(0, 1), ylim=(0, 1))
        axis.legend()
        axis.grid(alpha=.2)
    figure.savefig(out / "domain-tradeoff.png", dpi=150)
    plt.close(figure)


def interpretation(stats):
    lines = []
    for model in (BASELINE, LARGE):
        target = stats["domains"]["realwaste"]
        source = stats["domains"]["trashnet"]
        adapted = CONDITIONS[2:]
        scores = [target["models"][model][key]["macro_f1"]["mean"] for key in adapted]
        control = target["models"][model]["0"]["macro_f1"]["mean"]
        leading = adapted[int(np.argmax(scores))]
        monotonic = all(a <= b for a, b in zip(scores, scores[1:]))
        source_change = source["pairs"][model][f"{leading}-0"]["macro_f1"]
        target_change = target["pairs"][model][f"{leading}-0"]["macro_f1"]
        lines += [f"- **{NAMES[model]}** had a RealWaste control score of {control:.4f}. "
                  f"Adaptation scores at 10%, 25% and 50% were {', '.join(f'{value:.4f}' for value in scores)}. "
                  f"The observed means {'rose monotonically' if monotonic else 'did not rise monotonically'}. "
                  f"At the numerically leading fraction ({LABELS[leading]}), the change against the control "
                  f"was {target_change['mean']:+.4f} {bounds(target_change)} on RealWaste and "
                  f"{source_change['mean']:+.4f} {bounds(source_change)} on TrashNet."]
    return lines


def report(plan, runs, data, out):
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "local/matplotlib"))
    stats = statistics(plan, runs, data, out)
    dump_json(out / "statistics.json", stats)
    lines = ["# Phase 7 domain adaptation", "",
             "**Development validation estimates.** Validation informed development and checkpoint selection. "
             "These results do not estimate independent final-test performance.", "",
             "The 24 runs use a common 75-update budget and three checkpoint opportunities, with "
             "three fixed seeds per condition. In every mixed batch 16 inputs come from TrashNet and 16 from RealWaste. "
             "At a fixed batch size, introducing target images replaces some source exposures. "
             "The matched comparison estimates the effect of this source/target mixture under the fixed total budget.", "",
             "Intervals use 2,000 paired bootstrap resamples over these checkpoints. Seed SD and evaluation "
             "uncertainty measure different sources of variation. Comparisons are exploratory and unadjusted. "
             "Both domains use the Phase 6 dependency metadata and the singleton fallback when required. "
             "Undetected image dependencies can narrow intervals.", "", "## Interpretation", "",
             *interpretation(stats), "", "## Individual seed results", ""]
    lines += table(("Model/seed/condition", "TN accuracy", "TN F1", "RW accuracy", "RW F1", "Gap",
                    "Best epoch", "Updates", "Seconds", "CUDA peak MiB", "AMP skips", "TN draws", "RW draws",
                    "Unique RW"), (
        (key, *(f"{row['validation'][domain][metric]:.4f}" for domain in DOMAINS
                for metric in ("accuracy", "macro_f1")),
         f"{row['validation']['trashnet']['macro_f1'] - row['validation']['realwaste']['macro_f1']:.4f}",
         row["best_epoch"], row["optimizer_updates"], f"{row['training_seconds']:.1f}",
         f"{row['cuda_peak_allocated_bytes'] / 2**20:.1f}", row["amp_skips"],
         *(sum(row["exposures"]["domain_classes"][domain].values()) for domain in DOMAINS),
         sum(1 for key_id in row["exposures"]["images"] if key_id in data.subsets.get(key.rsplit("-", 1)[1], set())))
        for key, row in runs.items()
    ))
    for domain in DOMAINS:
        analysis = stats["domains"][domain]
        lines += [f"## {domain} validation", "",
                  f"{analysis['images']} images in {analysis['units']} resampling units.", ""]
        for model, conditions in analysis["models"].items():
            lines += [f"### {NAMES[model]}", ""]
            lines += table(("Condition", "Accuracy ± seed SD [95% CI]", "Macro F1 ± seed SD [95% CI]"),
                           ((LABELS[key], formatted(metrics["accuracy"]), formatted(metrics["macro_f1"]))
                            for key, metrics in conditions.items()))
            lines += table(("Condition", "Reference", "Δ accuracy ± seed SD [95% CI]", "Δ F1 ± seed SD [95% CI]"),
                           ((*(LABELS[key] for key in pair.split("-")), formatted(metrics["accuracy"]),
                             formatted(metrics["macro_f1"])) for pair, metrics in analysis["pairs"][model].items()))
            lines += table(("Condition", "Class", "Precision", "Recall", "F1"),
                           ((LABELS[key], material,
                             *(formatted(metrics[f"{material}_{metric}"]) for metric in ("precision", "recall", "f1")))
                            for key, metrics in conditions.items() for material in CLASS_NAMES))
    lines += ["## Domain gap", "", "TrashNet minus RealWaste validation macro F1.", ""]
    lines += table(("Model", "Condition", "Gap ± seed SD [95% CI]"),
                   ((NAMES[model], LABELS[key], formatted(value)) for model, values in stats["gaps"].items()
                    for key, value in values.items()))
    lines += ["Individual confusion matrices, per-class seed results, class exposures and per-image replay counts "
              "are in runs.json. Statistical outputs are in statistics.json.", "",
              "[Learning curves](learning-curves.png) · [Sample efficiency](sample-efficiency.png) · "
              "[Source/target trade-off](domain-tradeoff.png)", ""]
    (out / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    plots(stats, runs, out)
