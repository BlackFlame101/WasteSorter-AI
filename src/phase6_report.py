"""Markdown tables and plots for the validation-only Phase 6 analysis."""
import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt

NAMES = {
    "waste_cnn": "WasteCNN",
    "mobilenet_v3_small_pretrained": "MobileNetV3-Small pretrained",
    "mobilenet_v3_large_pretrained": "MobileNetV3-Large pretrained",
    "efficientnet_b0_pretrained": "EfficientNet-B0 pretrained",
    "mobilenet_v3_small_scratch": "MobileNetV3-Small scratch",
}
CORE_METRICS = ("accuracy", "macro_f1", "weighted_f1", "nll", "brier", "ece")


def table(headers, rows):
    return ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |",
            *("| " + " | ".join(map(str, row)) + " |" for row in rows), ""]


def bounds(stats):
    low, high = stats["ci95"]
    return f"[{low:.4f}, {high:.4f}]"


def formatted(stats):
    return f"{stats['mean']:.4f} ± {stats['sample_sd']:.4f} {bounds(stats)}"


def paired_rows(pairs):
    return [(NAMES[pair["first"]], NAMES[pair["second"]], f"{pair['mean']:+.4f}",
             f"{pair['sample_sd']:.4f}", bounds(pair)) for pair in pairs]


def forest(axis, rows, title, *, paired=False):
    names, stats = zip(*rows, strict=True)
    positions = np.arange(len(rows))
    for y, row in zip(positions, stats, strict=True):
        axis.hlines(y, *row["ci95"], color="tab:blue", lw=2)
        axis.plot(row["mean"], y, "o", color="tab:blue")
    if paired:
        axis.axvline(0, color="gray", linestyle="--")
    axis.set(yticks=positions, yticklabels=names, title=title,
             xlabel="Macro F1 difference (first minus second)" if paired else "Macro F1")
    axis.invert_yaxis()
    axis.grid(axis="x", alpha=.2)


def write_plots(result, out):
    for domain, analysis in result["domains"].items():
        figure, axes = plt.subplots(2, 1, figsize=(11, 9), layout="constrained")
        forest(axes[0], [(NAMES[key], stats["macro_f1"]) for key, stats in analysis["models"].items()],
               f"{domain} validation | model macro F1 with 95% bootstrap intervals")
        forest(axes[1], [(f"{NAMES[pair['first']]} − {NAMES[pair['second']]}", pair)
                         for pair in analysis["paired"]], "Paired differences", paired=True)
        figure.savefig(out / f"forest-{domain}.png", dpi=150)
        plt.close(figure)

        figure, axes = plt.subplots(2, 3, figsize=(13, 8), layout="constrained")
        for (model, stats), axis in zip(analysis["models"].items(), axes.flat):
            axis.plot((0, 1), (0, 1), "--", color="gray", alpha=.7)
            for slot, values in analysis["checkpoints"].items():
                if slot.rsplit("-", 1)[0] != model:
                    continue
                bins = values["reliability"]
                count = np.array(bins["count"])
                mask = count > 0
                confidence = np.array(bins["confidence_sum"])[mask] / count[mask]
                accuracy = np.array(bins["correct_sum"])[mask] / count[mask]
                axis.scatter(confidence, accuracy, s=12 + 100 * count[mask] / count.sum(),
                             alpha=.7, label=slot.rsplit("-", 1)[1])
            axis.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean confidence", ylabel="Accuracy",
                     title=f"{NAMES[model]}\nMean ECE {stats['ece']['mean']:.3f}")
            axis.legend(title="Seed", loc="upper left", fontsize=8)
        axes.flat[-1].set_axis_off()
        figure.suptitle(f"{domain} validation | uncalibrated reliability, marker size reflects bin count")
        figure.savefig(out / f"reliability-{domain}.png", dpi=150)
        plt.close(figure)

    figure, axis = plt.subplots(figsize=(9, 4), layout="constrained")
    forest(axis, [(NAMES[key], value) for key, value in result["domain_gap"].items()],
           "TrashNet minus RealWaste validation macro F1", paired=True)
    figure.savefig(out / "forest-domain-gap.png", dpi=150)
    plt.close(figure)


def write_report(result, out):
    lines = [
        "# Phase 6 statistical evaluation", "",
        "**Development validation estimates.** Validation informed preprocessing, loss, hyperparameter "
        "and checkpoint selection. Seed 42 contributed to exploration. These measurements do not estimate "
        "independent final-test performance or account for selection bias.", "",
        "Model entries show mean ± sample SD across the three training seeds, followed by the 95% "
        "evaluation-sample percentile interval. The intervals condition on the observed seeds and checkpoints. "
        "The three seeds provide limited information about training variability. Paired intervals are nominal "
        "and unadjusted for multiple comparisons. Small differences do not establish superiority.", "",
    ]
    paired_headers = ("First", "Second", "Mean difference", "Seed SD", "95% CI")
    for domain, analysis in result["domains"].items():
        lines += [f"## {domain} validation", "",
                  f"{analysis['images']} images, {analysis['units']} primary resampling units, "
                  f"{analysis['multi_image_units']} multi-image units. "
                  f"Largest unit has {analysis['largest_unit']} image(s). "
                  f"Bootstrap RNG seed {analysis['bootstrap_seed']}.", ""]
        lines += table(("Model", *CORE_METRICS),
                       ((NAMES[model], *(formatted(stats[name]) for name in CORE_METRICS))
                        for model, stats in analysis["models"].items()))
        lines += ["### Paired macro F1 differences", ""]
        lines += table(paired_headers, paired_rows(analysis["paired"]))
        lines += ["### Per-class metrics", ""]
        lines += table(("Model", "Class", "Support", "Precision", "Recall", "F1"),
                       ((NAMES[model], label,
                         sum(analysis["checkpoints"][f"{model}-42"]["confusion_matrix"][index]),
                         *(formatted(stats[f"{label}_{metric}"]) for metric in ("precision", "recall", "f1")))
                        for model, stats in analysis["models"].items()
                        for index, label in enumerate(result["classes"])))
        lines += ["### Checkpoint macro F1", ""]
        lines += table(("Checkpoint", "Macro F1", "95% CI"),
                       ((slot, f"{values['metrics']['macro_f1']['estimate']:.4f}",
                         bounds(values["metrics"]["macro_f1"]))
                        for slot, values in analysis["checkpoints"].items()))
        lines += [f"[Forest plots](forest-{domain}.png) · [Reliability diagrams](reliability-{domain}.png)", ""]

    lines += ["## Domain gap", "",
              "TrashNet minus RealWaste macro F1. Training seeds are matched and validation sets are "
              "resampled independently. The scratch control's small gap reflects low scores in both domains.", ""]
    lines += table(("Model", "Gap ± seed SD [95% CI]"),
                   ((NAMES[model], formatted(gap)) for model, gap in result["domain_gap"].items()))
    lines += ["[Domain gap forest plot](forest-domain-gap.png)", "",
              "## Grouping sensitivity", "",
              "Primary units use frozen confirmed dependency components, including verified object IDs, "
              "duplicates or manually confirmed related images. Other photographs are singleton units. "
              "Public object identities are incomplete and some confirmed relationships come from visual "
              "evidence, so residual dependence and imperfect grouping are possible. Precautionary links "
              "are split safeguards and do not verify a shared physical object.", ""]
    if not result["precautionary_sensitivity"]:
        lines += ["No validation domain contained precautionary links between distinct primary units.", ""]
    for domain, sensitivity in result["precautionary_sensitivity"].items():
        lines += [f"### {domain}, including precautionary links", "",
                  f"{sensitivity['units']} units, {sensitivity['multi_image_units']} multi-image units, "
                  f"largest unit {sensitivity['largest_unit']} images.", ""]
        lines += table(("Model", "Macro F1 ± seed SD [95% CI]"),
                       ((NAMES[model], formatted(stats)) for model, stats in sensitivity["model_macro_f1"].items()))
        lines += table(paired_headers, paired_rows(sensitivity["paired"]))

    lines += ["## Scratch control and learning rates", "",
              "The multi-seed MobileNetV3-Small comparison includes different selected learning rates and "
              "realized optimizer updates. It does not isolate the effect of initialization.", ""]
    lines += table(("Checkpoint", "Backbone LR", "Classifier LR", "Realized optimizer updates"),
                   ((slot, " / ".join(f"{stage['backbone_lr']:g}" for stage in entry["schedule"]),
                     " / ".join(f"{stage['classifier_lr']:g}" for stage in entry["schedule"]),
                     entry["optimizer_steps"]) for slot, entry in result["optimization"].items()
                    if slot.startswith(("mobilenet_v3_small_pretrained-", "mobilenet_v3_small_scratch-"))))
    lines += ["### Original matched-rate Phase 5B.2 control, seed 42", "",
              "The original single-seed scores use the same nominal learning rate and maximum training "
              "budget at each rate. Early stopping changed the realized budget. These original combined "
              "validation scores are separate from the Phase 6 multi-seed paired intervals.", ""]
    lines += table(("LR", "Pretrained F1", "Scratch F1", "Pretrained epochs", "Scratch epochs"),
                   ((f"{row['lr']:g}", f"{row['pretrained']:.4f}", f"{row['scratch']:.4f}",
                     row["pretrained_epochs"], row["scratch_epochs"]) for row in result["matched_rates_seed_42"]))
    lines += ["Full checkpoint intervals, confusion matrices, reliability-bin counts and provenance are in "
              "statistics.json. Metric definitions and reproduction commands are in docs/PHASE6.md.", ""]
    (out / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    write_plots(result, out)
