"""Report validation calibration, rejection, explanations and latency."""
import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from .phase6_report import table


def percent(value):
    return "—" if value is None else f"{value:.2%}"


def plots(results, curves, out):
    for model, variants in results.items():
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        for axis, domain in zip(axes, ("trashnet", "realwaste"), strict=True):
            axis.plot([0, 1], [0, 1], "k--", linewidth=1)
            for code, item in variants.items():
                bins = item["domains"][domain]["reliability"]
                counts = np.asarray(bins["count"])
                present = counts > 0
                axis.plot(np.asarray(bins["confidence_sum"])[present] / counts[present],
                          np.asarray(bins["correct"])[present] / counts[present], marker="o", label=code)
            axis.set(xlabel="Mean confidence", ylabel="Observed accuracy", title=domain, xlim=(0, 1), ylim=(0, 1))
            axis.legend()
        fig.savefig(out / f"{model}-reliability.png", dpi=150)
        plt.close(fig)

        fig, axes = plt.subplots(3, 2, figsize=(10, 10), layout="constrained")
        for (code, item), (left, right) in zip(variants.items(), axes, strict=True):
            labels, predicted, scores, unknown = curves[model][code]["pooled"]
            correct = labels == predicted
            for name, values in (("Correct supported", scores[correct]), ("Incorrect supported", scores[~correct]),
                                 ("Unknown pool", unknown)):
                if len(values):
                    left.hist(values, bins=np.linspace(.2, 1, 21), density=True, histtype="step", label=name)
            left.axvline(item["threshold"], color="black", linestyle="--", label="Selected threshold")
            left.set(title=code, xlabel="Top softmax probability", ylabel="Density")
            left.legend(fontsize=7)
            for domain, (y, p, conf, _) in curves[model][code].items():
                ordered = np.argsort(-conf, kind="stable")
                n = np.arange(1, len(conf) + 1)
                keep = np.r_[conf[ordered][1:] != conf[ordered][:-1], True]
                right.plot((n / len(conf))[keep], (np.cumsum((p != y)[ordered]) / n)[keep], label=domain)
            right.set(title=code, xlabel="Supported coverage", ylabel="Error among accepted")
            right.legend(fontsize=7)
        fig.savefig(out / f"{model}-confidence-coverage.png", dpi=150)
        plt.close(fig)


def report(results, curves, examples, timings, policy, out):
    lines = ["# Phase 10 calibration, unknown rejection and Grad-CAM", "",
             "This development study uses the original WasteCNN seed-42 checkpoint and the selected "
             "MobileNetV3-Large seed-42 checkpoint with 25% RealWaste adaptation. C0 uses T=1. C1 fits on "
             "TrashNet supported validation and C2 on RealWaste supported validation. All threshold optimization "
             "uses validation predictions. Same-domain fitted results and all rejection rates are development estimates. "
             "Phase 10 recomputes validation logits in FP32, while checkpoint-selection metrics came from AMP validation. "
             "Use C0 from this run as the reference for calibration comparisons.", "",
             f"Deployment uses **{policy['configuration']}**, temperature **{policy['temperature']:.12g}** and "
             f"threshold **{policy['threshold']:.17g}**. Accept at confidence greater than or equal to the threshold.", "",
             "## Calibration", ""]
    lines += table(("Model", "Configuration", "Domain", "Temperature", "NLL", "ECE", "Brier", "Accuracy", "Macro F1"),
                   ((name, code, domain, f"{item['temperature']:.5f}",
                     *(f"{row[key]:.4f}" for key in ("nll", "ece", "brier", "accuracy", "macro_f1")))
                    for name, configs in results.items() for code, item in configs.items()
                    for domain, row in item["domains"].items()))
    lines += ["## Rejection", "",
              "Every checkpoint/configuration has one shared threshold maximizing pooled validation unknown rejection "
              "under the pooled 95% correct retention constraint. Domain rates can fall below the pooled target. "
              "The category table keeps ambiguous examples separate from confirmed unsupported examples.", ""]
    lines += table(("Model", "Config", "Domain", "Threshold", "Correct retention", "Supported coverage",
                    "Supported rejection", "Accepted accuracy", "Accepted macro F1", "Incorrect rejection",
                    "Unknown rejection", "Unknown false acceptance", "Below 30%"),
                   ((name, code, domain, f"{item['threshold']:.12f}",
                     *(percent(row[key]) for key in ("correct_retention", "supported_coverage", "supported_rejection",
                                                     "accepted_accuracy", "accepted_macro_f1", "incorrect_rejection",
                                                     "unknown_rejection", "unknown_false_acceptance")),
                     "Yes" if row["unknown_rejection"] < .30 else "No")
                    for name, configs in results.items() for code, item in configs.items()
                    for domain, row in {"pooled": item["pooled"], **item["domains"]}.items()))
    lines += table(("Model", "Config", "Domain", "Category", "Images", "Rejected"),
                   ((name, code, domain, category, value["count"], percent(value["rejection"]))
                    for name, configs in results.items() for code, item in configs.items()
                    for domain, row in item["domains"].items() for category, value in row["unknown_categories"].items()))
    lines += ["## Grad-CAM validation examples", "",
              "WasteCNN uses its last spatial convolution (block4.conv). MobileNetV3-Large uses the last feature "
              "projection convolution (features.16.0). Both retain spatial coordinates before global pooling. "
              "Maps target the predicted class unless a class index is supplied. The deterministic examples include "
              "high-confidence correct and incorrect inputs, the lowest-confidence correct input, and the highest-confidence "
              "input from each available unknown kind. A zero or nonfinite map is clearly flagged and produces an "
              "unaltered image. Bright overlays indicate positive gradient-weighted activation. Confident errors and "
              "unsupported images can also have strong highlights, so these maps provide qualitative evidence only.", ""]
    lines += table(("Model", "Domain", "Example", "Source label", "Prediction", "Confidence", "Accepted", "Map", "Overlay"),
                   ((model, row["domain"], row["example_type"], row["source_label"], row["predicted_class"],
                     percent(row["confidence"]), row["accepted"], row["status"], f"[View](gradcam/{row['file']})")
                    for model, items in examples.items() for row in items))
    lines += ["## CPU latency", "",
              f"Mean paired calibration/rejection path overhead was {timings['paired_mean_overhead_ms']:+.3f} ms. "
              "The raw path returns top class and score. The calibrated path also returns the deployment response "
              "including both probability vectors and the acceptance decision. Grad-CAM uses a separate sample "
              "and includes the complete request with gradients, map reprojection and overlay.", ""]
    lines += table(("Path", "Observations", "Mean ms", "Median ms", "p95 ms"),
                   ((key, timings[key]["count"], *(f"{timings[key][name]:.3f}"
                                                  for name in ("mean_ms", "median_ms", "p95_ms")))
                    for key in ("uncalibrated", "calibrated", "gradcam_end_to_end")))
    lines += ["Phase 8 and Phase 9 latency were separate runs (23.28 ms and 41.18 ms p95). Their difference "
              "does not establish an export penalty. Confidence rejection was fit on known validation pools. "
              "These measurements do not establish reliable open-set recognition on new sources.", ""]
    (out / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    plots(results, curves, out)
