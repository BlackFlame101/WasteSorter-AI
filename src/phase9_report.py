"""Generate the complete Phase 9 selection and Pareto report."""
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from .phase6_report import formatted, table
from .phase8_report import describe, pareto
from .train import dump_json


def report(results, trace, evidence, out):
    costs = {key: (row["cpu_primary_p95_ms"], -row["accuracy"]["realwaste"]["mean"], row["weights_bytes"])
             for key, row in results.items()}
    frontier = pareto(costs)
    dominated = [key for key in results if key not in frontier]
    dump_json(out / "selection_candidates.json", {
        "candidates": results, "pareto": {"non_dominated": frontier, "dominated": dominated}})
    code = lambda key: describe(key)[0]
    winner = trace["selected"]
    selected = results[winner]
    lines = ["# Phase 9 deployment model selection", "",
             "The candidate table uses existing development validation metrics. F1 is mean ± sample training-seed SD "
             "with the 95% bootstrap interval for evaluation-sample uncertainty. Latency uses the accepted seed-42 "
             "checkpoint measured with the local FP32 Phase 8 protocol.", "",
             "## Complete candidate table", ""]
    lines += table(("Code", "Configuration", "RealWaste F1", "TrashNet F1", "CPU primary p95 ms", "Primary",
                    "CPU 1T p95 ms", "Secondary", "CUDA p95 ms", "Weights MiB", "Parameters", "MACs",
                    "Adaptation fraction", "Pareto status"),
                   ((code(key), describe(key)[1], formatted(row["accuracy"]["realwaste"]),
                     formatted(row["accuracy"]["trashnet"]), f"{row['cpu_primary_p95_ms']:.3f}",
                     "PASS" if row["primary_pass"] else "FAIL", f"{row['cpu_secondary_p95_ms']:.3f}",
                     "PASS" if row["secondary_pass"] else "FAIL", f"{row['cuda_p95_ms']:.3f}",
                     f"{row['weights_bytes'] / 2**20:.3f}", row["complexity"]["total_parameters"],
                     row["complexity"]["macs"], row["adaptation_fraction"] if row["adaptation_fraction"] is not None else "Original",
                     "Non-dominated" if key in frontier else "Dominated") for key, row in results.items()))
    codes = lambda keys: ", ".join(map(code, keys)) or "None"
    lines += ["## V3 execution trace", "",
              f"1. Applied the {trace['primary_limit_ms']} ms primary p95 ceiling. "
              f"Excluded: {codes(trace['excluded_by_latency'])}.",
              f"2. Ranked eligible configurations by three-seed RealWaste F1: "
              f"{codes(trace['eligible_ranked_by_realwaste_f1'])}.",
              f"3. The best RealWaste mean was {trace['best_realwaste_f1']:.6f}. The 0.01 margin retained "
              f"every candidate at or above {trace['minimum_shortlist_f1']:.6f}.",
              f"4. Ordered the accuracy shortlist by increasing primary p95: "
              f"{codes(trace['accuracy_shortlist_by_latency'])}. Fastest p95: "
              f"{trace['fastest_shortlist_p95_ms']:.3f} ms.",
              f"5. The 5% storage-tiebreak pool uses a cutoff of {trace['maximum_tiebreak_p95_ms']:.3f} ms: "
              f"{codes(trace['weights_tiebreak_pool'])}. The selected configuration is **{describe(winner)[1]}**.",
              "", "The one-percentage-point margin denotes engineering eligibility. It does not establish "
              "statistical equivalence. The selected model meets the hypothetical primary latency requirement "
              "and leads under the frozen accuracy and latency rule. These local results do not estimate performance "
              "on an embedded device or an independent final test.", "", "## Pareto frontier", "",
              "The frontier maximizes RealWaste validation F1 and minimizes both primary p95 and exact exported bytes. "
              "A dominator is at least as good in all three objectives and strictly better on at least one.", "",
              f"Non-dominated: {codes(frontier)}.", f"Dominated: {codes(dominated)}.", ""]
    lines += table(("Dominated configuration", "Dominating configurations"),
                   ((code(key), codes([other for other, values in costs.items()
                                     if all(a <= b for a, b in zip(values, costs[key], strict=True))
                                     and any(a < b for a, b in zip(values, costs[key], strict=True))]))
                    for key in dominated))
    lines += ["## Selected seed-42 deployment artifact", ""]
    lines += table(("Domain", "Selected checkpoint macro F1", "Three-seed macro F1"),
                   ((domain, f"{selected['validation'][domain]['macro_f1']:.6f}", formatted(selected["accuracy"][domain]))
                    for domain in ("realwaste", "trashnet")))
    lines += [f"The weights-only file is {selected['weights_bytes']:,} bytes. CPU and CUDA each checked five raw "
              f"FP32 logits on 350 supported validation photographs with atol={evidence['atol']}, "
              f"rtol={evidence['rtol']} and identical top-1 classes. The exported CPU primary p95 was "
              f"{evidence['end_to_end']['p95_ms']:.3f} ms from 900 measured observations.", "",
              "The deployment manifest records the selected checkpoint and fingerprints. The Phase 12 manifest "
              "freezes all 39 best checkpoints by reference and SHA-256. Commands and timing definitions are in docs/PHASE9.md.", ""]
    (out / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")

    figure, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained", sharey=True)
    for status, keys, color in (("Dominated", dominated, "0.65"), ("Non-dominated", frontier, "tab:blue")):
        for axis, field, scale in zip(axes, ("cpu_primary_p95_ms", "weights_bytes"), (1, 2**20), strict=True):
            axis.scatter([results[key][field] / scale for key in keys],
                         [results[key]["accuracy"]["realwaste"]["mean"] for key in keys],
                         color=color, label=status, alpha=.85)
            for key in keys:
                if key in frontier and key != winner:
                    row = results[key]
                    axis.annotate(code(key), (row[field] / scale, row["accuracy"]["realwaste"]["mean"]),
                                  xytext=(5, -10), textcoords="offset points", fontsize=8)
            axis.grid(alpha=.2)
    for axis, field, scale, xlabel in zip(axes, ("cpu_primary_p95_ms", "weights_bytes"), (1, 2**20),
                                        ("Primary CPU p95 (ms)", "Deployment weights (MiB)"), strict=True):
        axis.scatter(selected[field] / scale, selected["accuracy"]["realwaste"]["mean"], marker="*",
                     s=140, color="tab:orange", label=f"Selected {code(winner)}", zorder=5)
        axis.set_xlabel(xlabel)
        axis.legend(fontsize=8)
    axes[0].set_ylabel("Three-seed RealWaste validation macro F1")
    figure.suptitle("Phase 9 three-objective Pareto frontier in two projections")
    figure.savefig(out / "pareto-frontier.png", dpi=150)
    plt.close(figure)
