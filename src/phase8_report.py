"""Build local latency tables and preliminary deployment trade-off plots."""
import matplotlib
import numpy as np

from .benchmarking import METRICS
from .phase6_report import NAMES, table
from .train import dump_json

matplotlib.use("Agg")
from matplotlib import pyplot as plt

SCENARIO_NAMES = {"cpu_primary": "Primary CPU", "cpu_secondary": "Secondary CPU", "cuda": "CUDA"}
SHORT = {"waste_cnn": "WC", "mobilenet_v3_small_pretrained": "MS",
         "mobilenet_v3_large_pretrained": "ML", "efficientnet_b0_pretrained": "EB",
         "mobilenet_v3_small_scratch": "SC"}
STAGES = {"preprocess": "Decode + P2", "inference": "Inference", "postprocess": "Postprocess",
          "end_to_end": "End to end"}


def describe(identifier):
    model, _, condition = identifier.partition("-adapt-")
    suffix = {"": "original", "0": "control", "0.1": "10%", "0.25": "25%", "0.5": "50%"}[condition]
    short_suffix = {"original": "", "control": "-C"}.get(suffix, f"-{suffix[:-1]}")
    return f"{SHORT[model]}{short_suffix}", f"{NAMES[model]}, {suffix}"


def pareto(costs):
    """Return candidates for which no competing cost vector is strictly better."""
    return [name for name, point in costs.items()
            if not any(all(a <= b for a, b in zip(other, point, strict=True))
                       and any(a < b for a, b in zip(other, point, strict=True))
                       for key, other in costs.items() if key != name)]


def memory_peaks(trials):
    return {
        "rss": max(trial["memory_measured_max"]["working_set_bytes"] for trial in trials),
        "process_peak": max(trial["memory_measured_max"]["process_peak_working_set_bytes"] for trial in trials),
        "gpu_allocated": max(trial.get("cuda_peak_allocated_bytes", 0) for trial in trials),
        "gpu_reserved": max(trial.get("cuda_peak_reserved_bytes", 0) for trial in trials),
    }


def plots(plan, results, out):
    names = list(results)
    labels = [describe(name)[0] for name in names]
    positions = np.arange(len(names))
    for filename, scenarios in (("cpu-latency.png", ("cpu_primary", "cpu_secondary")),
                                ("gpu-latency.png", ("cuda",))):
        figure, axes = plt.subplots(len(scenarios), 1, figsize=(11, 4 * len(scenarios)),
                                    layout="constrained", squeeze=False)
        for axis, scenario in zip(axes[:, 0], scenarios, strict=True):
            summaries = [results[key]["scenarios"][scenario]["summary"] for key in names]
            axis.bar(positions - .18, [item["end_to_end"]["median_ms"] for item in summaries],
                     width=.36, label="Median")
            axis.bar(positions + .18, [item["end_to_end"]["p95_ms"] for item in summaries],
                     width=.36, label="p95")
            if scenario in ("cpu_primary", "cpu_secondary"):
                limit = plan["benchmark"]["primary" if scenario == "cpu_primary" else "secondary"]["p95_ms_max"]
                axis.axhline(limit, color="tab:red", linestyle="--", label=f"{limit} ms target")
            axis.set(title=f"{SCENARIO_NAMES[scenario]} | {plan['scenarios'][scenario]['threads']} host threads",
                     xticks=positions, xticklabels=labels, ylabel="End-to-end latency (ms)")
            axis.legend()
        figure.savefig(out / filename, dpi=150)
        plt.close(figure)

    figure, axes = plt.subplots(3, 1, figsize=(11, 10), layout="constrained")
    for axis, scenario in zip(axes, SCENARIO_NAMES, strict=True):
        for offset, stage in zip((-.22, 0, .22), METRICS[:3], strict=True):
            axis.bar(positions + offset, [results[key]["scenarios"][scenario]["summary"][stage]["median_ms"]
                                          for key in names], width=.22, label=STAGES[stage])
        axis.set(title=SCENARIO_NAMES[scenario], ylabel="Independent stage median (ms)",
                 xticks=positions, xticklabels=labels)
        axis.legend()
    figure.savefig(out / "stage-cost.png", dpi=150)
    plt.close(figure)

    specs = (
        ("accuracy-latency.png", "End-to-end p95 (ms)", "RealWaste validation macro F1", "latency"),
        ("accuracy-size.png", "Inference weights (MiB)", "RealWaste validation macro F1", "size"),
        ("parameters-latency.png", "Parameters (millions)", "End-to-end p95 (ms)", "parameters"),
    )
    palette = {model: f"C{i}" for i, model in enumerate(SHORT)}
    for filename, xlabel, ylabel, kind in specs:
        scenarios = ("cpu_primary", "cpu_secondary", "cuda") if kind != "size" else (None,)
        figure, axes = plt.subplots(1, len(scenarios), figsize=(6 * len(scenarios), 5),
                                    layout="constrained", squeeze=False)
        for axis, scenario in zip(axes[0], scenarios, strict=True):
            for key, result in results.items():
                model = plan["candidates"][key]["model"]
                accuracy = plan["candidates"][key]["accuracy"]["realwaste"]["mean"]
                latency = result["scenarios"][scenario]["summary"]["end_to_end"]["p95_ms"] if scenario else None
                if kind == "latency":
                    x, y = latency, accuracy
                elif kind == "size":
                    x, y = result["storage"]["inference_weights_bytes"] / 2**20, accuracy
                else:
                    x, y = result["complexity"]["total_parameters"] / 1e6, latency
                axis.scatter(x, y, color=palette[model], marker="o" if "-adapt-" not in key else "x")
            for model, color in palette.items():
                axis.scatter([], [], color=color, label=SHORT[model])
            axis.set(xlabel=xlabel, ylabel=ylabel, title=SCENARIO_NAMES.get(scenario, "Weights-only artifacts"))
            axis.grid(alpha=.2)
            axis.legend()
        figure.savefig(out / filename, dpi=150)
        plt.close(figure)


def report(plan, results, out):
    summary = {}
    target_scenarios = {"cpu_primary": "primary", "cpu_secondary": "secondary"}
    for key, benchmark in results.items():
        summary[key] = {
            "label": describe(key)[1], "validation_macro_f1": plan["candidates"][key]["accuracy"],
            "storage": benchmark["storage"], "complexity": benchmark["complexity"],
            "scenarios": {name: {"timings": scenario["summary"],
                                 "memory_peak_bytes": memory_peaks(scenario["repetitions"]),
                                 "repeat_end_to_end_p95_ms": [
                                     trial["summary"]["end_to_end"]["p95_ms"] for trial in scenario["repetitions"]]}
                          for name, scenario in benchmark["scenarios"].items()},
        }
        for scenario, target in target_scenarios.items():
            limit = plan["benchmark"][target]["p95_ms_max"]
            summary[key]["scenarios"][scenario]["target"] = {
                "limit_ms": limit,
                "pass": benchmark["scenarios"][scenario]["summary"]["end_to_end"]["p95_ms"] <= limit,
            }
    frontiers = {}
    for scenario in plan["scenarios"]:
        costs = {key: (item["scenarios"][scenario]["timings"]["end_to_end"]["p95_ms"],
                       -item["validation_macro_f1"]["realwaste"]["mean"]) for key, item in summary.items()}
        frontiers[scenario] = {"accuracy_latency": pareto(costs),
                               "accuracy_latency_size": pareto({key: (*value, summary[key]["storage"]["inference_weights_bytes"])
                                                               for key, value in costs.items()})}
    dump_json(out / "summary.json", {"candidates": summary, "preliminary_pareto": frontiers})

    lines = [
        "# Phase 8 FP32 real-time benchmark", "",
        "Measured on one local host for a hypothetical conveyor classification budget. "
        "Timings apply to this machine and configuration. They do not estimate embedded-device performance, "
        "webcam FPS or deployed conveyor throughput.", "",
        "Seed-42 checkpoint latency is paired with existing three-seed validation macro F1. "
        "Every configuration was timed separately. Shapes and compute estimates can match even when measured latency differs.", "",
        "Three repetitions each contribute 300 observations after 50 excluded warmups. Table statistics "
        "pool the 900 observations. Repeat-level p95 values are also reported. "
        "CPU thread settings are separate conditions. Targets use the pooled end-to-end p95 including equality.", "",
        "Decode uses cached encoded bytes. End-to-end timing is measured directly and includes decode, "
        "P2, input transfer to CUDA when applicable, inference, and softmax plus host-visible class and confidence. "
        "It excludes disk I/O, capture, queueing and model startup. Reported sequential throughput is 1,000 divided by "
        "mean milliseconds. Stage throughput is a reciprocal cost, not whole-pipeline throughput.", "",
        "## Targets and validation performance", "",
    ]
    lines += table(("Code", "Configuration", "TrashNet F1", "RealWaste F1", "Primary p95", "Primary target",
                    "Secondary p95", "Secondary target", "CUDA p95"), (
        (describe(key)[0], item["label"],
         *(f"{item['validation_macro_f1'][domain]['mean']:.4f}" for domain in ("trashnet", "realwaste")),
         *(value for name in target_scenarios for value in (
             f"{item['scenarios'][name]['timings']['end_to_end']['p95_ms']:.3f} ms",
             "PASS" if item["scenarios"][name]["target"]["pass"] else "FAIL")),
         f"{item['scenarios']['cuda']['timings']['end_to_end']['p95_ms']:.3f} ms")
        for key, item in summary.items()
    ))
    for scenario, spec in plan["scenarios"].items():
        lines += [f"## {SCENARIO_NAMES[scenario]} ({spec['threads']} host intra-op threads)", ""]
        lines += table(("Code", "Stage", "Mean ms", "Median ms", "p95 ms", "Sample SD ms", "Images/s"), (
            (describe(key)[0], STAGES[metric], *(f"{item['scenarios'][scenario]['timings'][metric][name]:.3f}"
              for name in ("mean_ms", "median_ms", "p95_ms", "sample_sd_ms", "sequential_images_per_second")))
            for key, item in summary.items() for metric in METRICS))
        lines += table(("Code", "End-to-end p95 by repetition (ms)"), (
            (describe(key)[0], ", ".join(f"{value:.3f}" for value in item["scenarios"][scenario]["repeat_end_to_end_p95_ms"]))
            for key, item in summary.items()))

    lines += ["## Storage and memory", "",
              "Weights-only files contain the FP32 state dictionary, including buffers. The full checkpoint adds "
              "training state. CPU values are the sampled process working-set highs after warmup within each scenario. "
              "They include Python, libraries, cached images and earlier runtime allocations in the same candidate worker. "
              "The OS process-lifetime peak and pre-load working set are retained in each raw result. "
              "CUDA peaks represent PyTorch allocator bytes, including resident model weights, with allocated and reserved "
              "reported separately. CUDA driver context memory is outside these counters.", ""]
    lines += table(("Code", "Params M", "MACs M", "Weights MiB", "Training checkpoint MiB",
                    "CPU 4T RSS MiB", "CPU 1T RSS MiB", "CUDA host RSS MiB", "CUDA allocated MiB",
                    "CUDA reserved MiB"), (
        (describe(key)[0], f"{item['complexity']['total_parameters'] / 1e6:.3f}",
         f"{item['complexity']['macs'] / 1e6:.3f}",
         *(f"{item['storage'][field] / 2**20:.3f}" for field in ("inference_weights_bytes", "checkpoint_bytes")),
         *(f"{value['memory_peak_bytes']['rss'] / 2**20:.1f}" for value in item["scenarios"].values()),
         *(f"{item['scenarios']['cuda']['memory_peak_bytes'][field] / 2**20:.1f}"
           for field in ("gpu_allocated", "gpu_reserved")))
        for key, item in summary.items()
    ))
    lines += ["## Interpretation", ""]
    original = [key for key in summary if "-adapt-" not in key]
    smallest = min(original, key=lambda key: summary[key]["complexity"]["total_parameters"])
    cheapest = min(original, key=lambda key: summary[key]["complexity"]["macs"])
    for scenario in plan["scenarios"]:
        def latency(key):
            return summary[key]["scenarios"][scenario]["timings"]["end_to_end"]["p95_ms"]

        fastest = min(original, key=latency)
        example = max(original, key=lambda key: summary[key]["complexity"]["macs"])
        lines.append(f"- **{SCENARIO_NAMES[scenario]}** fastest observed original p95 was {describe(fastest)[1]} "
                     f"at {latency(fastest):.3f} ms. The fewest parameters belonged to {describe(smallest)[1]} "
                     f"({latency(smallest):.3f} ms), and the fewest MACs to {describe(cheapest)[1]} "
                     f"({latency(cheapest):.3f} ms). The highest-MAC original was {describe(example)[1]} "
                     f"({latency(example):.3f} ms).")
    lines += ["", "MAC counts describe Conv2d and Linear dot products. Kernel implementation, memory traffic, "
              "decode and host or device overhead also contribute to latency. Similar configurations can rank "
              "differently under timing variation.", "", "## Preliminary Pareto fronts", "",
              "A point is dominated when another configuration is at least as good on every included objective "
              "and strictly better on at least one. Fronts use observed end-to-end p95, RealWaste validation macro F1, "
              "and, where listed, weights-only bytes. Small measured differences can change membership. "
              "Phase 9 will apply the frozen deployment selection rule.", ""]
    lines += table(("Scenario", "Accuracy and latency", "Accuracy, latency and size"), (
        (SCENARIO_NAMES[name], ", ".join(describe(key)[0] for key in fronts["accuracy_latency"]),
         ", ".join(describe(key)[0] for key in fronts["accuracy_latency_size"]))
        for name, fronts in frontiers.items()))
    lines += ["Plots are in this report directory. Raw repetitions are in each candidate's benchmark.json. "
              "Reproduction and timing definitions are in docs/PHASE8.md.", ""]
    (out / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    plots(plan, results, out)
