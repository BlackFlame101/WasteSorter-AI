"""Read-only presentation of accepted development artifacts."""
from src.acquire_datasets import sha256
from src.manifest_dataset import CLASS_NAMES
from src.phase6 import read
from app.services import REPORTS, catalog


def dashboard():
    dataset = read(REPORTS / "phase1/audit_frozen.json")["domains"]
    split_sizes = [{"Dataset": domain, "Split": split, "Images": sum(count.values())}
                   for domain, report in dataset.items() for split, count in report["split_counts"].items()]
    distribution = [{"Dataset": domain, "Material": label.title(),
                     "Images": report["mapped_class_counts_after_exclusions"][str(index)]}
                    for domain, report in dataset.items() for index, label in enumerate(CLASS_NAMES)]
    preprocessing = read(REPORTS / "phase2b/metrics.json")["variants"]
    losses = read(REPORTS / "phase5b1/metrics.json")
    phase6 = read(REPORTS / "phase6/statistics.json")
    phase7 = read(REPORTS / "phase7/statistics.json")
    policy = read(REPORTS / "phase10/calibration_policy.json")
    calibration = read(REPORTS / "phase10/metrics.json")
    bench = read(REPORTS / "phase8/summary.json")
    phase9 = read(REPORTS / "phase9/selection_candidates.json")
    manifest = read(REPORTS / "phase9/deployment_manifest.json")
    def stats(source, conditions=False):
        output = []
        for domain, values in source["domains"].items():
            for model, items in values["models"].items():
                for label, entry in (items.items() if conditions else [("original", items)]):
                    value = entry["macro_f1"]
                    output.append({"Dataset": domain, "Architecture": model, "Condition": label,
                                   "Macro F1": value["mean"], "Seed SD": value["sample_sd"],
                                   "95% CI low": value["ci95"][0], "95% CI high": value["ci95"][1]})
        return output

    return {"splits": split_sizes, "distribution": distribution,
            "preprocessing": [{"Variant": key, "Validation mean macro F1": row["score"]}
                              for key, row in preprocessing.items()],
            "loss": [{"Loss": key, "Validation mean macro F1": row["best_score"]} for key, row in losses.items()],
            "original": stats(phase6), "adaptation": stats(phase7, True),
            "benchmark": [{"Configuration": row["label"],
                           "CPU four-thread p95 ms": row["scenarios"]["cpu_primary"]["timings"]["end_to_end"]["p95_ms"],
                           "CPU one-thread p95 ms": row["scenarios"]["cpu_secondary"]["timings"]["end_to_end"]["p95_ms"],
                           "CUDA p95 ms": row["scenarios"]["cuda"]["timings"]["end_to_end"]["p95_ms"],
                           "Weights MiB": row["storage"]["inference_weights_bytes"] / 2**20}
                          for row in bench["candidates"].values()],
            "calibration": [{"Checkpoint": model, "Fit": code, "Dataset": domain,
                             **{name: row[name] for name in ("nll", "ece", "brier", "correct_retention",
                                                            "unknown_rejection")}}
                            for model, variants in calibration.items() for code, item in variants.items()
                            for domain, row in item["domains"].items()],
            "deployment": manifest, "policy": policy, "trace": manifest["selection_trace"],
            "pareto": phase9["pareto"], "catalog": catalog(),
            "pooled": calibration["deployment"][policy["configuration"]]["pooled"]}


def final_evaluation(stem="public"):
    if stem not in ("public", "personal"):
        raise ValueError("Unsupported final evaluation scope")
    directory = REPORTS / "phase12"
    acceptance = directory / f"{stem}_acceptance.json"
    if not acceptance.is_file():
        return None
    record = read(acceptance)
    stats = directory / f"{stem}_statistics.json"
    if record["status"] != "PASS" or sha256(stats) != record["statistics_sha256"]:
        raise ValueError("Final evaluation failed provenance verification")
    result = read(stats)
    return [{"Dataset": domain, "Configuration": key, "Macro F1": value["macro_f1"]["mean"],
             "Seed SD": value["macro_f1"]["sample_sd"], "95% CI low": value["macro_f1"]["ci95"][0],
             "95% CI high": value["macro_f1"]["ci95"][1]}
            for domain, item in result["domains"].items() for key,value in item["configurations"].items()]
