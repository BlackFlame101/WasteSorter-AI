"""Report the completed search and freeze one configuration per model."""
from collections import Counter

from .acquire_datasets import sha256
from .init_project import ROOT
from .manifest_dataset import FrozenData
from .phase2b_report import charts, read_snapshot
from .phase5b1_report import acceptance_checks
from .train import dump_json


def finalize(results, plan, out):
    rows = {}
    for key, run in results.items():
        slot = plan["slots"][key]
        config = slot["config"]
        snapshot = read_snapshot(run["best_checkpoint"])
        metrics = snapshot["history"][-1]["validation"]
        rows[key] = {**run, **slot, "validation": metrics,
                     "gap": metrics["trashnet"]["macro_f1"] - metrics["realwaste"]["macro_f1"]}
    if len(rows) != 15 or set(rows) != set(plan["slots"]) or set(
        Counter(row["config"]["model"] for row in rows.values()).values()
    ) != {3}:
        raise ValueError("Incomplete or unequal search budget")
    for key, path in {
        "protocol_sha256": "docs/EXPERIMENTAL_PROTOCOL.md",
        "preprocessing_sha256": "reports/phase2b/selected_preprocessing.json",
        "loss_sha256": "reports/phase5b1/selected_loss.json",
    }.items():
        if sha256(ROOT / path) != plan[key]:
            raise ValueError(f"Frozen artifact changed: {path}")
    if FrozenData().checksums != plan["dataset_checksums"]:
        raise ValueError("Frozen dataset checksums changed")

    leaders = {}
    for key, row in rows.items():
        model = row["config"]["model"]
        if model not in leaders or row["best_score"] > leaders[model]["best_score"]:
            leaders[model] = {**row, "slot": key}
    for row in leaders.values():
        row.update(checkpoint_sha256=sha256(ROOT / row["best_checkpoint"]),
                   preprocessing_sha256=plan["preprocessing_sha256"], loss_sha256=plan["loss_sha256"],
                   justification="Highest equal-weight mean validation macro F1 for this model; ties favor lower LR.")
    for model in leaders:
        model_rows = {key.rsplit("-", 1)[-1]: row for key, row in rows.items()
                      if row["config"]["model"] == model}
        model_out = out / model
        model_out.mkdir(exist_ok=True)
        charts(model_rows, model_out)

    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    for index in range(3):
        ax.bar([i + index * 0.24 for i in range(5)],
               [rows[f"{model}-H{index + 1}"]["best_score"] for model in leaders],
               width=0.23, label=f"H{index+1}")
    ax.set_xticks([i + 0.24 for i in range(5)], [m.replace("_", " ") for m in leaders],
                  rotation=24, ha="right")
    ax.set(ylabel="Mean validation macro F1", ylim=(0, 1))
    ax.legend()
    fig.savefig(out / "architecture_comparison.png", dpi=150)
    plt.close(fig)

    lines = ["# Phase 5B.2 search results", "",
             "| Model / slot | LR | Best / completed epoch | TrashNet accuracy | TrashNet F1 | RealWaste accuracy | RealWaste F1 | Mean F1 | Gap | Seconds | Peak MiB | AMP skips |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for key, row in rows.items():
        a, b = (row["validation"][domain] for domain in ("trashnet", "realwaste"))
        lines.append(f"| {key} | {row['config']['schedule'][0]['backbone_lr']:g} | {row['best_epoch']} / "
                     f"{row['completed_epoch']} | {a['accuracy']:.4f} | {a['macro_f1']:.4f} | "
                     f"{b['accuracy']:.4f} | {b['macro_f1']:.4f} | {row['best_score']:.4f} | "
                     f"{row['gap']:+.4f} | {row['training_seconds']:.1f} | "
                     f"{row['cuda_peak_allocated_bytes']/2**20:.1f} | {row['amp_skips']} |")
    lines += ["", "The gap is TrashNet minus RealWaste macro F1. Times exclude checkpoint I/O.",
              "", "## Configuration selected per model", ""]
    for model, row in leaders.items():
        candidates = [candidate for candidate in rows.values() if candidate["config"]["model"] == model]
        spread = 100 * (row["best_score"] - min(candidate["best_score"] for candidate in candidates))
        lines.append(f"- {model}: {row['slot'].rsplit('-',1)[-1]} scored {row['best_score']:.4f}. "
                     f"The grid spanned {spread:.2f} percentage points for this model.")
    lines += ["", "## MobileNetV3-Small at matched rates", "",
              "| Slot | Pretrained minus scratch mean F1 (pp) | Pretrained epochs | Scratch epochs |",
              "| --- | ---: | ---: | ---: |"]
    for index in range(1, 4):
        pretrained = rows[f"mobilenet_v3_small_pretrained-H{index}"]
        scratch = rows[f"mobilenet_v3_small_scratch-H{index}"]
        delta = 100 * (pretrained["best_score"] - scratch["best_score"])
        lines.append(f"| H{index} | {delta:+.2f} | {pretrained['completed_epoch']} | "
                     f"{scratch['completed_epoch']} |")
    lines += ["", "MobileNetV3-Small initialization comparisons should use matched learning-rate slots. "
              "The respective best configurations may use different rates, and validation-based stopping "
              "can yield different realized update counts even at matched settings. These seed-42 "
              "validation results support per-model configuration selection.", "",
              "Per-class metrics and confusion counts are in metrics.json. The reference P2/L0 run was reused "
              "for the exactly equivalent pretrained MobileNetV3-Small center-rate slot.", ""]
    (out / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    dump_json(out / "metrics.json", rows)
    checks = acceptance_checks(out)
    passed = all(checks.values())
    (out / "ACCEPTANCE.md").write_text("\n".join([
        "# Phase 5B.2 acceptance", "", f"**{'PASS' if passed else 'PENDING CHECKS'}**", "",
        "Fifteen valid slots, three per model, with one documented reuse. The runner verified "
        "frozen artifacts, model initialization provenance, configuration fingerprints and ledger events.",
        "Only frozen TrashNet training and the two permitted development validation splits were used.", "",
        *[f"- {name}: {'PASS' if ok else 'FAIL'}." for name, ok in checks.items()],
        "", "Phase 5B.3 remains pending.", "",
    ]), encoding="utf-8")
    if not passed:
        raise RuntimeError("Acceptance checks failed. See the local logs.")
    dump_json(out / "selected_configurations.json", leaders)
