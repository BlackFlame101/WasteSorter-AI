"""Evaluate comparable validation diagnostics and publish the loss comparison."""

import subprocess
import sys

import torch
from torch.nn import functional as F

from .acquire_datasets import sha256
from .init_project import ROOT
from .manifest_dataset import FrozenData
from .model_factory import restore_model
from .phase2b_report import charts, read_snapshot
from .train import dump_json, make_inputs, resolve_device, seed_everything


def probability_metrics(logits, targets, bins=15):
    probabilities = logits.softmax(dim=1)
    confidence, prediction = probabilities.max(dim=1)
    correct = prediction.eq(targets).to(confidence.dtype)
    indices = (confidence * bins).long().clamp(max=bins - 1)
    accuracy_sum = torch.zeros(bins, dtype=confidence.dtype).scatter_add_(0, indices, correct)
    confidence_sum = torch.zeros_like(accuracy_sum).scatter_add_(0, indices, confidence)
    nll = F.cross_entropy(logits, targets).item()
    return {
        "unweighted_cross_entropy": nll,
        "nll": nll,
        "ece": (accuracy_sum - confidence_sum).abs().sum().item() / len(targets),
        "brier": (probabilities - F.one_hot(targets, logits.shape[1])).square().sum(dim=1).mean().item(),
    }


def diagnostics(snapshot, data):
    config = snapshot["config"]
    device = resolve_device(config["device"])
    seed_everything(config)
    model = restore_model(snapshot["model"]).to(device).eval()
    _, validators = make_inputs(config, data, device)
    outputs = {}
    with torch.inference_mode():
        for domain, loader in validators.items():
            logits, labels = [], []
            for batch in loader:
                with torch.autocast(device.type, dtype=torch.float16, enabled=config["amp"]):
                    prediction = model(batch["image"].to(device))
                logits.append(prediction.float().cpu())
                labels.append(batch["label"])
            predictions, targets = torch.cat(logits), torch.cat(labels)
            if not torch.isfinite(predictions).all():
                raise ValueError(f"Nonfinite diagnostic logits for {domain}")
            outputs[domain] = probability_metrics(predictions, targets)
    return outputs


def acceptance_checks(out):
    commands = {
        "phase_0": ["src.check_protocol"],
        "regression_suite": ["unittest", "discover", "-s", "tests", "-v"],
    }
    checks = {}
    for name, command in commands.items():
        print(f"Phase 5B.1 acceptance: {name}", flush=True)
        result = subprocess.run([sys.executable, "-m", *command], cwd=ROOT,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                encoding="utf-8", errors="replace")
        log = result.stdout
        if (name == "regression_suite" and result.returncode
                and "[WinError 5]" in log and "unpacked" in log):
            result = subprocess.run([sys.executable, "-m", *command], cwd=ROOT,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    encoding="utf-8", errors="replace")
            log += "\n--- Retry after transient Windows extraction rename failure ---\n" + result.stdout
        (out / f"{name}.log").write_text(log, encoding="utf-8")
        checks[name] = result.returncode == 0
    return checks


def finalize(results, plan, out):
    data = FrozenData()
    if (data.checksums != plan["dataset_checksums"]
            or sha256(ROOT / "reports/phase2b/selected_preprocessing.json") != plan["preprocessing_sha256"]
            or sha256(ROOT / "docs/EXPERIMENTAL_PROTOCOL.md") != plan["protocol_sha256"]):
        raise ValueError("Frozen dataset, preprocessing, or protocol changed.")
    rows = {}
    for name, run in results.items():
        print(f"Phase 5B.1 {name}: evaluating common validation diagnostics", flush=True)
        checkpoint = read_snapshot(run["best_checkpoint"])
        epoch = checkpoint["history"][-1]
        a, b = (epoch["validation"][domain] for domain in ("trashnet", "realwaste"))
        rows[name] = {
            **run, "score": run["best_score"], "validation": epoch["validation"],
            "train": epoch["train"], "diagnostics": diagnostics(checkpoint, data),
            "gap": a["macro_f1"] - b["macro_f1"],
        }
    winner_name = max(rows, key=lambda name: rows[name]["score"])
    winner = rows[winner_name]
    selected = {
        "variant": winner_name, "loss": winner["loss"],
        "parameters": {"class_weights": plan["class_weights"]} if winner_name == "L1" else
                      {"label_smoothing": plan["label_smoothing"]} if winner_name == "L2" else {},
        "score": winner["score"], "run_id": winner["run_id"],
        "training_config_sha256": winner["config_sha256"],
        "checkpoint": winner["best_checkpoint"], "checkpoint_sha256": sha256(ROOT / winner["best_checkpoint"]),
        "preprocessing_sha256": plan["preprocessing_sha256"],
    }
    charts(rows, out)
    dump_json(out / "metrics.json", rows)
    headings = ("| Loss | Best epoch | TrashNet accuracy | TrashNet macro F1 | RealWaste accuracy | "
                "RealWaste macro F1 | Mean macro F1 | Gap | Seconds | Peak MiB | AMP skips |")
    lines = ["# Phase 5B.1 loss comparison", "",
             f"**{winner_name} selected** with {winner['score']:.4f} mean validation macro F1.", "",
             headings, "| --- |" + " ---: |" * 10]
    for name, row in rows.items():
        a, b = (row["validation"][domain] for domain in ("trashnet", "realwaste"))
        lines.append(f"| {name} | {row['best_epoch']} | {a['accuracy']:.4f} | {a['macro_f1']:.4f} | "
                     f"{b['accuracy']:.4f} | {b['macro_f1']:.4f} | {row['score']:.4f} | "
                     f"{row['gap']:+.4f} | {row['training_seconds']:.1f} | "
                     f"{row['cuda_peak_allocated_bytes'] / 2**20:.1f} | {row['amp_skips']} |")
    lines += ["", "Gap is TrashNet minus RealWaste macro F1. Seconds exclude checkpoint I/O.",
              "", "## Validation loss and calibration diagnostics", "",
              "| Loss | Domain | Configured objective | Common CE / NLL | ECE | Brier |",
              "| --- | --- | ---: | ---: | ---: | ---: |"]
    for name, row in rows.items():
        for domain, metrics in row["diagnostics"].items():
            lines.append(f"| {name} | {domain} | {row['validation'][domain]['loss']:.4f} | "
                         f"{metrics['nll']:.4f} | {metrics['ece']:.4f} | {metrics['brier']:.4f} |")
    lines += ["", "ECE uses 15 equal-width confidence bins. Multiclass Brier sums squared errors across "
              "classes then averages across examples. These are descriptive diagnostics.",
              "", "## Comparison against standard cross-entropy", ""]
    for name in ("L1", "L2"):
        row, base = rows[name], rows["L0"]
        a, b = (100 * (row["validation"][domain]["macro_f1"] - base["validation"][domain]["macro_f1"])
                for domain in ("trashnet", "realwaste"))
        lines.append(f"- {name}: {100*(row['score'] - base['score']):+.2f} pp mean macro F1 "
                     f"(TrashNet {a:+.2f} pp, RealWaste {b:+.2f} pp).")
    lines += ["", "The fixed selection rule chose the highest equal-weight validation score. "
              "This is single-seed exploratory evidence. See metrics.json for per-class precision, "
              "recall, F1 and confusion counts.", ""]
    if plan["reused_l0"]:
        lines += [f"L0 reuses the exact Phase 2B P2 run {plan['reused_l0']} and its epoch-{rows['L0']['best_epoch']} checkpoint.", ""]
    (out / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    checks = acceptance_checks(out)
    passing = all(checks.values())
    (out / "ACCEPTANCE.md").write_text("\n".join([
        "# Phase 5B.1 acceptance", "",
        f"**{'PASS' if passing else 'PENDING CHECKS'}.** Three comparable loss configurations completed.", "",
        "- Verified frozen P2 preprocessing, dataset and protocol hashes, official weight provenance, configuration fingerprints and completed ledger entries.",
        "- Training used only 1,668 TrashNet training images. Both development validation domains informed selection.",
        f"- Phase 0 protocol: {'PASS' if checks['phase_0'] else 'FAIL'}.",
        f"- Regression suite: {'PASS' if checks['regression_suite'] else 'FAIL'}.",
        "", "See RESULTS.md and metrics.json. Hyperparameter search remains pending.", "",
    ]), encoding="utf-8")
    if not passing:
        raise RuntimeError("Acceptance checks did not pass. See local logs.")
    dump_json(out / "selected_loss.json", selected)
    print(f"Phase 5B.1 selected {winner_name}: {winner['score']:.4f}", flush=True)
