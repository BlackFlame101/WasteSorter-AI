"""Build comparison charts, freeze the winner, and report validation errors."""

import json
import os
import subprocess
import sys

import torch
from PIL import Image, ImageDraw

from .acquire_datasets import sha256
from .init_project import LEDGER, ROOT
from .manifest_dataset import CLASS_NAMES, FrozenData, make_loader
from .model_factory import restore_model
from .phase2b import VARIANTS, best
from .train import config_hash, dump_json, selection_score


def read_snapshot(path: str) -> dict:
    return torch.load(ROOT / path, map_location="cpu", weights_only=True)


def gather(results, plan):
    common = plan["base_configuration"]
    rows = {}
    for name, run in results.items():
        selected = read_snapshot(run["best_checkpoint"])
        latest = read_snapshot(run["latest_checkpoint"])
        expected = {**common, "name": f"phase2b-{name}", "preprocessing": run["lineage"]}
        digest = config_hash(expected)
        if any(snapshot["config_hash"] != digest or snapshot["config"] != expected
               or snapshot["dataset_checksums"] != plan["dataset_checksums"]
               or snapshot["model"]["metadata"]["weight_sha256"] != plan["weight_sha256"]
               for snapshot in (selected, latest)):
            raise ValueError(f"Controlled settings did not match for {name}")
        record = selected["history"][-1]
        history = latest["history"]
        if any(row["train"]["samples"] != 1668
               or row["validation"]["trashnet"]["samples"] != 359
               or row["validation"]["realwaste"]["samples"] != 618 for row in history):
            raise ValueError(f"An epoch did not cover the frozen dataset for {name}")
        score = selection_score(record["validation"], expected["monitor"])
        if score != run["best_score"] or score != max(row["selection_score"] for row in history):
            raise ValueError(f"Best snapshot does not match the selection rule for {name}")
        rows[name] = {
            "lineage": run["lineage"], "run_id": run["run_id"], "config_sha256": digest,
            "best_checkpoint": run["best_checkpoint"], "best_epoch": selected["completed_epoch"],
            "epochs_completed": latest["completed_epoch"], "score": score,
            "train": record["train"], "validation": record["validation"],
            "gap": record["validation"]["trashnet"]["macro_f1"] -
                   record["validation"]["realwaste"]["macro_f1"],
            "training_seconds": run["training_seconds"],
            "peak_cuda_bytes": run["cuda_peak_allocated_bytes"],
            "skipped_amp_steps": sum(row["train"]["amp_skipped_steps"] for row in history),
            "optimizer_steps": sum(row["train"]["optimizer_steps"] for row in history),
            "history": run["history"],
        }
    return rows


def charts(rows, out):
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "local/matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    figure, (curve, scores) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for name, row in rows.items():
        history = json.loads((ROOT / row["history"]).read_text())
        curve.plot([record["epoch"] for record in history],
                   [record["selection_score"] for record in history], label=name)
    curve.set(xlabel="Epoch", ylabel="Equal-weight mean macro F1", title="Validation learning curves")
    curve.legend()
    for index, domain in enumerate(("trashnet", "realwaste")):
        scores.bar([i + 0.34 * index for i in range(len(rows))],
                   [r["validation"][domain]["macro_f1"] for r in rows.values()],
                   width=0.32, label=domain)
    scores.set_xticks([i + 0.17 for i in range(len(rows))], list(rows))
    scores.set(ylabel="Macro F1", ylim=(0, 1), title="Selected checkpoints by validation domain")
    scores.legend()
    figure.savefig(out / "comparison.png", dpi=150)
    plt.close(figure)

    figure, axes = plt.subplots(len(rows), 2, figsize=(8, 3 * len(rows)), layout="constrained",
                                squeeze=False)
    for index, (variant, row) in enumerate(rows.items()):
        for column, domain in enumerate(("trashnet", "realwaste")):
            axis = axes[index, column]
            matrix = row["validation"][domain]["confusion_matrix"]
            axis.imshow(matrix, cmap="Blues", vmin=0, vmax=max(map(max, matrix)))
            for y, counts in enumerate(matrix):
                for x, count in enumerate(counts):
                    axis.text(x, y, str(count), ha="center", va="center",
                              color="white" if count > max(map(max, matrix)) * 0.55 else "black")
            axis.set_xticks(range(5), CLASS_NAMES, rotation=30, ha="right")
            axis.set_yticks(range(5), CLASS_NAMES)
            axis.set(title=f"{variant} · {domain}", xlabel="Predicted", ylabel="Actual")
    figure.savefig(out / "confusion_matrices.png", dpi=145)
    plt.close(figure)


def validation_errors(winner, out):
    snapshot = read_snapshot(winner["best_checkpoint"])
    config = snapshot["config"]
    device = torch.device(config["device"])
    model = restore_model(snapshot["model"]).to(device).eval()
    data = FrozenData()
    errors = []
    tile = 160
    grid = Image.new("RGB", (tile * 5, 2 * (tile + 42)), "white")
    draw = ImageDraw.Draw(grid)
    with torch.inference_mode():
        for row, domain in enumerate(("trashnet", "realwaste")):
            dataset = data.dataset(domain, "validation", lineage=tuple(config["preprocessing"]),
                                   settings=config["preprocessing_settings"])
            loader = make_loader(dataset, batch_size=config["batch_size"], device=str(device))
            wanted = set(range(len(CLASS_NAMES)))
            offset = 0
            for batch in loader:
                with torch.autocast(device.type, dtype=torch.float16):
                    predicted = model(batch["image"].to(device)).argmax(1).tolist()
                for index, (actual, prediction) in enumerate(zip(batch["label"].tolist(), predicted, strict=True)):
                    if actual == prediction or actual not in wanted:
                        continue
                    wanted.remove(actual)
                    record = dataset.rows[offset + index]
                    image = dataset.open_rgb(offset + index)
                    image.thumbnail((tile - 8, tile - 8), Image.Resampling.LANCZOS)
                    x, y = actual * tile, row * (tile + 42)
                    grid.paste(image, (x + (tile - image.width) // 2, y + (tile - image.height) // 2))
                    draw.text((x + 5, y + tile), f"{domain} validation", fill="black")
                    draw.text((x + 5, y + tile + 15), f"{CLASS_NAMES[actual]} → {CLASS_NAMES[prediction]}",
                              fill="black")
                    errors.append({"domain": domain, "image_id": record["image_id"],
                                   "actual": CLASS_NAMES[actual], "predicted": CLASS_NAMES[prediction]})
                offset += len(predicted)
                if not wanted:
                    break
    grid.save(out / "validation_errors.png")
    return errors


def summarize(results, plan, out):
    torch.set_num_threads(2)
    rows = gather(results, plan)
    if set(rows) != set(VARIANTS) or FrozenData().checksums != plan["dataset_checksums"]:
        raise ValueError("Incomplete phase or changed frozen artifacts.")
    winner_name = best({key: {"best_score": row["score"]} for key, row in rows.items()}, VARIANTS)
    winner = rows[winner_name]
    errors = validation_errors(winner, out)
    charts(rows, out)
    dump_json(out / "metrics.json", {"variants": rows, "representative_errors": errors})
    selected = {
        "variant": winner_name, "lineage": winner["lineage"], "selection_score": winner["score"],
        "preprocessing_settings": plan["base_configuration"]["preprocessing_settings"],
        "checkpoint": winner["best_checkpoint"], "checkpoint_sha256": sha256(ROOT / winner["best_checkpoint"]),
        "training_config_sha256": winner["config_sha256"], "run_id": winner["run_id"],
    }
    dump_json(out / "selected_preprocessing.json", selected)
    lines = [
        "# Phase 2B experimental results", "",
        f"**{winner_name} selected.** Lineage {', '.join(winner['lineage'])} scored {winner['score']:.4f} "
        "by equal-weight mean validation macro F1.", "",
        "| Variant | Best epoch | Train CE | TrashNet CE | TrashNet accuracy | TrashNet macro F1 | "
        "RealWaste CE | RealWaste accuracy | RealWaste macro F1 | Score | Gap | Seconds | Peak MiB | AMP skips |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, row in rows.items():
        a, b = (row["validation"][domain] for domain in ("trashnet", "realwaste"))
        lines.append(f"| {name} | {row['best_epoch']} | {row['train']['loss']:.4f} | "
                     f"{a['loss']:.4f} | {a['accuracy']:.4f} | {a['macro_f1']:.4f} | "
                     f"{b['loss']:.4f} | {b['accuracy']:.4f} | {b['macro_f1']:.4f} | "
                     f"{row['score']:.4f} | {row['gap']:+.4f} | {row['training_seconds']:.1f} | "
                     f"{row['peak_cuda_bytes'] / 2**20:.1f} | {row['skipped_amp_steps']} |")
    lines += ["", "Seconds sum completed training and validation work, excluding checkpoint I/O. "
              "Gap is TrashNet minus RealWaste macro F1. Weighted F1, all per-class scores and confusion "
              "counts are in metrics.json.", "", "## Effect of each change", ""]
    for name in VARIANTS[1:]:
        row = rows[name]
        parent = "P0" if name == "P1" else row["lineage"][-2]
        base = rows[parent]
        da = row["validation"]["trashnet"]["macro_f1"] - base["validation"]["trashnet"]["macro_f1"]
        db = row["validation"]["realwaste"]["macro_f1"] - base["validation"]["realwaste"]["macro_f1"]
        lines.append(f"- {name} versus {parent} changed mean macro F1 by {row['score'] - base['score']:+.4f} "
                     f"(TrashNet {da:+.4f}, RealWaste {db:+.4f}).")
    lines += [
        "", "The validation error grid shows the first misclassification per true class and domain "
        f"for the selected checkpoint. It contains {len(errors)} examples. "
        "Both validation domains influenced selection. This is single-seed exploratory evidence "
        "about target-validation-informed generalization.", "",
        "All six runs completed and the frozen artifact hashes matched. See selected_preprocessing.json "
        "for the exact settings, configuration fingerprint and selected checkpoint.", "",
    ]
    (out / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Phase 2B selected {winner_name}, score={winner['score']:.4f}", flush=True)
    accept(results, plan, out, winner_name)


def accept(results, plan, out, winner_name):
    entries = [json.loads(line) for line in (ROOT / LEDGER).read_text().splitlines()]
    for run in results.values():
        events = [event for event in entries if event["run_id"] == run["run_id"]]
        if ([event["status"] for event in events] != ["started", "completed"] or
                events[0]["config_hash"] != run["config_sha256"]):
            raise ValueError(f"Invalid ledger lifecycle for {run['run_id']}")
    if sha256(ROOT / "docs/EXPERIMENTAL_PROTOCOL.md") != plan["protocol_sha256"]:
        raise ValueError("The experimental protocol changed.")
    commands = [
        ("Phase 0", [sys.executable, "-m", "src.check_protocol"]),
        ("Regression suite", [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"]),
    ]
    checks = []
    for label, command in commands:
        print(f"Phase 2B acceptance: {label}", flush=True)
        completed = subprocess.run(command, cwd=ROOT, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, encoding="utf-8", errors="replace")
        path = out / f"{label.lower().replace(' ', '_')}.log"
        path.write_text(completed.stdout, encoding="utf-8")
        if (completed.returncode and label == "Regression suite"
                and "[WinError 5]" in completed.stdout and "unpacked" in completed.stdout):
            print("Retrying regression suite after transient Windows extraction rename failure.", flush=True)
            completed = subprocess.run(command, cwd=ROOT, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, encoding="utf-8", errors="replace")
            with path.open("a", encoding="utf-8") as log:
                log.write("\n--- Retry ---\n" + completed.stdout)
        checks.append((label, not completed.returncode))
    passed = all(ok for _, ok in checks)
    lines = [
        "# Phase 2B acceptance", "",
        f"**{'PASS' if passed else 'PENDING CHECKS'}.** Six preprocessing runs completed. "
        f"The predefined validation rule selected {winner_name}.", "",
        "- All runs started independently from the pinned official ImageNet backbone.",
        "- Frozen split sizes, dataset checksums, configuration fingerprints, and terminal ledger events verified.",
        "- Validation used the TrashNet and RealWaste development splits. Selection never used final tests.",
        *[f"- {name}: {'PASS' if ok else 'FAIL'}." for name, ok in checks],
        "", "See RESULTS.md for the full comparison and selected_preprocessing.json for the exact frozen pipeline.",
        "", "Phase 5B remains pending.", "",
    ]
    (out / "ACCEPTANCE.md").write_text("\n".join(lines), encoding="utf-8")
    if not passed:
        raise RuntimeError("Phase 2B regression checks did not pass. See the local logs.")
