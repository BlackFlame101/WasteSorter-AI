"""Run the frozen Phase 8 benchmark in isolated per-configuration workers."""
import argparse
import gc
import io
import json
import os
import random
import subprocess
import sys

import cv2
import torch
import yaml

from .acquire_datasets import sha256
from .benchmark_host import available_cpus, inventory
from .benchmarking import METRICS, Pipeline, configure_threads, cpu_memory, prepare, repetition, summarize
from .experiment_log import _locked
from .init_project import ROOT
from .manifest_dataset import CLASS_NAMES, FrozenData, verified_bytes
from .model_factory import restore_model
from .model_inspection import inspect_model
from .phase5b1_report import acceptance_checks
from .phase6 import DOMAINS, MODELS, read, validation_rows
from .phase7 import ladder
from .preprocessing import Preprocess
from .train import config_hash, dump_json
from .training_checkpoint import atomic_write

OUT = ROOT / "reports/phase8"
SEED = 42
INPUT_SEED = 842027
SOURCES = ("src/phase8.py", "src/benchmarking.py", "src/benchmark_host.py",
           "src/phase8_report.py", "src/model_factory.py", "src/model_inspection.py",
           "src/preprocessing.py", "src/manifest_dataset.py", "tests/test_phase8.py", "docs/PHASE8.md")


def settings():
    path = ROOT / "configs/benchmark.yaml"
    configuration = yaml.safe_load(path.read_bytes())
    if configuration != {"batch_size": 1, "primary": {"device": "cpu", "threads": 4, "p95_ms_max": 100},
                         "secondary": {"device": "cpu", "threads": 1, "p95_ms_max": 50},
                         "warmup_iterations": 50, "measured_iterations": 300, "repeats": 3}:
        raise ValueError("V3 benchmark configuration differs")
    return configuration


def input_manifest(data):
    rng = random.Random(INPUT_SEED)
    warmups, measured = [], []
    for domain in DOMAINS:
        rows = validation_rows(data, domain)
        for label in range(len(CLASS_NAMES)):
            eligible = sorted(key for key, row in rows.items() if int(row["class_id"]) == label)
            chosen = rng.sample(eligible, 35)
            warmups.extend((domain, key) for key in chosen[:5])
            measured.extend((domain, key) for key in chosen[5:])
    rng.shuffle(warmups)
    rng.shuffle(measured)
    return {"warmup": [list(pair) for pair in warmups], "measured": [list(pair) for pair in measured]}


def encoded_images(data, entries, *, split="validation"):
    if split != "validation":
        raise PermissionError("Phase 8 permits supported validation images only")
    rows = {dom: validation_rows(data, dom, split) for dom in DOMAINS}
    encoded = []
    for domain, image_id in entries:
        row = rows[domain].get(image_id)
        if row is None:
            raise PermissionError("Image ID falls outside the frozen supported validation split")
        path = (data.root / row["relative_path"]).resolve()
        if not path.is_relative_to(data.root / "data/raw" / domain):
            raise ValueError("Validation path escapes its data directory")
        encoded.append(verified_bytes(path, row["sha256"]))
    return encoded


def candidate(model, key, run, config, reference, accuracy, data, ledger):
    path = ROOT / run["best_checkpoint"]
    if not path.resolve().is_relative_to((ROOT / "experiments").resolve()):
        raise ValueError("Checkpoint falls outside local experiments")
    digest = sha256(path)
    events = ledger[run["run_id"]]
    expected_hash = config_hash(config)
    if (digest != reference["checkpoint_sha256"] or reference["run_id"] != run["run_id"]
            or reference["checkpoint"] != run["best_checkpoint"]
            or reference["dataset_checksums"] != data.checksums
            or reference["config_sha256"] != expected_hash or reference["classes"] != list(CLASS_NAMES)
            or config["seed"] != SEED or config["model"] != model
            or [event["status"] for event in events] != ["started", "completed"]
            or events[0]["dataset_hash"] != data.checksums["images.csv"]
            or events[0]["seed"] != SEED or events[0]["config_hash"] != expected_hash
            or events[1]["details"]["best_checkpoint"] != run["best_checkpoint"]):
        raise ValueError(f"Checkpoint reference or ledger mismatch for {key}")
    return {"key": key, "model": model, "seed": SEED, "run_id": run["run_id"],
            "checkpoint": run["best_checkpoint"], "checkpoint_sha256": digest,
            "config_sha256": expected_hash, "validation": run["validation"],
            "full_checkpoint_bytes": path.stat().st_size, "accuracy": accuracy}


def freeze(data):
    benchmarks = settings()
    protocol = sha256(ROOT / "docs/EXPERIMENTAL_PROTOCOL.md")
    preprocessing = ROOT / "reports/phase2b/selected_preprocessing.json"
    prep = read(preprocessing)
    original = ROOT / "reports/phase5b3"
    phase6 = ROOT / "reports/phase6"
    phase7 = ROOT / "reports/phase7"
    for directory in (original, phase6, phase7):
        if "**PASS.**" not in (directory / "ACCEPTANCE.md").read_text(encoding="utf-8"):
            raise ValueError(f"Acceptance report missing PASS for {directory.name}")
    base_plan, adapt_plan = (read(directory / "frozen_plan.json") for directory in (original, phase7))
    base_runs = read(original / "metrics.json")["runs"]
    adapt_runs = read(phase7 / "runs.json")
    base_stats, adapt_stats = (read(directory / "statistics.json") for directory in (phase6, phase7))
    if (prep["lineage"] != ["P1", "P2"] or prep["preprocessing_settings"]["image_size"] != 224
            or base_plan["protocol_sha256"] != protocol or adapt_plan["inputs"]["protocol"] != protocol
            or base_stats["protocol_sha256"] != protocol
            or adapt_plan["inputs"]["phase6_statistics"] != sha256(phase6 / "statistics.json")
            or adapt_plan["inputs"]["parent_metrics"] != sha256(original / "metrics.json")
            or base_plan["preprocessing_sha256"] != sha256(preprocessing)
            or any(source["dataset_checksums"] != data.checksums
                   for source in (base_plan, adapt_plan, base_stats, adapt_stats))
            or len(base_runs) != 15 or len(adapt_runs) != 24):
        raise ValueError("Frozen benchmark sources differ from accepted experiments")
    records = ladder()
    candidates = {}
    for model in MODELS:
        key = f"{model}-{SEED}"
        reference = json.loads(verified_bytes(original / model / f"predictions-{SEED}.json",
                                              base_stats["prediction_sha256"][key]))["reference"]
        accuracy = {domain: base_stats["domains"][domain]["models"][model]["macro_f1"] for domain in DOMAINS}
        candidates[model] = candidate(model, key, base_runs[key], base_plan["slots"][key]["config"],
                                      reference, accuracy, data, records)
    adapted_seed42 = [(key, config) for key, config in adapt_plan["slots"].items() if config["seed"] == SEED]
    if len(adapted_seed42) != 8:
        raise ValueError("Expected eight Phase 7 configurations")
    for key, config in adapted_seed42:
        model, fraction = config["model"], config["adaptation"]["fraction"]
        entry = adapt_runs[key]
        reference = json.loads(verified_bytes(phase7 / "predictions" / f"{key}.json",
                                              entry["predictions_sha256"]))["reference"]
        parent = candidates[model]
        if (reference["parent"] != parent["checkpoint"] or reference["parent_sha256"] != parent["checkpoint_sha256"]
                or config["adaptation"]["parent_path"] != parent["checkpoint"]
                or config["adaptation"]["parent_sha256"] != parent["checkpoint_sha256"]
                or entry["optimizer_updates"] != 75):
            raise ValueError(f"Adaptation provenance differs for {key}")
        accuracy = {domain: adapt_stats["domains"][domain]["models"][model][fraction]["macro_f1"]
                    for domain in DOMAINS}
        identifier = f"{model}-adapt-{fraction}"
        candidates[identifier] = candidate(model, key, entry, config, reference, accuracy, data, records)

    threads = min(benchmarks["primary"]["threads"], available_cpus())
    if threads < 1:
        raise RuntimeError("No eligible CPU available")
    return {"protocol_sha256": protocol, "dataset_checksums": data.checksums, "benchmark": benchmarks,
            "benchmark_config_sha256": sha256(ROOT / "configs/benchmark.yaml"),
            "source_sha256": {name: sha256(ROOT / name) for name in SOURCES},
            "preprocessing": prep["preprocessing_settings"], "lineage": prep["lineage"],
            "input_seed": INPUT_SEED, "images": input_manifest(data), "precision": "fp32",
            "scenarios": {"cpu_primary": {"device": "cpu", "threads": threads},
                          "cpu_secondary": {"device": "cpu", "threads": 1},
                          "cuda": {"device": "cuda:0", "threads": threads}},
            "candidates": candidates}


def load_model(path, expected, plan):
    # Verify the exact bytes deserialized, including against edits between reads.
    payload = torch.load(io.BytesIO(verified_bytes(path, expected["checkpoint_sha256"])),
                         map_location="cpu", weights_only=True)
    config = payload["config"]
    if (config_hash(config) != expected["config_sha256"] or payload["config_hash"] != expected["config_sha256"]
            or payload["dataset_checksums"] != plan["dataset_checksums"]
            or payload["history"][-1]["validation"] != expected["validation"]
            or tuple(payload["classes"]) != CLASS_NAMES
            or config["model"] != expected["model"] or config["seed"] != expected["seed"]
            or config["preprocessing"] != plan["lineage"]
            or config["preprocessing_settings"] != plan["preprocessing"]):
        raise ValueError("Benchmark checkpoint state differs from the frozen candidate")
    return restore_model(payload["model"]).float().eval()


def verify_output(result, candidate, plan, directory):
    if (result["plan_sha256"] != config_hash(plan)
            or result["checkpoint_sha256"] != candidate["checkpoint_sha256"]
            or set(result["scenarios"]) != set(plan["scenarios"])
            or result["storage"]["inference_weights_bytes"] != (directory / "weights.pt").stat().st_size
            or result["storage"]["weights_sha256"] != sha256(directory / "weights.pt")
            or result["storage"]["checkpoint_bytes"] != candidate["full_checkpoint_bytes"]):
        raise ValueError("Benchmark output provenance or storage differs")
    benchmark = plan["benchmark"]
    for name, scenario in result["scenarios"].items():
        if (scenario["settings"] != plan["scenarios"][name] or scenario["interop_threads"] != 1
                or scenario["warmup_iterations"] != benchmark["warmup_iterations"]
                or len(scenario["repetitions"]) != benchmark["repeats"]):
            raise ValueError(f"Benchmark scenario differs for {name}")
        for trial in scenario["repetitions"]:
            if (set(trial["samples_ms"]) != set(METRICS)
                    or any(len(samples) != benchmark["measured_iterations"]
                           for samples in trial["samples_ms"].values())
                    or trial["summary"] != {metric: summarize(samples)
                                            for metric, samples in trial["samples_ms"].items()}):
                raise ValueError("Benchmark trial samples or summaries differ")
        expected = {metric: summarize([sample for trial in scenario["repetitions"]
                                       for sample in trial["samples_ms"][metric]]) for metric in METRICS}
        if expected != scenario["summary"]:
            raise ValueError("Pooled latency metrics differ from raw repetitions")


def worker(identifier):
    plan = read(OUT / "frozen_plan.json")
    expected = plan["candidates"][identifier]
    directory = OUT / "candidates" / identifier
    directory.mkdir(parents=True, exist_ok=True)
    data = FrozenData()
    if plan["dataset_checksums"] != data.checksums or plan["images"] != input_manifest(data):
        raise ValueError("Benchmark manifest differs from the frozen validation inputs")
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    configure_threads(plan["scenarios"]["cpu_primary"]["threads"])
    process_before_load = cpu_memory()
    model = load_model(ROOT / expected["checkpoint"], expected, plan)
    warmup, measured = (encoded_images(data, plan["images"][name]) for name in ("warmup", "measured"))
    transform = Preprocess(plan["preprocessing"], tuple(plan["lineage"]), training=False)
    inspected = inspect_model(model, prepare(warmup[0], transform))
    weights = directory / "weights.pt"
    atomic_write(weights, lambda stream: torch.save(model.state_dict(), stream))
    gc.collect()
    result = {"plan_sha256": config_hash(plan), "checkpoint_sha256": expected["checkpoint_sha256"],
              "complexity": {key: inspected[key] for key in ("total_parameters", "macs", "parameter_bytes",
                                                             "buffer_bytes", "compute_convention")},
              "storage": {"inference_weights_bytes": weights.stat().st_size,
                          "checkpoint_bytes": expected["full_checkpoint_bytes"], "weights_sha256": sha256(weights)},
              "working_set_before_model_load": process_before_load,
              "scenarios": {}}
    with torch.inference_mode():
        for name, spec in plan["scenarios"].items():
            # JSON is written in the frozen CPU-primary, CPU-secondary, CUDA order.
            configure_threads(spec["threads"])
            device = torch.device(spec["device"])
            model.to(device)
            pipeline = Pipeline(model, transform, device)
            runs = []
            for index in range(plan["benchmark"]["repeats"]):
                print(f"{identifier} | {name} | repetition {index + 1}/3", flush=True)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                    torch.cuda.reset_peak_memory_stats(device)
                trial = repetition(warmup, measured, pipeline.measure, cpu_memory)
                if device.type == "cuda":
                    trial["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
                    trial["cuda_peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
                runs.append(trial)
            result["scenarios"][name] = {
                "settings": spec, "interop_threads": torch.get_num_interop_threads(),
                "warmup_iterations": len(warmup), "repetitions": runs,
                "summary": {metric: summarize([sample for trial in runs for sample in trial["samples_ms"][metric]])
                            for metric in METRICS},
            }
    verify_output(result, expected, plan, directory)
    dump_json(directory / "benchmark.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-only", action="store_true", help="Verify and freeze inputs without timing")
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker is not None:
        worker(args.worker)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    with _locked(OUT / "runner.lock"):
        plan = freeze(FrozenData())
        plan_path = OUT / "frozen_plan.json"
        if plan_path.exists() and read(plan_path) != plan:
            raise ValueError("Phase 8 plan already exists and differs from current frozen inputs")
        if not plan_path.exists():
            dump_json(plan_path, plan)
        if args.plan_only:
            print(f"Frozen {len(plan['candidates'])} configurations and 350 validation inputs.", flush=True)
            return
        if not torch.cuda.is_available():
            raise RuntimeError("Phase 8 requires a CUDA device for its GPU comparison")
        acceptance = OUT / "ACCEPTANCE.md"
        acceptance.write_text("# Phase 8 acceptance\n\n**PENDING.**\n", encoding="utf-8")
        cv2.setNumThreads(1)
        hardware = inventory()
        hardware_path = OUT / "hardware_private.json"
        if hardware_path.exists() and read(hardware_path) != hardware:
            raise ValueError("Cannot combine results from different benchmark host settings")
        if not hardware_path.exists():
            dump_json(hardware_path, hardware)
        results = {}
        for index, (identifier, entry) in enumerate(plan["candidates"].items(), 1):
            directory = OUT / "candidates" / identifier
            path = directory / "benchmark.json"
            print(f"Phase 8 candidate {index}/{len(plan['candidates'])}: {identifier}", flush=True)
            if not path.exists():
                subprocess.run([sys.executable, "-u", "-m", "src.phase8", "--worker", identifier],
                               cwd=ROOT, check=True)
            result = read(path)
            verify_output(result, entry, plan, directory)
            results[identifier] = result
        if freeze(FrozenData()) != plan:
            raise ValueError("Frozen Phase 8 inputs changed during benchmarking")
        os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "local/matplotlib"))
        from .phase8_report import report
        report(plan, results, OUT)
        checks = acceptance_checks(OUT)
        passing = all(checks.values())
        lines = ["# Phase 8 acceptance", "", f"**{'PASS' if passing else 'FAIL'}.**", "",
                 "- All 13 configurations measured independently in three FP32 scenarios.",
                 "- Verified 50 excluded warmups and 300 measured batch-one observations in each of three repetitions.",
                 "- Verified frozen V3 targets, P2 evaluation preprocessing, validation-only IDs, checkpoint and weights hashes.",
                 "- Verified pooled metrics against raw timing samples. Generated comparisons, plots and preliminary Pareto analysis.",
                 "- Phase 9 selection remains pending."]
        lines.extend(f"- {name}: {'PASS' if ok else 'FAIL'}." for name, ok in checks.items())
        acceptance.write_text("\n".join(lines) + "\n", encoding="utf-8")
        if not passing:
            raise RuntimeError("Phase 8 verification failed. See local logs.")


if __name__ == "__main__":
    main()
