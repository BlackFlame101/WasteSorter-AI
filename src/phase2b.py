"""Run the six dependency-ordered Phase 2B preprocessing experiments."""

import json
from pathlib import Path

from .acquire_datasets import sha256
from .experiment_log import ExperimentLog, _locked
from .init_project import LEDGER, ROOT
from .manifest_dataset import FrozenData
from .model_factory import MODEL_SPECS, WEIGHT_CACHE, official_weights
from .train import config_from, config_hash, dump_json, execute

OUT = ROOT / "reports/phase2b"
VARIANTS = ("P0", "P1", "P2", "P3", "P4", "P5")


def best(results: dict, variants) -> str:
    # max keeps the first candidate on an exact tie.
    return max(variants, key=lambda name: results[name]["best_score"])


def pipeline(variant: str, results: dict) -> list[str]:
    if variant in ("P0", "P1"):
        return [variant]
    if variant == "P2":
        return [best(results, ("P0", "P1")), variant]
    if variant == "P5":
        return [*results[best(results, VARIANTS[:5])]["lineage"], variant]
    previous = VARIANTS[VARIANTS.index(variant) - 1]
    return [*results[previous]["lineage"], variant]


def run_or_recover(config: dict) -> dict:
    entries = [json.loads(line) for line in (ROOT / LEDGER).read_text().splitlines()]
    matching = [entry for entry in entries
                if entry["status"] == "started" and entry["config_hash"] == config_hash(config)]
    if not matching:
        return execute(config)
    run_id = matching[-1]["run_id"]
    terminal = next((entry for entry in entries
                     if entry["run_id"] == run_id and entry["status"] != "started"), None)
    if terminal and terminal["status"] == "completed":
        return terminal["details"]
    if terminal and terminal["status"] == "failed":
        raise RuntimeError(f"Stopped at failed run {run_id}: {terminal['details'].get('error')}")
    phase = "phase7" if "adaptation" in config else "phase5a"
    latest = ROOT / "experiments" / phase / run_id / "latest.pt"
    if terminal is None:
        # This runner holds an exclusive phase lock. A previous process left an unmatched start.
        ExperimentLog().finish(run_id, "interrupted", details={
            "category": config["category"], "reason": "Previous phase runner exited without a terminal event",
            "latest_checkpoint": str(latest.relative_to(ROOT)) if latest.is_file() else None,
        })
    if phase == "phase7" and not latest.is_file():
        # An interrupted resume may have exited before saving a new epoch.
        for older in reversed(matching[:-1]):
            previous = ROOT / "experiments" / phase / older["run_id"] / "latest.pt"
            if previous.is_file():
                latest = previous
                break
    if latest.is_file():
        return execute(config, resume_path=latest)
    return execute(config)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with _locked(OUT / "runner.lock"):
        config = config_from(ROOT / "configs/phase2b.yaml")
        data = FrozenData()
        counts = {
            "trashnet_train": len(data.dataset("trashnet", "train")),
            "trashnet_validation": len(data.dataset("trashnet", "validation")),
            "realwaste_validation": len(data.dataset("realwaste", "validation")),
        }
        if counts != {"trashnet_train": 1668, "trashnet_validation": 359, "realwaste_validation": 618}:
            raise ValueError(f"Unexpected frozen split sizes: {counts}")
        weights = MODEL_SPECS[config["model"]].weights
        _, digest = official_weights(weights, WEIGHT_CACHE, download=False)
        plan = {
            "base_configuration": config, "split_counts": counts, "dataset_checksums": data.checksums,
            "weight_sha256": digest, "order": list(VARIANTS),
            "selection": "Equal-weight mean of TrashNet and RealWaste validation macro F1.",
            "tie_policy": "Earliest epoch for checkpoints and earliest variant for pipeline selection.",
            "protocol_sha256": sha256(ROOT / "docs/EXPERIMENTAL_PROTOCOL.md"),
        }
        plan_path = OUT / "frozen_plan.json"
        if plan_path.exists() and json.loads(plan_path.read_bytes()) != plan:
            raise ValueError("The Phase 2B plan already exists and differs from the requested settings.")
        if not plan_path.exists():
            dump_json(plan_path, plan)
        results = {}
        for variant in VARIANTS:
            lineage = pipeline(variant, results)
            settings = {**config, "name": f"phase2b-{variant}", "preprocessing": lineage}
            print(f"Phase 2B {variant}: {' -> '.join(lineage)}", flush=True)
            summary = run_or_recover(settings)
            if summary["status"] != "completed":
                raise RuntimeError(f"{variant} did not complete; stop before advancing.")
            results[variant] = {**summary, "lineage": lineage, "config_sha256": config_hash(settings)}
            dump_json(OUT / "runs.json", results)
        from .phase2b_report import summarize

        summarize(results, plan, OUT)


if __name__ == "__main__":
    main()
