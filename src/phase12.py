"""Frozen independent evaluation entry point."""
import argparse
import io
from collections import defaultdict

import numpy as np
import torch

from .acquire_datasets import sha256
from .calibrated_inference import configure_fp32, decode
from .experiment_log import _locked
from .init_project import ROOT, MANIFEST, MANIFEST_COLUMNS
from .manifest_dataset import CLASS_NAMES, FrozenData, csv_rows, verified_bytes
from .model_factory import restore_model
from .phase6 import read, DOMAINS, MODELS, SEEDS
from .phase9 import OUT as PHASE9, freeze_file, load_deployment
from .preprocessing import Preprocess
from .train import config_hash, dump_json

OUT = ROOT / "reports/phase12"
CAL = ROOT / "reports/phase10"
DEPLOYED = "mobilenet_v3_large_pretrained-42-0.25"
BASE = "waste_cnn-42"
COUNTS = {"trashnet": (357, 96), "realwaste": (927, 1162)}
POLICY_MODELS = {BASE: "waste_cnn", "deployment": "deployment"}
AUTHORIZATION = "User explicitly authorized Phase 12 independent final evaluation in the project conversation."


def split_rows(rows, domain):
    return {kind: sorted((r for r in rows if r["status"] == "valid" and r["dataset"] == domain
                          and r["split"] == split and r["label_kind"] in kinds), key=lambda r: r["image_id"])
            for kind, split, kinds in (("supported", "test", {"supported"}),
                                       ("unknown", "unknown_test", {"unsupported", "ambiguous"}))}


def preflight(data):
    paths = {"protocol": ROOT / "docs/EXPERIMENTAL_PROTOCOL.md",
             "checkpoints": PHASE9 / "phase12_checkpoints.json",
             "deployment": PHASE9 / "deployment_manifest.json",
             "policy": CAL / "calibration_policy.json", "calibration_metrics": CAL / "metrics.json",
             "preprocessing": ROOT / "reports/phase2b/selected_preprocessing.json",
             "loss": ROOT / "reports/phase5b1/selected_loss.json",
             "dataset_marker": (ROOT / MANIFEST).with_name("phase1_checksums.json")}
    refs, manifest, policy, cal = (read(paths[k]) for k in ("checkpoints", "deployment", "policy", "calibration_metrics"))
    hashes = {k: sha256(path) for k, path in paths.items()}
    if (data.checksums != refs["dataset_checksums"] or data.checksums != manifest["dataset_checksums"]
            or any(manifest[f"{k}_sha256"] != hashes[k] for k in ("protocol", "preprocessing", "loss"))
            or policy["deployment_manifest_sha256"] != hashes["deployment"]
            or any(policy[k] != manifest[k] for k in ("weights_sha256", "checkpoint_sha256", "seed"))
            or policy["class_order"] != list(CLASS_NAMES)):
        raise ValueError("Frozen evaluation artifacts disagree")
    weights = PHASE9 / manifest["weights_file"]
    if sha256(weights) != manifest["weights_sha256"]:
        raise ValueError("Deployment weights changed")
    groups = refs["baseline_and_adapted"]
    checkpoints = {**groups["phase5b3"], **groups["phase7"]}
    expected = {f"{model}-{seed}" for model in MODELS for seed in SEEDS}
    expected |= {f"{model}-{seed}-{fraction}" for model in ("waste_cnn", "mobilenet_v3_large_pretrained")
                 for seed in SEEDS for fraction in ("0", "0.1", "0.25", "0.5")}
    if set(checkpoints) != expected or checkpoints[DEPLOYED]["checkpoint_sha256"] != manifest["checkpoint_sha256"]:
        raise ValueError("Unexpected checkpoint matrix")
    print("Verifying all 39 checkpoint hashes and configurations", flush=True)
    for key, ref in checkpoints.items():
        path = (ROOT / ref["checkpoint"]).resolve()
        if (not path.is_relative_to(ROOT / "experiments") or sha256(path) != ref["checkpoint_sha256"]
                or ref["dataset_checksums"] != data.checksums or ref["classes"] != list(CLASS_NAMES)
                or config_hash(ref["config"]) != ref["config_sha256"]
                or any(ref["config"][k] != manifest["config"][k]
                       for k in ("preprocessing", "preprocessing_settings", "loss"))):
            raise ValueError(f"Invalid frozen checkpoint {key}")
    rows = {domain: split_rows(data.rows, domain) for domain in DOMAINS}
    if any(tuple(map(len, rows[d].values())) != COUNTS[d] for d in DOMAINS):
        raise ValueError("Public test sizes do not match the approved matrix")
    if any(r["split"] in {"test", "unknown_test"} and r["image_id"] in subset
           for r in data.rows for subset in data.subsets.values()):
        raise ValueError("Adaptation/test overlap")
    policies = {key: {code: {field: row[field] for field in ("temperature", "threshold")}
                      for code, row in cal[model].items()} for key, model in POLICY_MODELS.items()}
    if any(set(rows) != {"C0", "C1", "C2"} or rows["C0"]["temperature"] != 1 for rows in policies.values()):
        raise ValueError("Incomplete frozen calibration policies")
    if any(policies["deployment"][policy["configuration"]][k] != policy[k] for k in ("temperature", "threshold")):
        raise ValueError("Deployment policy does not match accepted calibration results")
    matrix = {"authorization": AUTHORIZATION, "checkpoints": {k: v["checkpoint_sha256"] for k, v in checkpoints.items()},
              "inputs": hashes, "dataset_checksums": data.checksums, "deployment_weights_sha256": manifest["weights_sha256"],
              "policies": policies, "public_counts": COUNTS, "classes": list(CLASS_NAMES),
              "precision": "FP32", "metrics": "Phase 6 fixed-five-class accuracy, macro/weighted F1, per-class metrics, confusion, NLL, Brier and 15-bin ECE. Phase 10 inclusive rejection and pooled image-micro aggregation.",
              "bootstrap": {"resamples": 2000, "interval": "95% percentile", "seed": 122027,
                            "unit": "Confirmed dependency component or image; common draws across models and seeds."}}
    # JSON roundtrip compares consistently on rerun.
    matrix["public_counts"] = {k: list(v) for k, v in COUNTS.items()}
    freeze_file(OUT / "evaluation_matrix.json", matrix)
    return checkpoints, manifest, weights, rows, matrix


def personal(data):
    path = (ROOT / MANIFEST).with_name("personal_images.csv")
    registration = ROOT / "reports/phase1/personal_registration.json"
    if not path.exists() or not registration.exists():
        return None
    record = read(registration)
    rows = split_rows(csv_rows(verified_bytes(path, record["manifest_sha256"]), MANIFEST_COLUMNS), "personal")
    if len(rows["supported"]) < 100:
        return None
    public = {r["sha256"] for r in data.rows}
    all_rows = rows["supported"] + rows["unknown"]
    if any(r["sha256"] in public for r in all_rows) or len({r["sha256"] for r in all_rows}) != len(all_rows):
        raise ValueError("Personal duplicate or public overlap")
    if {int(r["class_id"]) for r in rows["supported"]} != set(range(5)):
        raise ValueError("Personal supported labels do not cover the frozen classes")
    freeze_file(OUT / "personal_matrix.json", {"manifest_sha256": record["manifest_sha256"],
                                               "registration_sha256": sha256(registration),
                                               "authorization": AUTHORIZATION})
    return rows


def bytes_for(row):
    path = (ROOT / row["relative_path"]).resolve()
    if not path.is_relative_to(ROOT / "data/raw" / row["dataset"]):
        raise ValueError("Test image path escapes its dataset")
    return verified_bytes(path, row["sha256"])


def prepare(rows, config):
    transform = Preprocess(config["preprocessing_settings"], tuple(config["preprocessing"]), training=False)
    with torch.inference_mode():
        return {(domain, kind): torch.stack([transform(decode(bytes_for(row))) for row in items])
                for domain, sets in rows.items() for kind, items in sets.items() if items}


def run_predictions(checkpoints, manifest, weights, rows, matrix):
    destination = OUT / ("personal_predictions" if "personal" in rows else "predictions")
    destination.mkdir(exist_ok=True)
    pending = {key: ref for key, ref in {**checkpoints, "deployment": None}.items()
               if not (destination / f"{key}.json").exists()}
    if not pending:
        return destination
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    images = prepare(rows, manifest["config"])
    for key, ref in pending.items():
        print(f"Final inference: {key}", flush=True)
        if ref is None:
            model = load_deployment(weights, manifest)
        else:
            payload = torch.load(io.BytesIO(verified_bytes(ROOT / ref["checkpoint"], ref["checkpoint_sha256"])),
                                 map_location="cpu", weights_only=True)
            if payload["config_hash"] != ref["config_sha256"] or payload["config"] != ref["config"]:
                raise ValueError(f"Checkpoint payload mismatch: {key}")
            model = restore_model(payload["model"])
        model = model.to(device).float().eval()
        output = defaultdict(dict)
        with torch.inference_mode():
            for (domain, kind), batch in images.items():
                if kind == "unknown" and key not in POLICY_MODELS:
                    continue
                logits = torch.cat([model(part.to(device)).cpu() for part in batch.split(16)]).numpy()
                if logits.shape != (len(batch), 5) or not np.isfinite(logits).all():
                    raise ValueError("Invalid final evaluation logits")
                output[domain][kind] = [
                    {"image_id": r["image_id"], "label": int(r["class_id"]) if kind == "supported" else None,
                     "category": r["source_label"], "kind": r["label_kind"], "prediction": int(z.argmax()),
                     "logits": z.tolist()} for r, z in zip(rows[domain][kind], logits, strict=True)]
        dump_json(destination / f"{key}.json", {"matrix_sha256": config_hash(matrix),
                 "checkpoint_sha256": ref["checkpoint_sha256"] if ref else manifest["weights_sha256"],
                 "device": str(device), "domains": output})
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authorize-final-test", action="store_true", required=True)
    parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with _locked(OUT / "runner.lock"):
        data = FrozenData()
        checkpoints, manifest, weights, rows, matrix = preflight(data)
        torch.set_num_threads(4)
        configure_fp32()
        personal_rows = personal(data)
        if not personal_rows:
            print("Personal dataset unavailable or below registration minimum; public evaluation proceeds.", flush=True)
        public = run_predictions(checkpoints, manifest, weights, rows, matrix)
        from .phase12_report import complete
        complete(data, rows, matrix, public, manifest)
        if personal_rows:
            personal_matrix = {**matrix, "personal": read(OUT / "personal_matrix.json")}
            destination = run_predictions(checkpoints, manifest, weights, {"personal": personal_rows}, personal_matrix)
            complete(data, {"personal": personal_rows}, personal_matrix, destination, manifest)


if __name__ == "__main__":
    main()
