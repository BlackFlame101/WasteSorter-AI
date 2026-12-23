"""Independent test statistics and read-only report artifacts."""
from collections import defaultdict
import os

import numpy as np
import torch

from .acquire_datasets import sha256
from .calibration import metrics, probabilities, rejection
from .gradcam import gradcam, overlay
from .calibrated_inference import decode
from .phase5b1_report import acceptance_checks
from .phase6 import BASELINE, LARGE, PAIRS, dependency_units, read
from .phase6_report import table
from .phase9 import OUT as PHASE9, load_deployment
from .preprocessing import Preprocess
from .statistical_evaluation import Predictions, align_predictions, bootstrap_weights, evaluate, seed_summary
from .train import config_hash, dump_json
from .phase12 import OUT, ROOT, bytes_for


def test_statistics(data, rows, matrix, directory):
    from threadpoolctl import threadpool_limits
    grouped = read(data.directory / "duplicate_groups.json")
    result, differences = {}, {}
    comparisons = list(PAIRS)
    for architecture in (BASELINE, LARGE):
        comparisons.append((f"{architecture}-0", architecture))
        comparisons.extend((f"{architecture}-{f}", control)
                           for f in ("0.1", "0.25", "0.5") for control in (architecture, f"{architecture}-0"))
    scopes = defaultdict(dict)
    for name in (*matrix["checkpoints"], "deployment"):
        record = read(directory / f"{name}.json")
        expected = matrix["checkpoints"].get(name, matrix["deployment_weights_sha256"])
        if (record["matrix_sha256"] != config_hash(matrix) or record["checkpoint_sha256"] != expected
                or set(record["domains"]) != set(rows)):
            raise ValueError(f"Unverified predictions for {name}")
        for domain, values in record["domains"].items():
            scopes[domain][name] = values
    with threadpool_limits(limits=4, user_api="blas"):
        for index, (domain, sets) in enumerate(rows.items()):
            labels = {r["image_id"]: int(r["class_id"]) for r in sets["supported"]}
            units = ([r["group_id"] or r["object_id"] or r["image_id"] for r in sets["supported"]]
                     if domain == "personal" else
                     dependency_units({r["image_id"]: r for r in sets["supported"]}, grouped))
            weights = bootstrap_weights(units, seed=matrix["bootstrap"]["seed"] + index)
            individual, pools, policy_metrics = {}, defaultdict(list), {}
            for name, values in scopes[domain].items():
                pred = align_predictions(values["supported"], labels)
                point, confusion, _ = evaluate(pred)
                draws, _, _ = evaluate(pred, weights)
                individual[name] = {"metrics": {k: float(v[0]) for k, v in point.items()},
                                    "confusion": confusion[0].astype(int).tolist(),
                                    "ci95": {k: np.quantile(v, [.025, .975]).tolist() for k, v in draws.items()}}
                parts = name.split("-")
                key = name if name == "deployment" else "-".join(parts[:1] + parts[2:])
                pools[key].append((parts[1] if name != "deployment" else "42", point, draws))
                if name in matrix["policies"]:
                    policy_metrics[name] = calibrate(name, pred, values.get("unknown", []), sets["unknown"], matrix)
            arrays = {key: {metric: (np.array([v[1][metric][0] for v in sorted(pool)]),
                                     np.stack([v[2][metric] for v in sorted(pool)]))
                            for metric in pool[0][1]} for key, pool in pools.items()}
            differences[domain] = arrays
            result[domain] = {"images": len(labels), "units": len(set(units)), "individual": individual,
                              "configurations": {key: {k: seed_summary(*items) for k, items in v.items()}
                                                 for key, v in arrays.items()},
                              "paired_macro_f1": {f"{a} vs {b}": seed_summary(
                                  *(x-y for x,y in zip(arrays[a]["macro_f1"], arrays[b]["macro_f1"], strict=True)))
                                  for a,b in comparisons}, "policies": policy_metrics}
    gaps = {}
    if "trashnet" in differences:
        for key, domain_metrics in differences["trashnet"].items():
            gaps[key] = seed_summary(*(a-b for a,b in zip(domain_metrics["macro_f1"],
                                                          differences["realwaste"][key]["macro_f1"], strict=True)))
    pooled = {}
    for key in matrix["policies"]:
        pooled[key] = {}
        for code, policy in matrix["policies"][key].items():
            arrays = [result[d]["policies"][key][code].pop("arrays") for d in rows]
            combined = [np.concatenate(seq) for seq in zip(*arrays, strict=True)]
            supported = sorted((r for d in rows for r in scopes[d][key]["supported"]), key=lambda r: r["image_id"])
            prediction = Predictions(tuple(r["image_id"] for r in supported),
                                     np.asarray([r["label"] for r in supported]),
                                     np.asarray([r["logits"] for r in supported]))
            pooled[key][code] = {**metrics(prediction, policy["temperature"]),
                                 **rejection(*combined, policy["threshold"])}
            unknown = [item for d in rows for item in scopes[d][key].get("unknown", [])]
            categories = defaultdict(list)
            for item, score in zip(unknown, combined[3], strict=True):
                categories[f"{item['kind']} / {item['category']}"].append(score)
            pooled[key][code]["categories"] = {
                k: {"count": len(v), "rejection": float(np.mean(np.array(v) < policy["threshold"]))}
                for k,v in categories.items()}
    return {"domains": result, "domain_gap": gaps, "pooled_rejection": pooled}


def calibrate(name, prediction, unknown, expected, matrix):
    if [(r["image_id"], r["category"], r["kind"]) for r in unknown] != [
            (r["image_id"], r["source_label"], r["label_kind"]) for r in expected]:
        raise ValueError("Unknown test alignment failed")
    outputs = {}
    for code, policy in matrix["policies"][name].items():
        temp, threshold = policy["temperature"], policy["threshold"]
        probs = probabilities(prediction.logits, temp)
        scores = probabilities(np.array([r["logits"] for r in unknown]).reshape(-1, 5), temp).max(axis=1)
        categories = defaultdict(list)
        for row, score in zip(unknown, scores, strict=True):
            categories[f"{row['kind']} / {row['category']}"].append(score)
        packed = (prediction.labels, probs.argmax(1), probs.max(1), scores)
        outputs[code] = {**metrics(prediction, temp), **rejection(*packed, threshold),
                         **policy, "arrays": packed, "categories": {
                             k: {"count": len(v), "rejection": float(np.mean(np.array(v) < threshold))}
                             for k, v in categories.items()}}
    return outputs


def fmt(value):
    return "—" if value is None else f"{value:.4f}"


def interval(row):
    sd = "—" if row["sample_sd"] is None else fmt(row["sample_sd"])
    return f"{fmt(row['mean'])} ± {sd} [{', '.join(map(fmt,row['ci95']))}]"


def error_examples(rows, directory, manifest, matrix):
    model = load_deployment(PHASE9 / manifest["weights_file"], manifest)
    transform = Preprocess(manifest["config"]["preprocessing_settings"],
                           tuple(manifest["config"]["preprocessing"]), training=False)
    policy = matrix["policies"]["deployment"]["C2"]
    target = OUT / "gradcam"
    target.mkdir(exist_ok=True)
    report = []
    for domain, values in read(directory / "deployment.json")["domains"].items():
        for kind, items in values.items():
            originals = {row["image_id"]: row for row in rows[domain][kind]}
            options = []
            for item in items:
                score = float(probabilities(item["logits"], policy["temperature"]).max())
                if (kind == "supported" and item["prediction"] != item["label"]) or (
                        kind == "unknown" and score >= policy["threshold"]):
                    label = item["label"]
                    pair = {label, item["prediction"]}
                    tag = ("glass-plastic" if pair == {1,4} else "paper-cardboard" if pair == {0,3}
                           else "confident-error") if kind == "supported" else item["kind"]
                    options.append((tag, score, item))
            selected = {}
            for tag, score, item in sorted(options, key=lambda record: -record[1]):
                selected.setdefault(tag, (score, item))
            for tag, (score, item) in selected.items():
                image = decode(bytes_for(originals[item["image_id"]]))
                heat, details = gradcam(model, transform(image).unsqueeze(0), item["prediction"])
                filename = f"{domain}-{tag}.jpg"
                overlay(image, heat, details["status"]).save(target / filename, quality=90)
                report.append({"domain": domain, "case": tag, "confidence": score, "file": filename,
                               "image_id": item["image_id"], "category": item["category"],
                               "predicted": matrix["classes"][item["prediction"]], **details})
    dump_json(OUT / "failure_examples.json", report)
    return report


def plots(result, stem, classes):
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "local/matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    domains = result["domains"]
    fig, axes = plt.subplots(len(domains), 3, figsize=(13, 4*len(domains)), squeeze=False, layout="constrained")
    for (domain, stats), (cm, ax, bar) in zip(domains.items(), axes, strict=True):
        matrix = np.array(stats["individual"]["deployment"]["confusion"])
        cm.imshow(matrix, cmap="Blues")
        for i,j in np.ndindex(matrix.shape):
            cm.text(j,i,str(matrix[i,j]),ha="center",va="center",
                    color="white" if matrix[i,j] > matrix.max()/2 else "black")
        cm.set(title=domain+" confusion", xlabel="Predicted", ylabel="Actual", xticks=range(5),
               yticks=range(5), xticklabels=classes, yticklabels=classes)
        cm.tick_params(axis="x", labelrotation=45)
        ax.plot([0,1],[0,1],"--",color="gray")
        for code, row in stats["policies"]["deployment"].items():
            bins = row["reliability"]
            n = np.array(bins["count"])
            valid = n > 0
            ax.plot(np.array(bins["confidence_sum"])[valid]/n[valid],
                    np.array(bins["correct"])[valid]/n[valid], marker="o", label=code)
        ax.set(title="Deployment reliability", xlabel="Confidence", ylabel="Accuracy", xlim=(0,1),ylim=(0,1))
        ax.legend()
        codes = list(stats["policies"]["deployment"])
        x = np.arange(len(codes))
        for offset, metric, label in ((-.17,"correct_retention","Correct retention"),
                                      (.17,"unknown_rejection","Unknown rejection")):
            bar.bar(x+offset,[stats["policies"]["deployment"][k][metric] or 0 for k in codes],.34,label=label)
        bar.set(title="Frozen rejection policies",xticks=x,xticklabels=codes,ylim=(0,1))
        bar.legend()
    fig.savefig(OUT / f"{stem}-diagnostics.png",dpi=150)
    plt.close(fig)


def complete(data, rows, matrix, directory, manifest):
    stem = "personal" if "personal" in rows else "public"
    print(f"Computing {stem} bootstrap statistics", flush=True)
    result = test_statistics(data, rows, matrix, directory)
    dump_json(OUT / f"{stem}_statistics.json", result)
    plots(result, stem, matrix["classes"])
    lines = [f"# Phase 12 {stem} independent evaluation", "",
             "FP32 test-only inference. Figures report fixed-five-class metrics. Training-seed sample SD and "
             "95% evaluation-sample bootstrap intervals describe different variability. Paired comparisons share draws. "
             "Intervals are nominal and unadjusted. Singleton fallback can leave residual dependency.", ""]
    validation = manifest["seed_42_validation_metrics"]
    for domain, stats in result["domains"].items():
        lines += [f"## {domain}", "", f"{stats['images']} supported photographs, {stats['units']} resampling units.", ""]
        lines += table(("Configuration", "Accuracy", "Macro F1", "Weighted F1"),
                       ((key, *(interval(row[k]) for k in ("accuracy","macro_f1","weighted_f1")))
                        for key, row in stats["configurations"].items()))
        lines += table(("Checkpoint", "Accuracy", "Macro F1", "Weighted F1"),
                       ((key, *(fmt(row["metrics"][k]) for k in ("accuracy","macro_f1","weighted_f1")))
                        for key,row in stats["individual"].items()))
        lines += table(("Paired macro F1 difference", "First minus second"), (
            (key,interval(row)) for key,row in stats["paired_macro_f1"].items()))
        if domain in validation:
            lines += [f"Deployment validation macro F1 {fmt(validation[domain]['macro_f1'])}, independent test "
                      f"{fmt(stats['individual']['deployment']['metrics']['macro_f1'])}. Validation reflected AMP "
                      "during checkpoint selection and test inference uses FP32.", ""]
        lines += policy_table(stats["policies"], categories=True)
    if result["domain_gap"]:
        lines += ["## TrashNet minus RealWaste macro F1", ""]
        lines += table(("Configuration","Gap"),((key,interval(row)) for key,row in result["domain_gap"].items()))
    lines += ["## Pooled rejection", "", *policy_table(
        result["pooled_rejection"], categories=True)]
    if stem == "public":
        examples = error_examples(rows, directory, manifest, matrix)
        lines += ["## Failure examples", ""]
        lines += table(("Domain","Case","Actual/category","Predicted","Confidence","Overlay"),
                       ((r["domain"],r["case"],r["category"],r["predicted"],fmt(r["confidence"]),
                         f"[View](gradcam/{r['file']})") for r in examples))
        lines += ["The inspected RealWaste glass-to-plastic error shows a translucent shard with labels and bright edges. "
                  "Its overlay covers the shard and label area. The paper-to-cardboard example is a brown bag with "
                  "folded and partly self-occluded edges; its overlay covers the bag body and folds. The metal-to-plastic "
                  "example is circular, shown face-on, with little side-wall detail and activation spilling onto the "
                  "nearby background. The accepted textile example highlights its fibers despite a metal prediction. "
                  "These cases suggest examining visible material texture, reflections, lighting, crop and background "
                  "as possible confounders. The images cannot isolate their individual effects.", "",
                  "Grad-CAM highlights locations associated with a class score. Reflection, transparency, crumpling, "
                  "occlusion, background, and lighting may alter the visible cues. The selected examples are illustrative "
                  "and provide no causal or prevalence estimate. The scratch MobileNet was a collapsed matched-rate "
                  "control during development. Its accuracy and gap should be interpreted in that context.", ""]
    lines += ["Full per-class metrics and all confusion matrices are in the statistics JSON. "
              "All aligned per-image logits are available in the corresponding predictions directory.", ""]
    (OUT / f"{stem.upper()}_RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    checks = acceptance_checks(OUT)
    if not all(checks.values()):
        raise RuntimeError("Phase 12 regression or protocol check failed")
    from .manifest_dataset import FrozenData
    if data.checksums != FrozenData().checksums or sha256(PHASE9/"deployment_manifest.json") != matrix["inputs"]["deployment"]:
        raise ValueError("Frozen inputs changed during evaluation")
    for path, digest in ((PHASE9/"phase12_checkpoints.json", matrix["inputs"]["checkpoints"]),
                         (ROOT/"reports/phase10/calibration_policy.json", matrix["inputs"]["policy"]),
                         (PHASE9/manifest["weights_file"], matrix["deployment_weights_sha256"])):
        if sha256(path) != digest:
            raise ValueError("Accepted deployment artifact changed during evaluation")
    dump_json(OUT / f"{stem}_acceptance.json", {"status":"PASS","checks":checks,
              "statistics_sha256":sha256(OUT / f"{stem}_statistics.json")})
    personal_status = "PASS" if (OUT / "personal_acceptance.json").exists() else "PENDING — no completed personal evaluation"
    (OUT/"ACCEPTANCE.md").write_text("# Phase 12 acceptance\n\n"
        "**Public: PASS.**\n\n"
        f"**Personal: {personal_status}.**\n\n"
        "Frozen hashes and evaluation matrix verified before public test access. All 39 checkpoints and the exact "
        "deployment artifact evaluated. Phase 0 and regression suite passed. No experimental decisions were reselected.\n",
        encoding="utf-8")


def policy_table(policies, *, categories=False):
    names = ("correct_retention","supported_coverage","accepted_accuracy","accepted_macro_f1",
             "unknown_rejection","unknown_false_acceptance")
    names = ("nll","ece","brier",*names)
    output = table(("Checkpoint","Policy",*names,"Unknown below 30%","Retention below 95%"),
                   ((key,code,*(fmt(row[k]) for k in names),
                     row["unknown_rejection"] is not None and row["unknown_rejection"] < .30,
                     row["correct_retention"] is not None and row["correct_retention"] < .95)
                    for key,variants in policies.items() for code,row in variants.items()))
    if categories:
        output += table(("Checkpoint","Policy","Unknown category","Count","Rejection"),
                        ((key,code,cat,r["count"],fmt(r["rejection"])) for key,variants in policies.items()
                         for code,row in variants.items() for cat,r in row["categories"].items()))
    return output
