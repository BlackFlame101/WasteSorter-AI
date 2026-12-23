"""Equal-weight soft vote on aligned validation predictions, no model fitting."""
import json
from pathlib import Path
import numpy as np
from src.statistical_evaluation import Predictions, align_predictions, evaluate

def read(path):
    return json.loads(path.read_text(encoding="utf8"))

def main():
    root = Path(__file__).resolve().parents[1] / "reports"
    selected = read(root/"phase9/deployment_manifest.json")["selected_candidate"]
    exports = {}
    for key, spec in read(root/"phase8/frozen_plan.json")["candidates"].items():
        model, _, fraction = key.partition("-adapt-")
        path = (root/"phase7/predictions"/f"{model}-42-{fraction}.json" if fraction
                else root/"phase5b3"/model/"predictions-42.json")
        record = read(path)
        if record["reference"]["checkpoint_sha256"] != spec["checkpoint_sha256"]:
            raise ValueError(key)
        exports[key] = record["validation"]
    for domain in ("trashnet", "realwaste"):
        labels = {r["image_id"]:r["label"] for r in exports[selected][domain]}
        aligned = {k:align_predictions(v[domain], labels) for k,v in exports.items()}
        base = aligned[selected]
        logits = np.stack([a.logits for a in aligned.values()])
        weights = np.exp(logits-logits.max(axis=2,keepdims=True))
        mean = (weights/weights.sum(axis=2,keepdims=True)).mean(axis=0)
        ensemble = Predictions(base.image_ids, base.labels, np.log(mean))
        for name, prediction in (("Deployment",base),("Equal mean",ensemble)):
            metrics = evaluate(prediction)[0]
            print(domain,len(labels),name,float(metrics["macro_f1"][0]))

if __name__ == "__main__":
    main()
