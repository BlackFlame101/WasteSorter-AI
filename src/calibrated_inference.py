"""Reusable Phase 10 inference contract over frozen local deployment artifacts."""
from io import BytesIO
from time import perf_counter

from PIL import Image, ImageOps
import torch

from .calibration import probabilities
from .gradcam import gradcam, overlay, unletterbox
from .manifest_dataset import CLASS_NAMES
from .phase6 import read
from .phase9 import load_deployment
from .preprocessing import Preprocess
from .acquire_datasets import sha256


def configure_fp32():
    # Reproduce the calibrated CUDA kernels even in a new inference process.
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def decode(contents):
    with Image.open(BytesIO(contents)) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


class Inference:
    def __init__(self, model, device, transform, policy):
        self.model = model.to(device).eval()
        self.device = device
        self.transform = transform
        self.policy = policy

    @classmethod
    def from_local(cls, manifest_path, policy_path, device="cpu"):
        manifest, policy = read(manifest_path), read(policy_path)
        if (policy["deployment_manifest_sha256"] != sha256(manifest_path)
                or policy["weights_sha256"] != manifest["weights_sha256"]
                or policy["class_order"] != list(CLASS_NAMES)):
            raise ValueError("Calibration policy does not match the deployment model")
        configure_fp32()
        model = load_deployment(manifest_path.parent / manifest["weights_file"], manifest)
        config = manifest["config"]
        return cls(model, torch.device(device),
                   Preprocess(config["preprocessing_settings"], tuple(config["preprocessing"]), training=False),
                   policy)

    def tensor(self, image):
        return self.transform(image).unsqueeze(0).to(self.device)

    def logits(self, batch):
        with torch.inference_mode():
            return self.model(batch).float().cpu().numpy()[0]

    def classify(self, contents, *, explain=False, target=None):
        started = perf_counter()
        return self.classify_image(decode(contents), explain=explain, target=target, started=started)

    def classify_image(self, image, *, explain=False, target=None, started=None):
        """Classify a decoded, EXIF-oriented RGB image, with synchronized host timings."""
        started = perf_counter() if started is None else started
        batch = self.tensor(image)
        prepared = perf_counter()
        logits = self.logits(batch)
        predicted = perf_counter()
        raw = probabilities(logits)
        calibrated = probabilities(logits, self.policy["temperature"]) if "temperature" in self.policy else None
        index = int(raw.argmax())
        confidence = float((raw if calibrated is None else calibrated)[index])
        threshold = self.policy.get("threshold")
        result = {"class_index": index, "predicted_class": CLASS_NAMES[index], "logits": logits.tolist(),
                  "raw_probabilities": raw.tolist(),
                  "calibrated_probabilities": calibrated.tolist() if calibrated is not None else None,
                  "confidence": confidence, "accepted": confidence >= threshold if threshold is not None else None,
                  "metadata": self.policy}
        classified = perf_counter()
        result["timing_ms"] = {"preprocessing": (prepared - started) * 1000,
                               "inference": (predicted - prepared) * 1000,
                               "end_to_end": (classified - started) * 1000}
        if explain:
            heatmap, explanation = gradcam(self.model, batch, target)
            heat = unletterbox(heatmap, image.size).clip(0, 1)
            result["gradcam"] = {**explanation, "overlay": overlay(image, heatmap, explanation["status"]),
                                 "heatmap": Image.fromarray((heat * 255).round().astype("uint8")),
                                 "latency_ms": (perf_counter() - classified) * 1000}
        return result
