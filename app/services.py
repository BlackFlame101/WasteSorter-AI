"""Verified local model loading and validated application inputs."""
from io import BytesIO
from threading import Lock
from time import perf_counter
import warnings

from PIL import Image, ImageOps, UnidentifiedImageError
import torch

from src.acquire_datasets import sha256
from src.benchmarking import configure_threads
from src.calibrated_inference import Inference
from src.init_project import ROOT
from src.phase6 import read
from src.phase8 import load_model
from src.preprocessing import Preprocess

REPORTS = ROOT / "reports"
DEPLOYMENT = REPORTS / "phase9" / "deployment_manifest.json"
POLICY = REPORTS / "phase10" / "calibration_policy.json"
CPU_THREADS = 4
MAX_BYTES = 10 * 1024**2
MAX_PIXELS = 12_000_000
EXPLAINABLE = {"waste_cnn", "mobilenet_v3_large_pretrained"}


def upload_image(contents):
    if not 0 < len(contents) <= MAX_BYTES:
        raise ValueError("Upload a JPG or PNG image up to 10 MiB.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(contents)) as image:
                if image.format not in {"JPEG", "PNG"} or image.width * image.height > MAX_PIXELS:
                    raise ValueError("Use a JPG or PNG with at most 12 megapixels.")
                return ImageOps.exif_transpose(image).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, Image.DecompressionBombWarning) as error:
        raise ValueError("This file is not a readable JPG or PNG.") from error


def catalog():
    verified = read(REPORTS / "phase9/selection_candidates.json")["candidates"]
    benchmark = read(REPORTS / "phase8/summary.json")["candidates"]
    return {key: {**value, "label": benchmark[key]["label"]} for key, value in verified.items()}


def selected_key():
    return read(DEPLOYMENT)["selected_candidate"]


class Engine:
    def __init__(self, inference, architecture):
        self.inference = inference
        self.explainable = architecture in EXPLAINABLE
        self.lock = Lock()

    def prepare_worker(self):
        # Apply the intra-op budget in the thread that actually runs inference.
        configure_threads(1)

    def classify(self, image, *, explain=False, target=None):
        if explain and not self.explainable:
            raise ValueError("Grad-CAM is available for WasteCNN and MobileNetV3-Large.")
        with self.lock:
            return self.inference.classify_image(image, explain=explain, target=target)

    def upload(self, contents, **kwargs):
        started = perf_counter()
        image = upload_image(contents)
        decoded = perf_counter()
        result = self.classify(image, **kwargs)
        result["timing_ms"]["decode"] = (decoded - started) * 1000
        result["timing_ms"]["application"] = (perf_counter() - started) * 1000
        return image, result


def load_engine(identifier, device):
    if device not in {"cpu", "cuda:0"} or device == "cuda:0" and not torch.cuda.is_available():
        raise ValueError("The requested inference device is unavailable.")
    configure_threads(CPU_THREADS)
    manifest = read(DEPLOYMENT)
    if identifier == manifest["selected_candidate"]:
        instance = Inference.from_local(DEPLOYMENT, POLICY, device)
        return Engine(instance, manifest["model_identifier"])
    plan = read(REPORTS / "phase8/frozen_plan.json")
    candidate = plan["candidates"][identifier]
    path = (ROOT / candidate["checkpoint"]).resolve()
    if not path.is_relative_to(ROOT / "experiments"):
        raise ValueError("Comparison checkpoint is outside the experiment directory.")
    model = load_model(path, candidate, plan)
    policy = {"candidate": identifier, "model": candidate["model"], "seed": candidate["seed"],
              "checkpoint_sha256": candidate["checkpoint_sha256"], "configuration": "Uncalibrated"}
    # Phase 10 published one deployment policy. Exploratory fits are not deployment policies.
    transform = Preprocess(plan["preprocessing"], tuple(plan["lineage"]), training=False)
    return Engine(Inference(model, torch.device(device), transform, policy), candidate["model"])


def artifact_identity(identifier):
    if identifier == selected_key():
        manifest = read(DEPLOYMENT)
        return tuple(sha256(path) for path in (DEPLOYMENT, POLICY, DEPLOYMENT.parent / manifest["weights_file"]))
    plan_path = REPORTS / "phase8/frozen_plan.json"
    checkpoint = ROOT / read(plan_path)["candidates"][identifier]["checkpoint"]
    return sha256(plan_path), sha256(checkpoint)
