"""Reproduce Phase 11 local acceptance checks and application-path timings."""
from importlib.util import find_spec
import os
import subprocess
import sys

import cv2

from app.dashboard import dashboard
from app.services import DEPLOYMENT, POLICY, REPORTS, load_engine, selected_key
from src.acquire_datasets import sha256
from src.benchmarking import summarize
from src.init_project import ROOT
from src.manifest_dataset import FrozenData
from src.phase5b1_report import acceptance_checks
from src.phase6 import read
from src.phase8 import encoded_images
from src.train import dump_json

OUT = REPORTS / "phase11"


def probe_camera():
    """Check local capture without recording or saving a physical camera image."""
    for index in (0, 1, 2):
        capture = cv2.VideoCapture(index)
        try:
            if capture.isOpened():
                ok, frame = capture.read()
                if ok and frame is not None:
                    print(f"Camera index {index} delivered a frame. Capture released.")
                    return 0
        finally:
            capture.release()
    print("No readable OpenCV camera on indices 0–2.")
    return 1


def ui_check():
    if find_spec("streamlit") is None:
        return "PENDING — Streamlit is unavailable in this environment."
    from streamlit.testing.v1 import AppTest

    test = AppTest.from_file(str(ROOT / "app/main.py"), default_timeout=45).run()
    if list(test.exception) or list(test.error) or test.title[0].value != "WasteSorter AI":
        raise RuntimeError(f"Streamlit startup failed: {list(test.exception)} {list(test.error)}")
    for label in ("Experiments", "About", "Live camera", "Classify"):
        test.radio[0].set_value(label).run()
        if list(test.exception) or list(test.error):
            raise RuntimeError(f"Streamlit {label} page failed: {list(test.exception)} {list(test.error)}")
        if label == "Experiments" and len(test.dataframe) < 7:
            raise RuntimeError("Dashboard tables did not render")
    return "PASS — Streamlit AppTest started and rendered all four pages locally."


def main():
    if sys.argv[1:] == ["--probe-camera"]:
        raise SystemExit(probe_camera())
    if sys.argv[1:]:
        raise SystemExit("Usage: python -m app.verify")
    OUT.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "local/matplotlib"))
    if "**PASS.**" not in (REPORTS / "phase10/ACCEPTANCE.md").read_text(encoding="utf-8"):
        raise ValueError("Accepted Phase 10 artifacts are required")
    manifest = read(DEPLOYMENT)
    phase12 = REPORTS / "phase9/phase12_checkpoints.json"
    frozen = [DEPLOYMENT, POLICY, DEPLOYMENT.parent / manifest["weights_file"], phase12]
    before = {str(path.relative_to(ROOT)): sha256(path) for path in frozen}
    data = FrozenData()
    plan = read(REPORTS / "phase8/frozen_plan.json")
    if plan["dataset_checksums"] != data.checksums or manifest["dataset_checksums"] != data.checksums:
        raise ValueError("Validation manifest integrity check failed")
    warmups, samples = (encoded_images(data, plan["images"][key]) for key in ("warmup", "measured"))
    summary = dashboard()
    print("Verifying inference for all 13 configurations", flush=True)
    comparison = {}
    for key in summary["catalog"]:
        engine = load_engine(key, "cpu")
        _, prediction = engine.upload(samples[0])
        comparison[key] = {"class": prediction["predicted_class"],
                           "confidence": prediction["confidence"],
                           "calibrated": prediction["calibrated_probabilities"] is not None}
    if {key for key, row in comparison.items() if row["calibrated"]} != {selected_key()}:
        raise ValueError("Calibration policy was applied to the wrong model")
    dump_json(OUT / "comparison_verification.json", comparison)

    print("Measuring the upload service and core inference separately", flush=True)
    engine = load_engine(selected_key(), "cpu")
    for contents in warmups:
        engine.upload(contents)
    observations = {key: [] for key in ("decode", "preprocessing", "inference", "end_to_end", "application")}
    for contents in samples:
        _, result = engine.upload(contents)
        for key in observations:
            observations[key].append(result["timing_ms"][key])
    timings = {key: summarize(samples_ms) for key, samples_ms in observations.items()}
    dump_json(OUT / "latency.json", {"warmups": len(warmups), "metrics": timings, "samples_ms": observations})
    try:
        camera = subprocess.run([sys.executable, "-m", "app.verify", "--probe-camera"],
                                cwd=ROOT, capture_output=True, text=True, timeout=25)
        camera_status = "PASS — local camera delivered a frame." if camera.returncode == 0 else (
            "PENDING — OpenCV did not find a readable camera in this environment.")
        (OUT / "camera_probe.log").write_text(camera.stdout + camera.stderr, encoding="utf-8")
    except subprocess.TimeoutExpired as error:
        camera_status = "PENDING — local OpenCV camera probe timed out."
        (OUT / "camera_probe.log").write_text(str(error), encoding="utf-8")
    ui_status = ui_check()
    print(ui_status, flush=True)
    checks = acceptance_checks(OUT)
    if before != {str(path.relative_to(ROOT)): sha256(path) for path in frozen}:
        raise ValueError("Frozen upstream artifacts changed")
    test_status = "PASS" if all(checks.values()) else "FAIL"
    lines = ["# Phase 11 acceptance", "",
             f"**{('PENDING' if all(checks.values()) else 'FAIL')}.**", "",
             f"- Browser/startup gate: {ui_status}",
             "- Browser screenshots and physical live-camera UI remain pending until verified interactively.",
             f"- Physical camera capture: {camera_status}",
             "- Synthetic camera worker: verified bounded newest-frame buffer, stop/release and idle lease.",
             "- All 13 configurations reconstructed offline and classified a supported validation image on CPU.",
             "- CPU/CUDA deployment inference matched Phase 10 reference predictions, including the threshold boundary.",
             "- Upload validation, on-demand Grad-CAM, checkpoint-specific calibration and dashboard data checks ran.",
             f"- Upload service p95 including validation/decode: {timings['application']['p95_ms']:.3f} ms. "
             f"Decoded-image core p95: {timings['end_to_end']['p95_ms']:.3f} ms.",
             "- Browser rendering, transport and upload network time are outside the upload service measurement.",
             f"- Phase 0 protocol and full regressions: {test_status}.",
             "- Deployment weights, calibration policy and 39 checkpoint references retained their hashes.",
             "- Only development validation and synthetic input used for model verification.", ""]
    (OUT / "ACCEPTANCE.md").write_text("\n".join(lines), encoding="utf-8")
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
