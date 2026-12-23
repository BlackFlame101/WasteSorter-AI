import math
from io import BytesIO
from threading import Event
from time import monotonic, sleep
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from app.camera import Camera
from app.dashboard import dashboard
from app.services import MAX_BYTES, artifact_identity, load_engine, selected_key, upload_image
from src.calibration import probabilities
from src.phase6 import read
from src.phase10 import OUT, image_bytes, validation_sets
from src.manifest_dataset import FrozenData


class Phase11Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.key = selected_key()
        cls.engine = load_engine(cls.key, "cpu")
        frozen = FrozenData()
        valid = validation_sets(frozen, "validation")["realwaste"]
        records = {item["image_id"]: item for item in
                   read(OUT / "deployment_validation_logits.json")["realwaste"]["supported"]}
        policy = cls.engine.inference.policy
        cls.row = min(valid, key=lambda row: abs(probabilities(
            records[row["image_id"]]["logits"], policy["temperature"]).max() - policy["threshold"]))
        cls.contents = image_bytes(frozen, cls.row)
        cls.reference = records[cls.row["image_id"]]

    def test_offline_frozen_loading_and_threshold_boundary(self):
        self.assertTrue(artifact_identity(self.key)[-1] == self.engine.inference.policy["weights_sha256"])
        for device in (["cpu", "cuda:0"] if torch.cuda.is_available() else ["cpu"]):
            engine = self.engine if device == "cpu" else load_engine(self.key, device)
            _, result = engine.upload(self.contents)
            expected = probabilities(self.reference["logits"], result["metadata"]["temperature"])
            self.assertEqual(result["class_index"], int(expected.argmax()))
            np.testing.assert_allclose(result["calibrated_probabilities"], expected, atol=1e-5, rtol=1e-5)
            self.assertEqual(result["accepted"], bool(expected.max() >= result["metadata"]["threshold"]))
            with patch("src.calibrated_inference.probabilities", return_value=expected):
                with patch.dict(engine.inference.policy, {"threshold": float(expected.max())}):
                    self.assertTrue(engine.upload(self.contents)[1]["accepted"])
                with patch.dict(engine.inference.policy, {"threshold": float(np.nextafter(expected.max(), 1.))}):
                    self.assertFalse(engine.upload(self.contents)[1]["accepted"])

    def test_upload_formats_and_size(self):
        for format_ in ("JPEG", "PNG"):
            stream = BytesIO()
            Image.new("RGB", (23, 19), "white").save(stream, format_)
            self.assertEqual(upload_image(stream.getvalue()).size, (23, 19))
        for value in (b"no image", b"", bytes(MAX_BYTES + 1)):
            with self.assertRaises(ValueError):
                upload_image(value)

    def test_comparison_is_uncalibrated_and_latency_is_measured(self):
        model = load_engine("waste_cnn", "cpu")
        image, result = model.upload(self.contents, explain=True, target=1)
        self.assertIsNone(result["calibrated_probabilities"])
        self.assertIsNone(result["accepted"])
        self.assertEqual(result["metadata"]["configuration"], "Uncalibrated")
        self.assertTrue(math.isclose(sum(result["raw_probabilities"]), 1))
        self.assertGreater(result["timing_ms"]["inference"], 0)
        self.assertGreater(result["timing_ms"]["application"], result["timing_ms"]["end_to_end"])
        self.assertEqual(result["gradcam"]["heatmap"].size, image.size)
        self.assertEqual(result["gradcam"]["overlay"].size, image.size)
        self.assertEqual(result["gradcam"]["target_class_index"], 1)

    def test_read_only_dashboard_matches_accepted_results(self):
        data = dashboard()
        self.assertEqual(len(data["catalog"]), 13)
        self.assertEqual(len(data["benchmark"]), 13)
        self.assertEqual(len(data["adaptation"]), 20)
        self.assertEqual(len(data["original"]), 10)
        self.assertAlmostEqual(data["pooled"]["unknown_rejection"], .2468, places=4)
        self.assertAlmostEqual(data["deployment"]["seed_42_validation_metrics"]["realwaste"]["macro_f1"], .8093, places=4)
        splits = {(row["Dataset"], row["Split"]): row["Images"] for row in data["splits"]}
        self.assertEqual(splits["realwaste", "validation"], 618)
        self.assertEqual(splits["trashnet", "validation"], 359)

    def test_missing_checkpoint_fails(self):
        from pathlib import Path
        with patch("app.services.DEPLOYMENT", Path("missing-deployment-fixture.json")):
            with self.assertRaises(FileNotFoundError):
                load_engine(self.key, "cpu")

    def test_camera_bounded_frames_release_and_lease_expiry(self):
        released = Event()

        class Capture:
            def __init__(self, index): pass
            def isOpened(self): return True
            def set(self, key, value): return True
            def read(self):
                sleep(.002)
                return True, np.zeros((12, 20, 3), dtype=np.uint8)
            def release(self): released.set()

        class Engine:
            def classify(self, image):
                return {"class_index": 0, "raw_probabilities": [1, 0, 0, 0, 0],
                        "calibrated_probabilities": None}

        for expiry in (False, True):
            released.clear()
            camera = Camera(0, Engine(), Capture, lease_seconds=.25)
            camera.start()
            limit = monotonic() + 2
            packet = None
            while monotonic() < limit:
                packet, error, _ = camera.poll()
                if packet and packet["sequence"] >= 3:
                    break
                sleep(.01)
            self.assertIsNone(error)
            self.assertIsNotNone(packet)
            self.assertGreaterEqual(packet["sequence"], 3)
            self.assertEqual(packet["frame"].shape, (12, 20, 3))
            self.assertEqual(packet["stability"], 1.)
            if expiry:
                self.assertTrue(released.wait(2))
            self.assertTrue(camera.stop())
            self.assertTrue(released.is_set())


if __name__ == "__main__":
    unittest.main()
