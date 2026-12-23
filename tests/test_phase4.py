"""Regression checks for factory, transfer stages, and offline reconstruction."""

import hashlib
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import yaml
from torch import nn
from torchvision import models

from src.init_project import ROOT
from src.manifest_dataset import CLASS_NAMES, FrozenData
from src.model_factory import (
    MODEL_SPECS, WEIGHT_CACHE, TransferModel, _construct, build_model,
    checkpoint_payload, official_weights, optimizer_groups, parameter_counts, restore_model,
)


class Phase4Tests(unittest.TestCase):
    def test_configuration_and_five_class_head(self):
        config = yaml.safe_load((ROOT / "configs/experiments.yaml").read_text())
        self.assertEqual({key: spec.initialization for key, spec in MODEL_SPECS.items()},
                         config["models"]["mandatory"])
        for name, size in (("mobilenet_v3_small_pretrained", 1024),
                           ("mobilenet_v3_large_pretrained", 1280), ("efficientnet_b0_pretrained", 1280),
                           ("mobilenet_v3_small_scratch", 1024)):
            with self.subTest(model=name):
                architecture = _construct(name, dropout=None, cache=WEIGHT_CACHE,
                                          download=False, use_imagenet=False)
                self.assertIsInstance(architecture, TransferModel)
                self.assertEqual(architecture.class_names, CLASS_NAMES)
                self.assertIsInstance(architecture.classifier[-1], nn.Linear)
                self.assertEqual((architecture.classifier[-1].in_features,
                                  architecture.classifier[-1].out_features), (size, 5))
        baseline = build_model("waste_cnn")
        self.assertEqual(parameter_counts(baseline)["total"], 390181)
        with self.assertRaises(ValueError):
            build_model("shufflenet_v2_pretrained")

    def test_missing_pretraining_never_silently_falls_back(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "local") as directory:
            with self.assertRaises(FileNotFoundError):
                build_model("mobilenet_v3_small_pretrained", cache=Path(directory))

    def test_hash_validation_of_weight_cache(self):
        content = b"fixture"
        digest = hashlib.sha256(content).hexdigest()
        name = "fixture-" + digest[:8] + ".pth"
        source = SimpleNamespace(url="https://example.invalid/" + name)
        with tempfile.TemporaryDirectory(dir=ROOT / "local") as directory:
            cache = Path(directory)
            path = cache / name
            path.write_bytes(content)
            self.assertEqual(official_weights(source, cache, download=False), (path, digest))
            path.write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                official_weights(source, cache, download=False)

    def test_weight_ingestion_and_small_architecture_match(self):
        # A synthetic state dict isolates factory behavior from network and provenance tests.
        source = models.mobilenet_v3_small(weights=None)
        with torch.no_grad():
            source.features[0][0].weight.fill_(0.125)
        with tempfile.TemporaryDirectory(dir=ROOT / "local") as directory:
            path = Path(directory) / "fixture.pt"
            torch.save(source.state_dict(), path)
            with patch("src.model_factory.official_weights", return_value=(path, "synthetic")):
                adapted = build_model("mobilenet_v3_small_pretrained")
        scratch = build_model("mobilenet_v3_small_scratch")
        self.assertEqual(repr(scratch.network), repr(adapted.network))
        self.assertEqual(parameter_counts(scratch), parameter_counts(adapted))
        self.assertTrue(torch.equal(adapted.network.features[0][0].weight, source.features[0][0].weight))
        self.assertFalse(torch.equal(scratch.network.features[0][0].weight, source.features[0][0].weight))
        self.assertEqual(adapted.model_metadata["weight_sha256"], "synthetic")
        self.assertIsNone(scratch.model_metadata["weight_id"])

    def test_frozen_stage_modes_and_optimizer_groups(self):
        model = build_model("mobilenet_v3_small_scratch", dropout=0.2)
        bn = next(layer for layer in model.network.features.modules() if isinstance(layer, nn.BatchNorm2d))
        model.set_backbone_trainable(False)
        model.eval().train()
        self.assertFalse(bn.training)
        self.assertTrue(model.classifier.training)
        self.assertEqual(model.classifier[-2].p, 0.2)
        groups = optimizer_groups(model, backbone_lr=0.0001, classifier_lr=0.001)
        self.assertEqual([(group["name"], group["lr"]) for group in groups], [("classifier", 0.001)])
        model.set_backbone_trainable(True)
        self.assertTrue(bn.training)
        groups = optimizer_groups(model, backbone_lr=0.0001, classifier_lr=0.001)
        self.assertEqual([(group["name"], group["lr"]) for group in groups],
                         [("backbone", 0.0001), ("classifier", 0.001)])
        ids = [id(p) for g in groups for p in g["params"]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(set(ids), {id(p) for p in model.parameters()})

    def test_offline_checkpoint_and_cpu_cuda(self):
        model = _construct("mobilenet_v3_small_pretrained", dropout=0.1, cache=WEIGHT_CACHE,
                           download=False, use_imagenet=False)
        model.set_backbone_trainable(False)
        model.eval()
        with patch("src.model_factory.official_weights", side_effect=AssertionError("Unexpected download")):
            restored = restore_model(checkpoint_payload(model)).eval()
        self.assertTrue(restored.backbone_frozen)
        self.assertEqual(restored.classifier[-2].p, 0.1)
        for device in (("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)):
            with torch.inference_mode():
                inputs = torch.zeros(1, 3, 128, 128, device=device)
                expected = model.to(device)(inputs)
                actual = restored.to(device)(inputs)
                self.assertEqual(actual.shape, (1, 5))
                self.assertTrue(torch.isfinite(actual).all())
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_frozen_manifest_and_final_test_gate(self):
        data = FrozenData()
        self.assertEqual(data.classes, CLASS_NAMES)
        for domain in ("trashnet", "realwaste", "personal"):
            with self.assertRaises(PermissionError):
                data.dataset(domain, "test")


if __name__ == "__main__":
    unittest.main()
