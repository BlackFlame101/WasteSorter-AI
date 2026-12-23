"""Training metric, recovery, scheduling and split-isolation regressions."""

import random
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from src.init_project import ROOT
from src.manifest_dataset import FrozenData, make_loader
from src.model_factory import build_model
from src.train import config_from, make_inputs, set_stage
from src.training_checkpoint import atomic_write, capture_rng, restore_rng
from src.training_metrics import EpochMetrics, make_loss
from src.verify_phase5a import SyntheticSamples


class Phase5ATests(unittest.TestCase):
    def setUp(self):
        self.config = config_from(ROOT / "configs/training_debug.yaml")
        self.cpu = torch.device("cpu")

    def test_dataset_level_metrics(self):
        metrics = EpochMetrics()
        logits = torch.nn.functional.one_hot(torch.tensor([0, 1, 1]), 5).float()
        metrics.add(torch.tensor([0, 0]), logits[:2], 2.0, 2.0)
        metrics.add(torch.tensor([1]), logits[2:], 5.0, 1.0)
        result = metrics.result()
        self.assertEqual(result["confusion_matrix"][0][:2], [1, 1])
        self.assertEqual(result["confusion_matrix"][1][:2], [0, 1])
        self.assertEqual(result["loss"], 3.0)
        self.assertAlmostEqual(result["accuracy"], 2 / 3)
        self.assertAlmostEqual(result["macro_f1"], 4 / 15)
        self.assertAlmostEqual(result["weighted_f1"], 2 / 3)
        self.assertEqual(result["per_class"]["cardboard"]["recall"], 0.5)
        self.assertEqual(result["per_class"]["glass"]["precision"], 0.5)

    def test_class_weights_and_three_losses(self):
        labels = [0, 0, 1, 2, 3, 4]
        weighted = make_loss("weighted_cross_entropy", labels, self.cpu)
        torch.testing.assert_close(weighted.weight, torch.tensor([0.6, 1.2, 1.2, 1.2, 1.2]))
        logits = torch.tensor([[3., 0., -1., -2., 0.], [2., 1., -1., 0., 1.]])
        targets = torch.tensor([0, 2])
        standard = make_loss("cross_entropy", labels, self.cpu)(logits, targets)
        smoothed = make_loss("label_smoothing", labels, self.cpu, smoothing=0.2)(logits, targets)
        self.assertGreater(weighted(logits, targets).item(), standard.item())
        self.assertNotEqual(smoothed.item(), standard.item())
        with self.assertRaises(ValueError):
            make_loss("weighted_cross_entropy", [0, 1], self.cpu)

    def test_atomic_failure_preserves_prior_checkpoint(self):
        with TemporaryDirectory(dir=ROOT / "local") as directory:
            path = Path(directory) / "latest.pt"
            path.write_bytes(b"completed")
            def fail(stream):
                stream.write(b"partial")
                raise RuntimeError("simulated failure")
            with self.assertRaisesRegex(RuntimeError, "simulated"):
                atomic_write(path, fail)
            self.assertEqual(path.read_bytes(), b"completed")
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_rng_round_trip_includes_loader_and_transform(self):
        dataset = SyntheticSamples(self.config["preprocessing_settings"], training=True)
        loader = make_loader(dataset, batch_size=5)
        loaders = {"train": loader}
        state = capture_rng(loaders, self.cpu)
        def draw():
            return (random.random(), float(np.random.random()), torch.rand(1).item(),
                    torch.rand(1, generator=loader.generator).item(), loader.dataset.transform.rng.random())
        try:
            expected = draw()
            restore_rng(state, loaders, self.cpu)
            self.assertEqual(draw(), expected)
        finally:
            restore_rng(state, loaders, self.cpu)

    def test_stage_and_plateau_monitor(self):
        model = build_model("mobilenet_v3_small_scratch")
        config = {**self.config, "scheduler": {"kind": "plateau", "factor": 0.5, "patience": 0}}
        stage = {"mode": "frozen", "backbone_lr": 1e-4, "classifier_lr": 1e-3}
        optimizer, scheduler = set_stage(model, stage, config)
        self.assertTrue(model.backbone_frozen)
        scheduler.step(0.4)
        scheduler.step(0.4)
        self.assertEqual(optimizer.param_groups[0]["lr"], 0.0005)
        optimizer, _ = set_stage(model, {**stage, "mode": "full"}, config)
        self.assertFalse(model.backbone_frozen)
        self.assertEqual({g["name"]: g["lr"] for g in optimizer.param_groups},
                         {"backbone": 0.0001, "classifier": 0.001})

    def test_validation_isolation_and_debug_selection(self):
        data = FrozenData()
        training, validators = make_inputs(self.config, data, self.cpu)
        self.assertEqual(len(training.dataset), 10)
        self.assertTrue(training.dataset.training_mode)
        self.assertFalse(training.dataset.transform.training)
        self.assertEqual(set(validators), {"trashnet", "realwaste"})
        self.assertTrue(all(len(loader.dataset) == 5 for loader in validators.values()))
        for loader in validators.values():
            self.assertEqual({row["split"] for row in loader.dataset.rows}, {"validation"})
        with self.assertRaises(ValueError):
            make_inputs({**self.config, "validation": {"trashnet": {"split": "test"}}}, data, self.cpu)
        with self.assertRaises(PermissionError):
            data.dataset("trashnet", "test")


if __name__ == "__main__":
    unittest.main()
