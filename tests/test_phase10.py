import unittest

import numpy as np
import torch

from src.calibration import fit_temperature, metrics, probabilities, rejection, threshold_for
from src.gradcam import gradcam, normalize_heatmap, target_layer, unletterbox
from src.model_factory import build_model
from src.phase10 import image_bytes, validation_sets
from src.statistical_evaluation import Predictions


class CalibrationTests(unittest.TestCase):
    def test_temperature_and_metric_invariance(self):
        logits = np.array([[5, 2, 0, 0, 0], [5, 2, 0, 0, 0], [0, 4, 1, 0, 0.]])
        labels = np.array([0, 1, 1])
        for invalid in (0, -1, float("nan")):
            with self.assertRaises(ValueError):
                probabilities(logits, invalid)
        fitted = fit_temperature(logits, labels)
        self.assertGreater(fitted, 0)
        scores = probabilities(logits, fitted)
        np.testing.assert_allclose(scores.sum(axis=1), [1, 1, 1])
        np.testing.assert_array_equal(scores.argmax(1), logits.argmax(1))
        predictions = Predictions(("0", "1", "2"), labels, logits)
        base, after = metrics(predictions, 1), metrics(predictions, fitted)
        self.assertEqual(base["accuracy"], after["accuracy"])
        self.assertEqual(base["macro_f1"], after["macro_f1"])
        self.assertLessEqual(after["nll"], base["nll"])

    def test_threshold_retains_ceiling_including_ties(self):
        scores = np.linspace(.5, .98, 20)
        scores[0] = scores[1]
        threshold = threshold_for(scores)
        self.assertEqual(threshold, threshold_for(scores[::-1]))
        values = rejection(np.zeros(20, dtype=int), np.zeros(20, dtype=int), scores,
                           np.array([threshold, .2]), threshold)
        self.assertEqual(values["correct_retention"], 1.)
        self.assertEqual(values["unknown_rejection"], .5)
        self.assertLess((scores >= np.nextafter(threshold, 1.)).mean(), .95)

    def test_split_guard(self):
        for split in ("test", "unknown_test", "adaptation", "train"):
            with self.assertRaises(PermissionError):
                validation_sets(None, split)
            with self.assertRaises(PermissionError):
                image_bytes(None, {"dataset": "trashnet", "split": split})
        with self.assertRaises(PermissionError):
            image_bytes(None, {"dataset": "personal", "split": "validation"})

    def test_letterbox_mapping_and_bad_values(self):
        heat = torch.zeros(1, 224, 224)
        heat[:, 56:168] = 1
        result = unletterbox(heat, (224, 112))
        self.assertEqual(result.shape, (112, 224))
        np.testing.assert_allclose(result, 1)
        self.assertEqual(normalize_heatmap(torch.zeros(1))[1], "zero")
        self.assertEqual(normalize_heatmap(torch.tensor([float("nan")]))[1], "nonfinite")

    def test_gradcam_cpu_cuda_and_hook_cleanup(self):
        for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            model = build_model("waste_cnn").to(device).eval()
            batch = torch.rand(1, 3, 224, 224, device=device)
            layer, _ = target_layer(model)
            previous = len(layer._forward_hooks)
            heat, details = gradcam(model, batch, 2)
            self.assertEqual(details["target_class_index"], 2)
            self.assertEqual(heat.shape, (1, 28, 28))
            self.assertTrue(torch.isfinite(heat).all())
            self.assertEqual(len(layer._forward_hooks), previous)
            self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))


if __name__ == "__main__":
    unittest.main()
