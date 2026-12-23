"""Regression tests for comparable loss diagnostics."""

import math
import unittest

import torch

from src.phase5b1_report import probability_metrics


class Phase5B1Tests(unittest.TestCase):
    def test_uniform_probabilities(self):
        logits = torch.zeros(5, 5, dtype=torch.float64)
        result = probability_metrics(logits, torch.arange(5))
        self.assertAlmostEqual(result["nll"], math.log(5))
        self.assertEqual(result["nll"], result["unweighted_cross_entropy"])
        self.assertAlmostEqual(result["brier"], 0.8)
        self.assertAlmostEqual(result["ece"], 0.0)

    def test_confident_predictions_use_the_last_bin(self):
        logits = torch.tensor([[100.0, -100.0], [100.0, -100.0]], dtype=torch.float64)
        result = probability_metrics(logits, torch.tensor([0, 1]))
        self.assertAlmostEqual(result["ece"], 0.5)
        self.assertAlmostEqual(result["nll"], 100.0)
        self.assertAlmostEqual(result["brier"], 1.0)
