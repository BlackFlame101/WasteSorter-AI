"""Phase 2B protocol regressions without accessing any images."""

import unittest

from src.phase2b import VARIANTS, best, pipeline
from src.train import selection_score


class Phase2BTests(unittest.TestCase):
    def test_equal_weight_monitor_and_single_domain_compatibility(self):
        val = {"trashnet": {"macro_f1": 0.8, "samples": 359},
               "realwaste": {"macro_f1": 0.4, "samples": 618}}
        self.assertAlmostEqual(selection_score(val, "mean_macro_f1"), 0.6)
        self.assertEqual(selection_score(val, "trashnet"), 0.8)

    def test_tie_prefers_earlier_variant(self):
        scores = {name: {"best_score": 0.5} for name in VARIANTS}
        self.assertEqual(best(scores, VARIANTS), "P0")

    def test_dependency_order_and_clahe_on_strongest_parent(self):
        scores = {"P0": {"best_score": 0.5, "lineage": ["P0"]},
                  "P1": {"best_score": 0.6, "lineage": ["P1"]}}
        for name, score in (("P2", 0.55), ("P3", 0.65), ("P4", 0.64)):
            scores[name] = {"best_score": score, "lineage": pipeline(name, scores)}
        self.assertEqual(scores["P4"]["lineage"], ["P1", "P2", "P3", "P4"])
        self.assertEqual(pipeline("P5", scores), ["P1", "P2", "P3", "P5"])
