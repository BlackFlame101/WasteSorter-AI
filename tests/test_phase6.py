import math
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from src.init_project import ROOT
from src.manifest_dataset import FrozenData
from src.phase6 import dependency_units, validation_rows
from src.statistical_evaluation import align_predictions, bootstrap_weights, evaluate, seed_summary


def row(image_id, label, prediction, logits=None):
    return {"image_id": image_id, "label": label, "prediction": prediction,
            "logits": [int(index == prediction) for index in range(5)] if logits is None else logits}


class StatisticalEvaluationTests(unittest.TestCase):
    def test_known_confusion_and_missing_classes(self):
        prediction = align_predictions([row("a", 0, 0), row("b", 0, 1), row("c", 1, 1)],
                                       {"a": 0, "b": 0, "c": 1})
        scores, confusion, _ = evaluate(prediction)
        np.testing.assert_array_equal(confusion[0, :2, :2], [[1, 1], [0, 1]])
        self.assertAlmostEqual(scores["accuracy"][0], 2 / 3)
        self.assertAlmostEqual(scores["macro_f1"][0], 4 / 15)
        self.assertAlmostEqual(scores["weighted_f1"][0], 2 / 3)
        self.assertEqual(scores["cardboard_precision"][0], 1)
        self.assertEqual(scores["cardboard_recall"][0], .5)
        self.assertEqual(scores["metal_f1"][0], 0)
        self.assertEqual(scores["metal_precision"][0], 0)
        self.assertEqual(scores["metal_recall"][0], 0)

    def test_calibration_metrics_and_stable_nll(self):
        rows = [row("a", 0, 0, [0] * 5), row("b", 1, 0, [0] * 5)]
        prediction = align_predictions(rows, {"a": 0, "b": 1})
        scores, _, (counts, confidence, correct) = evaluate(prediction)
        self.assertAlmostEqual(scores["nll"][0], math.log(5))
        self.assertAlmostEqual(scores["brier"][0], .8)
        self.assertAlmostEqual(scores["ece"][0], .3)
        self.assertEqual(counts[0, 3], 2)
        self.assertAlmostEqual(confidence[0, 3], .4)
        self.assertEqual(correct[0, 3], 1)
        extreme = align_predictions([row("a", 1, 0, [1000, -1000, 0, 0, 0])], {"a": 1})
        scores, _, bins = evaluate(extreme)
        self.assertAlmostEqual(scores["nll"][0], 2000)
        self.assertAlmostEqual(scores["ece"][0], 1)
        self.assertAlmostEqual(scores["brier"][0], 2)
        self.assertEqual(bins[0][0, -1], 1)

    def test_reproducibility_and_group_multiplicity(self):
        units = ["group-a", "group-a", "group-b", "image-c"]
        weights = bootstrap_weights(units, resamples=100, seed=17)
        np.testing.assert_array_equal(weights, bootstrap_weights(units, resamples=100, seed=17))
        np.testing.assert_array_equal(weights[:, 0], weights[:, 1])
        np.testing.assert_array_equal(weights[:, [0, 2, 3]].sum(axis=1), 3)
        self.assertFalse(np.array_equal(weights, bootstrap_weights(units, resamples=100, seed=18)))

    def test_paired_image_alignment_and_mismatch_rejection(self):
        rows = [row("b", 1, 4), row("a", 0, 0)]
        first = align_predictions(rows, {"b": 1, "a": 0})
        second = align_predictions(rows[::-1], {"a": 0, "b": 1})
        self.assertEqual(first.image_ids, ("a", "b"))
        weights = bootstrap_weights(first.image_ids, resamples=30)
        np.testing.assert_array_equal(evaluate(first, weights)[0]["macro_f1"],
                                      evaluate(second, weights)[0]["macro_f1"])
        for bad in ([rows[0], rows[0]], [rows[0]], [row("b", 2, 4), rows[1]]):
            with self.assertRaises(ValueError):
                align_predictions(bad, {"a": 0, "b": 1})

    def test_multiseed_averages_metrics_per_draw(self):
        weights = np.array([[1., 1.], [0., 2.]])
        labels = {"a": 0, "b": 1}
        first = align_predictions([row("a", 0, 0), row("b", 1, 1)], labels)
        second = align_predictions([row("a", 0, 0), row("b", 1, 0)], labels)
        point = [evaluate(item)[0]["macro_f1"][0] for item in (first, second)]
        draws = [evaluate(item, weights)[0]["macro_f1"] for item in (first, second)]
        summary = seed_summary(point, draws)
        self.assertAlmostEqual(summary["mean"], 4 / 15)
        self.assertAlmostEqual(summary["sample_sd"], (2 / 5 - 2 / 15) / math.sqrt(2))
        np.testing.assert_allclose(draws, [[2 / 5, 1 / 5], [2 / 15, 0]])
        np.testing.assert_allclose(summary["ci95"], [5 / 48, .2625])
        with self.assertRaises(ValueError):
            seed_summary(point, [draws[0]])

    def test_precautionary_grouping_is_secondary(self):
        rows = {key: {"group_id": "a"} for key in ("a", "b", "c")}
        rows["d"] = {"group_id": ""}
        groups = [{"group_id": "a", "image_ids": ["a", "b", "c"], "exclusion": "",
                   "identity_components": [["a", "b"], ["c"]]}]
        self.assertEqual(dependency_units(rows, groups),
                         ["component:a", "component:a", "component:c", "image:d"])
        self.assertEqual(dependency_units(rows, groups, precautionary=True),
                         ["split:a", "split:a", "split:a", "image:d"])

    def test_frozen_dataset_and_tampering(self):
        frozen = FrozenData()
        self.assertEqual(len(validation_rows(frozen, "trashnet")), 359)
        self.assertEqual(len(validation_rows(frozen, "realwaste")), 618)
        with tempfile.TemporaryDirectory(dir=ROOT / "local") as directory:
            root = Path(directory)
            shutil.copytree(frozen.directory, root / "data/manifests")
            (root / "configs").mkdir()
            shutil.copy(ROOT / "configs/dataset.yaml", root / "configs")
            manifest = root / "data/manifests/duplicate_groups.json"
            FrozenData(root)
            manifest.write_bytes(manifest.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                FrozenData(root)

    def test_final_test_and_other_splits_are_blocked_before_lookup(self):
        for split in ("test", "unknown_test", "train", "adaptation", "unknown_validation"):
            with self.assertRaises(PermissionError):
                validation_rows(None, "trashnet", split)
        with self.assertRaises(ValueError):
            validation_rows(None, "personal")
        with patch("sys.argv", ["phase6", "--allow-final-test"]), patch("src.phase6.load_inputs") as load:
            from src.phase6 import main
            with self.assertRaises(SystemExit):
                main()
            load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
