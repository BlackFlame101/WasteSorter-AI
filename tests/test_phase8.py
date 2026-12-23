import math
from io import BytesIO
from pathlib import Path
import tempfile
import unittest

from PIL import Image
import torch

from src.benchmarking import METRICS, configure_threads, cpu_memory, prepare, repetition, summarize, timed
from src.init_project import ROOT
from src.manifest_dataset import FrozenData
from src.phase8 import encoded_images, input_manifest, load_model
from src.phase8_report import pareto
from src.preprocessing import Preprocess, load_settings


class BenchmarkTests(unittest.TestCase):
    def test_clock_and_synchronization_bracket_the_operation(self):
        sequence = []
        ticks = iter([1_000_000, 4_500_000])

        def clock():
            sequence.append("clock")
            return next(ticks)

        result, elapsed = timed(lambda: sequence.append("operation") or 42,
                                synchronize=lambda: sequence.append("sync"), clock=clock)
        self.assertEqual(result, 42)
        self.assertEqual(elapsed, 3.5)
        self.assertEqual(sequence, ["sync", "clock", "operation", "sync", "clock"])

    def test_warmup_excluded_and_percentiles(self):
        measurement = repetition([100, 200], [1, 2, 3, 4],
                                 lambda value: dict.fromkeys(METRICS, value),
                                 lambda: {"rss": 100})
        for stage in METRICS:
            self.assertEqual(measurement["samples_ms"][stage], [1, 2, 3, 4])
            result = measurement["summary"][stage]
            self.assertEqual(result["median_ms"], 2.5)
            self.assertAlmostEqual(result["p95_ms"], 3.85)
            self.assertAlmostEqual(result["sample_sd_ms"], math.sqrt(5 / 3))
            self.assertEqual(result["sequential_images_per_second"], 400)
        with self.assertRaises(ValueError):
            summarize([0, 3])

    def test_batch_one_and_deterministic_p2_evaluation(self):
        data = BytesIO()
        Image.new("RGB", (42, 65), (123, 20, 25)).save(data, format="PNG")
        transform = Preprocess(load_settings(), ("P1", "P2"), training=False)
        first = prepare(data.getvalue(), transform)
        along = torch.random.get_rng_state()
        transform.seed(100)
        second = prepare(data.getvalue(), transform)
        self.assertEqual(first.shape, (1, 3, 224, 224))
        self.assertEqual(first.dtype, torch.float32)
        self.assertTrue(torch.equal(first, second))
        self.assertTrue(torch.equal(along, torch.random.get_rng_state()))
        with self.assertRaises(ValueError):
            prepare(data.getvalue(), lambda _: torch.zeros((2, 3, 224, 224)))

    def test_thread_configuration_and_memory(self):
        original = torch.get_num_threads()
        try:
            configure_threads(1)
            self.assertEqual(torch.get_num_threads(), 1)
            configure_threads(4)
            self.assertEqual(torch.get_num_threads(), 4)
            with self.assertRaises(ValueError):
                configure_threads(0)
        finally:
            configure_threads(original)
        counters = cpu_memory()
        self.assertGreater(counters["working_set_bytes"], 0)
        self.assertGreaterEqual(counters["process_peak_working_set_bytes"], counters["working_set_bytes"])

    def test_checkpoint_hash_checked_before_deserializing(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "local") as directory:
            path = Path(directory) / "checkpoint.pt"
            path.write_bytes(b"wrong contents")
            with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                load_model(path, {"checkpoint_sha256": "0" * 64}, {})

    def test_frozen_and_balanced_validation_manifest(self):
        frozen = FrozenData()
        first = input_manifest(frozen)
        self.assertEqual(first, input_manifest(frozen))
        self.assertEqual(len(first["warmup"]), 50)
        self.assertEqual(len(first["measured"]), 300)
        ids = [image_id for _, image_id in (*first["warmup"], *first["measured"])]
        self.assertEqual(len(set(ids)), 350)
        rows = {row["image_id"]: row for row in frozen.rows}
        self.assertTrue(all(rows[key]["split"] == "validation" and
                            rows[key]["label_kind"] == "supported" for key in ids))
        self.assertTrue(encoded_images(frozen, first["measured"][:1])[0])

    def test_blocks_final_and_unknown_test(self):
        for split in ("test", "unknown_test", "unknown_validation", "train", "adaptation"):
            with self.assertRaises(PermissionError):
                encoded_images(None, [], split=split)
        frozen = FrozenData()
        final_id = next(row["image_id"] for row in frozen.rows
                        if row["dataset"] == "trashnet" and row["split"] == "test")
        with self.assertRaises(PermissionError):
            encoded_images(frozen, [("trashnet", final_id)])

    def test_pareto_requires_at_least_one_strict_improvement(self):
        self.assertEqual(pareto({"a": (1, -2), "tied": (1, -2), "c": (2, -1), "d": (3, -3)}),
                         ["a", "tied", "d"])


if __name__ == "__main__":
    unittest.main()
