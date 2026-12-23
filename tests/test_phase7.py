import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from src.adaptation_data import AdaptationBatchSampler, Exposure, batches
from src.init_project import ROOT
from src.phase2b import run_or_recover
from src.train import config_hash


class AdaptationTests(unittest.TestCase):
    def test_mixed_batches_and_deterministic_exhaustion(self):
        config = {"seed": 42, "batch_size": 8, "adaptation": {"updates_per_epoch": 2},
                  "schedule": [{"epochs": 3}]}
        mixed = AdaptationBatchSampler(12, 12, config)
        same = AdaptationBatchSampler(12, 12, config)
        self.assertEqual(mixed.plan, same.plan)
        for batch in mixed.plan:
            self.assertEqual(len(batch), 8)
            self.assertEqual(sum(index >= 12 for index in batch), 4)
        target = [index for batch in mixed.plan for index in batch if index >= 12]
        self.assertEqual(set(target[:12]), set(range(12, 24)))
        self.assertEqual(set(target[12:24]), set(range(12, 24)))
        mixed.set_epoch(2)
        self.assertEqual(list(mixed), same.plan[2:4])

    def test_source_control_matches_number_and_batch_size(self):
        options = {"batch_size": 32, "steps": 75, "seed": 123}
        mixed = list(batches(1668, 154, **options))
        control = list(batches(1668, 0, **options))
        self.assertEqual(len(mixed), len(control))
        self.assertTrue(all(len(batch) == 32 and max(batch) < 1668 for batch in control))
        source = [index for batch in control for index in batch]
        for step, batch in enumerate(mixed):
            self.assertCountEqual([index for index in batch if index < 1668],
                                  source[step * 16:(step + 1) * 16])
        self.assertEqual(len(set(index for batch in mixed for index in batch if index >= 1668)), 154)

    def test_exposures_require_the_actual_planned_batch(self):
        from types import SimpleNamespace

        rows = [{"image_id": name, "class_id": "0", "dataset": domain, "split": split}
                for name, domain, split in (("a", "trashnet", "train"), ("b", "realwaste", "adaptation"))]
        exposure = Exposure(SimpleNamespace(batch_sampler=[[0, 1]], dataset=SimpleNamespace(rows=rows)))
        metadata = {key: [row[key] for row in rows] for key in rows[0]}
        exposure.observe(1, metadata, 2)
        self.assertEqual(exposure.summary()["images"], {"a": 1, "b": 1})
        self.assertEqual(exposure.summary()["amp_replayed_images"], {"a": 2, "b": 2})
        with self.assertRaises(ValueError):
            exposure.observe(1, {**metadata, "split": ["train", "validation"]}, 0)

    def test_resume_finds_last_checkpoint_after_second_interruption(self):
        config = {"adaptation": {"fraction": "0.1"}}
        with tempfile.TemporaryDirectory(dir=ROOT / "local") as directory:
            root = Path(directory)
            ledger = root / "ledger.jsonl"
            checkpoint = root / "experiments/phase7/first/latest.pt"
            checkpoint.parent.mkdir(parents=True)
            checkpoint.touch()
            events = [{"run_id": attempt, "status": status, "config_hash": config_hash(config)}
                      for attempt in ("first", "second") for status in ("started", "interrupted")]
            ledger.write_text("\n".join(json.dumps(event) for event in events))
            with patch("src.phase2b.ROOT", root), patch("src.phase2b.LEDGER", ledger), \
                    patch("src.phase2b.execute") as execute:
                run_or_recover(config)
                execute.assert_called_once_with(config, resume_path=checkpoint)

    def test_debug_settings_cannot_override_training_split(self):
        from src.adaptation_data import adaptation_inputs

        config = {"category": "debugging", "validation": {"trashnet": {}, "realwaste": {}},
                  "train": {"domain": "trashnet", "split": "test"},
                  "adaptation": {"fraction": "0.5", "updates_per_epoch": 1,
                                 "parent_path": "source.pt", "parent_sha256": "hash"}}
        with self.assertRaisesRegex(ValueError, "protocol"):
            adaptation_inputs(config, None, torch.device("cpu"))


if __name__ == "__main__":
    unittest.main()
