"""Exercise the frozen development data without opening final-test images."""

import shutil
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import RandomSampler, SequentialSampler

from src.init_project import ROOT
from src.manifest_dataset import CLASS_NAMES, FrozenData, make_loader
from src.preprocessing import Preprocess, load_settings, resize_image, resolve_pipeline


class Phase2ATests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = FrozenData()
        cls.settings = load_settings()
        cls.lineage = ("P1", "P2", "P3", "P4", "P5")

    def test_mapping_and_frozen_split_isolation(self):
        self.assertEqual(self.data.classes, CLASS_NAMES)
        train = self.data.dataset("trashnet", "train")
        validation = self.data.dataset("trashnet", "validation")
        self.assertEqual((len(train), len(validation)), (1668, 359))
        self.assertEqual({row["source_label"] for row in train.rows}, set(CLASS_NAMES))
        for field in ("image_id", "sha256", "group_id"):
            keys = {row[field] for row in train.rows if row[field]}
            self.assertFalse(keys & {row[field] for row in validation.rows if row[field]})

    def test_frozen_checksum_verification(self):
        for artifact in ("images.csv", "splits.csv", "adaptation_subsets.json"):
            with self.subTest(artifact=artifact), tempfile.TemporaryDirectory(dir=ROOT / "local") as temporary:
                root = Path(temporary)
                shutil.copytree(ROOT / "data/manifests", root / "data/manifests")
                path = root / "data/manifests" / artifact
                with path.open("ab") as stream:
                    stream.write(b"x")
                with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                    FrozenData(root)

    def test_adaptation_subset_isolation(self):
        selected = []
        for fraction, count in (("0.1", 154), ("0.25", 386), ("0.5", 772)):
            dataset = self.data.dataset("realwaste", "adaptation", fraction=fraction)
            selected.append({row["image_id"] for row in dataset.rows})
            self.assertEqual(len(dataset), count)
        pool = self.data.dataset("realwaste", "adaptation")
        validation = self.data.dataset("realwaste", "validation")
        self.assertTrue(selected[0] < selected[1] < selected[2] < {r["image_id"] for r in pool.rows})
        self.assertFalse(selected[2] & {r["image_id"] for r in validation.rows})
        with self.assertRaises(ValueError):
            self.data.dataset("realwaste", "validation", fraction="0.1")

    def test_tensor_shape_dtype_and_finite_values(self):
        sample = self.data.dataset("trashnet", "train")[0]
        self.assertEqual(sample["image"].shape, (3, 224, 224))
        self.assertEqual(sample["image"].dtype, torch.float32)
        self.assertTrue(torch.isfinite(sample["image"]).all())
        self.assertIsInstance(sample["label"], int)

    def test_letterbox_aspect_ratio(self):
        image = Image.new("RGB", (512, 384), "white")
        output = resize_image(image, 224, "letterbox", (0, 0, 0))
        self.assertEqual(output.getbbox(), (0, 28, 224, 196))
        direct = resize_image(image, 224, "direct", (0, 0, 0))
        self.assertEqual(direct.getbbox(), (0, 0, 224, 224))

    def test_lineage_requires_explicit_base(self):
        for base in ("P0", "P1"):
            self.assertEqual(resolve_pipeline(self.settings, (base, *self.lineage[1:]))[1],
                             {"geometry", "color", "erasing", "clahe"})
        with self.assertRaises(ValueError):
            resolve_pipeline(self.settings, ("P1", "P3"))

    def test_deterministic_validation_and_training_only_augmentation(self):
        data = self.data.dataset("trashnet", "validation", lineage=self.lineage)
        baseline = self.data.dataset("trashnet", "validation", lineage=("P1", "P5"))
        first = data[0]["image"]
        data.transform.seed(125)
        self.assertTrue(torch.equal(first, data[0]["image"]))
        self.assertTrue(torch.equal(first, baseline[0]["image"]))
        with self.assertRaises(ValueError):
            self.data.dataset("trashnet", "validation", training=True)

    def test_seeded_augmentation_and_shuffle(self):
        dataset = self.data.dataset("trashnet", "train", training=True, lineage=self.lineage)
        first = make_loader(dataset, batch_size=4, seed=123)
        second = make_loader(dataset, batch_size=4, seed=123)
        other = make_loader(dataset, batch_size=4, seed=2027)
        self.assertIsInstance(first.sampler, RandomSampler)
        a, b, c = (next(iter(loader)) for loader in (first, second, other))
        self.assertEqual(a["metadata"]["image_id"], b["metadata"]["image_id"])
        self.assertTrue(torch.equal(a["image"], b["image"]))
        self.assertNotEqual(a["metadata"]["image_id"], c["metadata"]["image_id"])
        image = dataset.open_rgb(0)
        augmentation = Preprocess(self.settings, self.lineage, training=True)
        augmentation.seed(123)
        first_image = augmentation(image)
        augmentation.seed(2027)
        self.assertFalse(torch.equal(first_image, augmentation(image)))

    def test_windows_spawn_iteration_and_seed(self):
        dataset = self.data.dataset("trashnet", "train", training=True, lineage=self.lineage)
        def first_batch():
            loader = make_loader(dataset, batch_size=2, workers=1, seed=42)
            return next(iter(loader))
        a, b = first_batch(), first_batch()
        self.assertEqual(a["metadata"]["image_id"], b["metadata"]["image_id"])
        self.assertTrue(torch.equal(a["image"], b["image"]))

    def test_final_access_protection_and_unknown_separation(self):
        for domain, split, kind in (("trashnet", "test", "supported"),
                                    ("realwaste", "unknown_test", "unsupported"),
                                    ("personal", "test", "supported")):
            with self.assertRaises(PermissionError):
                self.data.dataset(domain, split, label_kind=kind)
        unsupported = self.data.dataset("realwaste", "unknown_validation", label_kind="unsupported")
        ambiguous = self.data.dataset("realwaste", "unknown_validation", label_kind="ambiguous")
        self.assertEqual(len(unsupported) + len(ambiguous), 498)
        for dataset, kind in ((unsupported, "unsupported"), (ambiguous, "ambiguous")):
            loader = make_loader(dataset, batch_size=2)
            self.assertIsInstance(loader.sampler, SequentialSampler)
            batch = next(iter(loader))
            self.assertNotIn("label", batch)
            self.assertEqual(set(batch["metadata"]["label_kind"]), {kind})
        with self.assertRaises(ValueError):
            self.data.dataset("realwaste", "unknown_validation")

    def test_missing_image_is_reported(self):
        dataset = self.data.dataset("trashnet", "train")
        row = dataset.rows[0]
        row["relative_path"] = "data/raw/trashnet/does-not-exist.jpg"
        with self.assertRaisesRegex(RuntimeError, row["image_id"]):
            dataset[0]


if __name__ == "__main__":
    unittest.main()
