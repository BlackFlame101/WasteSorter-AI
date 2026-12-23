"""Phase 1 regression tests using generated images and temporary workspaces."""

import io
import json
import random
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import yaml
from PIL import Image

from src.acquire_datasets import SOURCES, acquire, extract
from src.dataset_audit import classify, discover, group_rows, near_duplicates
from src.dataset_splits import adaptation_subsets, assign_splits, validate
from src.init_project import ROOT, initialize
from src.phase1 import audit_public, register_personal, review_candidates


class DatasetTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(dir=ROOT / "local")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        initialize(self.root)
        shutil.copytree(ROOT / "configs", self.root / "configs")
        self.config = yaml.safe_load((self.root / "configs/dataset.yaml").read_text())

    def image_bytes(self, seed, png_level=6):
        rng = random.Random(seed)
        image = Image.frombytes("RGB", (32, 32), rng.randbytes(32 * 32 * 3))
        data = io.BytesIO()
        image.save(data, format="PNG", compress_level=png_level)
        return data.getvalue()

    def put(self, name, data):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def test_mapping(self):
        for class_id, label in enumerate(self.config["classes"]):
            self.assertEqual(classify(self.config, "trashnet", label), (class_id, "supported"))
        self.assertEqual(classify(self.config, "realwaste", "Textile Trash"), ("", "unsupported"))
        self.assertEqual(classify(self.config, "realwaste", "Miscellaneous Trash"), ("", "ambiguous"))
        self.assertEqual(classify(self.config, "trashnet", "trash"), ("", "ambiguous"))
        self.assertEqual(classify(self.config, "realwaste", "unmapped"), ("", ""))

    def test_integrity_and_exact_cross_dataset_exclusion(self):
        image = self.image_bytes(1)
        self.put("data/raw/trashnet/plastic/a.png", image)
        self.put("data/raw/trashnet/plastic/b.png", image)
        self.put("data/raw/trashnet/paper/fault.png", b"damaged")
        self.put("data/raw/realwaste/Plastic/c.png", image)
        first, _ = discover(self.root, "trashnet", self.config)
        second, _ = discover(self.root, "realwaste", self.config)
        corrupt = next(row for row in first if row["status"] == "corrupt")
        self.assertEqual(len(corrupt["sha256"]), 64)
        group_rows(first + second, [])
        self.assertEqual({row["status"] for row in second}, {"excluded"})
        self.assertEqual({row["width"] for row in first if row["status"] == "excluded"}, {32})

    def test_near_duplicate_requires_manual_decision(self):
        self.put("data/raw/trashnet/plastic/one.png", self.image_bytes(1, 0))
        self.put("data/raw/trashnet/plastic/two.png", self.image_bytes(1, 9))
        rows, _ = discover(self.root, "trashnet", self.config)
        pairs = near_duplicates(rows)
        self.assertEqual(len(pairs), 1)
        confirmed, pending = review_candidates(pairs, self.root / "missing.csv")
        self.assertEqual((confirmed, pending), ([], 1))
        group_rows(rows, pairs)
        assign_splits(rows, self.config)
        self.assertEqual(len({(r["split"], r["group_id"]) for r in rows}), 1)
        validate(rows, self.config, {})
        rows[1]["split"] = "test" if rows[0]["split"] != "test" else "train"
        with self.assertRaisesRegex(ValueError, "leakage"):
            validate(rows, self.config, {})

    def test_precautionary_links_keep_split_together_without_merging_identity(self):
        for index in range(3):
            self.put(f"data/raw/trashnet/paper/{index}.png", self.image_bytes(index))
        rows, _ = discover(self.root, "trashnet", self.config)
        first, second, third = [row["image_id"] for row in rows]
        grouping = group_rows(
            rows,
            [{"first_id": first, "second_id": second}],
            [{"first_id": second, "second_id": third}],
        )
        assign_splits(rows, self.config)
        validate(rows, self.config, {})
        self.assertEqual(len({row["split"] for row in rows}), 1)
        self.assertEqual(len({row["group_id"] for row in rows}), 1)
        self.assertEqual({row["object_id"] for row in rows}, {""})
        self.assertEqual(
            {frozenset(component) for component in grouping[0]["identity_components"]},
            {frozenset((first, second)), frozenset((third,))},
        )

    def test_personal_test_only_and_actual_object_id(self):
        for filename, seed in (("plastic_obj001_01.png", 8), ("plastic_obj001_02.png", 9),
                               ("unknown.png", 10)):
            self.put(f"data/raw/personal/plastic/{filename}", self.image_bytes(seed))
        self.put("data/raw/personal/unsupported/food/food_obj002_01.png", self.image_bytes(11))
        rows, _ = discover(self.root, "personal", self.config)
        group_rows(rows, [])
        assign_splits(rows, self.config)
        validate(rows, self.config, {})
        self.assertEqual({r["split"] for r in rows}, {"test", "unknown_test"})
        self.assertEqual(len({r["group_id"] for r in rows if "obj001" in r["relative_path"]}), 1)
        self.assertFalse(next(r for r in rows if "unknown.png" in r["relative_path"])["object_id"])

    def test_archive_path_traversal(self):
        archive = self.root / "test.zip"
        with ZipFile(archive, "w") as file:
            file.writestr("../escaped.txt", "bad")
        with self.assertRaisesRegex(ValueError, "Unsafe archive"):
            extract(archive, self.root / "unpacked")
        self.assertFalse((self.root / "escaped.txt").exists())

    def test_freeze_is_deterministic_and_guards_edits(self):
        expected = {domain: {label: 12 for label in source["expected"]}
                    for domain, source in SOURCES.items()}
        changed = {domain: {**source, "expected": expected[domain]}
                   for domain, source in SOURCES.items()}
        with patch.dict(SOURCES, changed):
            index = 100
            for domain, source in SOURCES.items():
                path = self.root / "data/archives" / source["archive"]
                path.parent.mkdir(exist_ok=True)
                with ZipFile(path, "w") as archive:
                    for label in source["expected"]:
                        for number in range(12):
                            index += 1
                            archive.writestr(f"dataset/{label}/{number}.png", self.image_bytes(index))
                acquire(domain, self.root, offline=True)
                acquire(domain, self.root, offline=True)

            audit_public(self.root, self.config, freeze=True)
            frozen_dir = self.root / "data/manifests"
            snapshot = {path.name: path.read_bytes() for path in frozen_dir.iterdir()}
            audit_public(self.root, self.config, freeze=True)
            self.assertEqual(snapshot, {path.name: path.read_bytes() for path in frozen_dir.iterdir()})
            subsets = json.loads(snapshot["adaptation_subsets.json"])
            small, mid, large = (set(subsets[key]) for key in ("0.1", "0.25", "0.5"))
            self.assertTrue(small and small <= mid <= large)
            rows, _ = discover(self.root, "realwaste", self.config)
            assign_splits(rows, self.config)
            self.assertEqual(subsets, adaptation_subsets(rows, 42, [0.1, 0.25, 0.5]))

            public_file = next((self.root / "data/raw/trashnet").rglob("*.png"))
            self.put("data/raw/personal/plastic/plastic_obj001_01.png", public_file.read_bytes())
            register_personal(self.root, self.config)
            self.assertIn("Shares a confirmed group with public data",
                          (frozen_dir / "personal_images.csv").read_text())
            self.assertEqual(snapshot["images.csv"], (frozen_dir / "images.csv").read_bytes())

            (frozen_dir / "splits.csv").write_text("changed")
            with self.assertRaisesRegex(ValueError, "Frozen artifacts differ"):
                audit_public(self.root, self.config, freeze=True)


if __name__ == "__main__":
    unittest.main()

