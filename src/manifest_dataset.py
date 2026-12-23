"""Read-only access to frozen WasteSort samples and seeded PyTorch loaders."""

import copy
import csv
import hashlib
import io
import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset, get_worker_info

from .dataset_audit import label_key
from .init_project import MANIFEST, MANIFEST_COLUMNS, ROOT
from .preprocessing import Preprocess, load_settings

CLASS_NAMES = ("cardboard", "glass", "metal", "paper", "plastic")
FINAL_SPLITS = {"test", "unknown_test"}
TRAINING_SPLITS = {"train", "adaptation"}
LABEL_KINDS = {"supported", "unsupported", "ambiguous"}


def verified_bytes(path: Path, expected: str) -> bytes:
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Checksum mismatch: {path}")
    return data


def csv_rows(data: bytes, columns: tuple[str, ...]) -> list[dict]:
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""))
    if tuple(reader.fieldnames or ()) != columns:
        raise ValueError(f"Unexpected CSV schema. Expected {columns}.")
    return list(reader)


class FrozenData:
    """Load and verify metadata before exposing a dataset selection."""

    def __init__(self, root: Path = ROOT):
        self.root = root.resolve()
        self.directory = (self.root / MANIFEST).parent
        record = json.loads((self.directory / "phase1_checksums.json").read_bytes())
        outputs = record["outputs"]
        blobs = {name: verified_bytes(self.directory / name, outputs[name]) for name in (
            "images.csv", "splits.csv", "adaptation_subsets.json", "duplicate_groups.json", "sources.json",
        )}
        self.checksums = dict(outputs)
        self.config = yaml.safe_load(verified_bytes(
            self.root / "configs/dataset.yaml", record["inputs"]["dataset_config"]
        ))
        self.classes = tuple(self.config["classes"])
        if self.classes != CLASS_NAMES:
            raise ValueError("Unexpected frozen class ordering")
        self.rows = csv_rows(blobs["images.csv"], MANIFEST_COLUMNS)
        columns = ("image_id", "dataset", "split", "group_id")
        assigned = csv_rows(blobs["splits.csv"], columns)
        if (len({row["image_id"] for row in self.rows}) != len(self.rows) or
                assigned != [{key: row[key] for key in columns}
                             for row in self.rows if row["status"] == "valid"] or
                any(bool(row["split"]) != (row["status"] == "valid") for row in self.rows)):
            raise ValueError("Frozen manifest and split assignments disagree")
        subsets = json.loads(blobs["adaptation_subsets.json"])
        pool = {row["image_id"] for row in assigned
                if (row["dataset"], row["split"]) == ("realwaste", "adaptation")}
        self.subsets = {}
        previous = set()
        for fraction, ids in sorted(subsets.items(), key=lambda item: float(item[0])):
            members = set(ids)
            if len(ids) != len(members) or not previous <= members <= pool:
                raise ValueError(f"Invalid frozen adaptation subset: {fraction}")
            self.subsets[fraction] = members
            previous = members

    def dataset(self, domain: str, split: str, *, label_kind: str = "supported",
                fraction: str | None = None, training: bool = False,
                allow_final_test: bool = False, lineage: tuple[str, ...] = ("P0",),
                settings: dict | None = None) -> "ManifestDataset":
        if split in FINAL_SPLITS and not allow_final_test:
            raise PermissionError("Final-test access requires allow_final_test=True")
        if domain not in ("trashnet", "realwaste", "personal") or label_kind not in LABEL_KINDS:
            raise ValueError("Unknown dataset or label kind")
        if domain == "personal":
            allowed = {"test"} if label_kind == "supported" else {"unknown_test"}
        else:
            config_key = domain if label_kind == "supported" else "unknown"
            allowed = set(self.config[config_key]["splits"])
        if split not in allowed or (training and split not in TRAINING_SPLITS):
            raise ValueError(f"Invalid mode or split for {domain}/{label_kind}/{split}")
        members = None
        if fraction is not None:
            if (domain, split, label_kind) != ("realwaste", "adaptation", "supported"):
                raise ValueError("Adaptation fractions apply only to supported RealWaste adaptation data")
            if fraction not in self.subsets:
                raise ValueError(f"Unknown adaptation fraction: {fraction}")
            members = self.subsets[fraction]

        rows = self.rows
        if domain == "personal":
            registration = json.loads((self.root / "reports/phase1/personal_registration.json").read_bytes())
            rows = csv_rows(verified_bytes(
                self.directory / "personal_images.csv", registration["manifest_sha256"]
            ), MANIFEST_COLUMNS)
        selected = [row.copy() for row in rows
                    if (row["dataset"], row["split"], row["label_kind"], row["status"]) ==
                    (domain, split, label_kind, "valid")
                    and (members is None or row["image_id"] in members)]
        if not selected:
            raise ValueError(f"No frozen samples in {domain}/{split}/{label_kind}")
        if members is not None and {row["image_id"] for row in selected} != members:
            raise ValueError("Adaptation subset would lose frozen members")
        for row in selected:
            value = row["class_id"]
            if label_kind == "supported":
                if value not in tuple(map(str, range(len(self.classes)))) or self.classes[int(value)] != label_key(row["source_label"]):
                    raise ValueError(f"Invalid frozen class for {row['image_id']}")
            elif value:
                raise ValueError(f"Unexpected class ID for {row['image_id']}")
        transform = Preprocess(settings if settings is not None else load_settings(), lineage, training=training)
        return ManifestDataset(self.root, domain, selected, transform)


class ManifestDataset(Dataset):
    def __init__(self, root: Path, domain: str, rows: list[dict], transform: Preprocess):
        self.root = root
        self.domain = domain
        self.rows = rows
        self.transform = transform
        self.training_mode = transform.training

    def __len__(self) -> int:
        return len(self.rows)

    def open_rgb(self, index: int) -> Image.Image:
        row = self.rows[index]
        base = self.root / "data/raw" / self.domain
        path = (self.root / row["relative_path"]).resolve()
        if not path.is_relative_to(base):
            raise ValueError(f"Image path escapes its dataset: {row['relative_path']}")
        try:
            contents = verified_bytes(path, row["sha256"])
            with Image.open(io.BytesIO(contents)) as image:
                return ImageOps.exif_transpose(image).convert("RGB")
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            raise RuntimeError(f"Frozen image {row['image_id']} cannot be read: {path}") from error

    def __getitem__(self, index: int) -> dict:
        row = self.rows[index]
        sample = {"image": self.transform(self.open_rgb(index)), "metadata": row.copy()}
        if row["label_kind"] == "supported":
            sample["label"] = int(row["class_id"])
        return sample


def seed_worker(worker_id: int) -> None:
    info = get_worker_info()
    random.seed(info.seed)
    np.random.seed(info.seed % (2**32))
    info.dataset.transform.seed(info.seed)
    # Each worker processes one image at a time.
    import cv2
    cv2.setNumThreads(1)


def make_loader(dataset: ManifestDataset, *, batch_size: int = 32, workers: int = 0,
                seed: int = 42, device: str = "cpu") -> DataLoader:
    # Isolate transform RNG state across loaders, including when workers=0.
    instance = copy.copy(dataset)
    instance.transform = copy.deepcopy(dataset.transform)
    instance.transform.seed(seed)
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(instance, batch_size=batch_size, num_workers=workers,
                      shuffle=instance.training_mode, generator=generator,
                      worker_init_fn=seed_worker,
                      pin_memory=torch.device(device).type == "cuda" and torch.cuda.is_available())
