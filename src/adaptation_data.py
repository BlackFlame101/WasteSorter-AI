"""Deterministic Phase 7 batch plans over authorized source and target data."""
from collections import Counter
import random

import torch
from torch.utils.data import DataLoader, Dataset

from .manifest_dataset import make_loader

FRACTIONS = {"0": 0, "0.1": 154, "0.25": 386, "0.5": 772}


def shuffled_cycles(size, seed):
    rng = random.Random(seed)
    while True:
        values = list(range(size))
        rng.shuffle(values)
        yield from values


def batches(source_size, target_size, *, batch_size, steps, seed):
    if source_size < 1 or target_size < 0 or batch_size < 2 or batch_size % 2 or steps < 1:
        raise ValueError("Invalid adaptation batch plan")
    source = shuffled_cycles(source_size, seed)
    target = shuffled_cycles(target_size, seed + 1) if target_size else None
    mixer = random.Random(seed + 2)
    source_count = batch_size // 2 if target_size else batch_size
    for _ in range(steps):
        batch = [next(source) for _ in range(source_count)]
        if target is not None:
            batch.extend(source_size + next(target) for _ in range(batch_size // 2))
            mixer.shuffle(batch)
        yield batch


class AdaptationDataset(Dataset):
    def __init__(self, source, target):
        self.source = source
        self.target = target
        self.rows = source.rows + (target.rows if target is not None else [])
        self.transform = source.transform
        if target is not None:
            target.transform = self.transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        if index < len(self.source):
            return self.source[index]
        return self.target[index - len(self.source)]


class AdaptationBatchSampler:
    def __init__(self, source_size, target_size, config):
        self.steps = config["adaptation"]["updates_per_epoch"]
        self.plan = list(batches(source_size, target_size, batch_size=config["batch_size"],
                                 steps=self.steps * config["schedule"][0]["epochs"], seed=config["seed"]))
        self.epoch = 1

    def set_epoch(self, epoch):
        if not 1 <= epoch <= len(self.plan) // self.steps:
            raise ValueError("Adaptation epoch is outside its fixed budget")
        self.epoch = epoch

    def __iter__(self):
        start = (self.epoch - 1) * self.steps
        return iter(self.plan[start:start + self.steps])

    def __len__(self):
        return self.steps


def adaptation_inputs(config, data, device):
    settings = config["adaptation"]
    debug = config["category"] == "debugging"
    full_validation = config["validation"] == {"trashnet": {}, "realwaste": {}}
    debug_validation = debug and set(config["validation"]) == {"trashnet", "realwaste"}
    if (set(settings) != {"fraction", "updates_per_epoch", "parent_path", "parent_sha256"}
            or settings["fraction"] not in FRACTIONS
            or config["train"] != {"domain": "trashnet"}
            or not (full_validation or debug_validation)
            or config["preprocessing"] != ["P1", "P2"] or config["loss"] != "cross_entropy"
            or config["monitor"] != "mean_macro_f1" or not config["augment"]
            or config["scheduler"] != {"kind": "none"} or len(config["schedule"]) != 1
            or config["schedule"][0]["mode"] != "full"
            or config["patience"] <= config["schedule"][0]["epochs"] or config["workers"] != 0):
        raise ValueError("Invalid Phase 7 protocol settings")
    options = {"lineage": tuple(config["preprocessing"]), "settings": config["preprocessing_settings"]}
    fraction = settings["fraction"]
    source = data.dataset("trashnet", "train", training=True, **options)
    target = data.dataset("realwaste", "adaptation", fraction=fraction, training=True, **options) if fraction != "0" else None
    target_size = 0 if target is None else len(target)
    if len(source) != 1668 or target_size != FRACTIONS[fraction]:
        raise ValueError("Frozen adaptation cardinalities differ")
    dataset = AdaptationDataset(source, target)
    dataset.transform.seed(config["seed"])
    sampler = AdaptationBatchSampler(len(source), target_size, config)
    train = DataLoader(dataset, batch_sampler=sampler, generator=torch.Generator().manual_seed(config["seed"]),
                       pin_memory=device.type == "cuda")
    validators = {}
    for domain, selection in config["validation"].items():
        validation = data.dataset(domain, "validation", **options)
        if selection:
            from .train import select_debug_subset
            select_debug_subset(validation, selection["samples_per_class"], config["seed"])
        validators[domain] = make_loader(validation, batch_size=config["batch_size"],
                                         seed=config["seed"], device=str(device))
    return train, validators


class Exposure:
    """Audit observed batch metadata against the frozen per-epoch plan."""
    def __init__(self, loader):
        self.loader = loader
        self.plan = list(loader.batch_sampler)
        self.ids = Counter()
        self.replayed = Counter()
        self.classes = {"trashnet": Counter(), "realwaste": Counter()}

    def observe(self, index, metadata, retries):
        planned = self.plan[index - 1]
        expected = [self.loader.dataset.rows[i] for i in planned]
        for key in ("image_id", "class_id", "dataset", "split"):
            if list(metadata[key]) != [row[key] for row in expected]:
                raise ValueError("Observed adaptation batch differs from the frozen plan")
        for row in expected:
            image_id = row["image_id"]
            self.ids[image_id] += 1
            self.classes[row["dataset"]][row["class_id"]] += 1
            if retries:
                self.replayed[image_id] += retries

    def summary(self):
        return {"images": dict(self.ids), "amp_replayed_images": dict(self.replayed),
                "domain_classes": {domain: dict(counts) for domain, counts in self.classes.items()}}
