"""Composable Phase 2A preprocessing with explicit experiment ancestry."""

import math
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from PIL import Image
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as F

from .init_project import ROOT


def load_settings(path: Path = ROOT / "configs/preprocessing.yaml") -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def resize_image(image: Image.Image, size: int, strategy: str, fill: tuple) -> Image.Image:
    if strategy == "direct":
        return F.resize(image, [size, size], InterpolationMode.BILINEAR, antialias=True)
    if strategy != "letterbox":
        raise ValueError(f"Unknown resize strategy: {strategy}")
    scale = size / max(image.size)
    width, height = (max(1, round(side * scale)) for side in image.size)
    resized = F.resize(image, [height, width], InterpolationMode.BILINEAR, antialias=True)
    canvas = Image.new("RGB", (size, size), fill)
    canvas.paste(resized, ((size - width) // 2, (size - height) // 2))
    return canvas


def resolve_pipeline(settings: dict, lineage: tuple[str, ...]) -> tuple[str, set[str]]:
    if not lineage:
        raise ValueError("Specify a pipeline lineage such as P1 -> P2 -> P3")
    variants = settings["variants"]
    first = variants.get(lineage[0], {})
    if "resize" not in first:
        raise ValueError("A pipeline must start with P0 or P1")
    operations = set()
    for parent, child in zip(lineage, lineage[1:]):
        variant = variants.get(child, {})
        if parent not in variant.get("parents", ()):
            raise ValueError(f"{child} cannot inherit directly from {parent}")
        operations.add(variant["operation"])
    return first["resize"], operations


class Preprocess:
    def __init__(self, settings: dict, lineage: tuple[str, ...], *, training: bool):
        self.settings = settings
        self.strategy, self.operations = resolve_pipeline(settings, lineage)
        self.training = training
        self.fill = tuple(settings["padding"])
        self.rng = random.Random(settings["seed"])

    def seed(self, value: int) -> None:
        self.rng.seed(value)

    def enhance(self, image: Image.Image) -> Image.Image:
        settings = self.settings["clahe"]
        lab = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2LAB)
        channels = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=settings["clip_limit"], tileGridSize=tuple(settings["tile_grid"]))
        enhanced = cv2.merge((clahe.apply(channels[0]), *channels[1:]))
        return Image.fromarray(cv2.cvtColor(enhanced, cv2.COLOR_LAB2RGB))

    def crop(self, image: Image.Image) -> Image.Image:
        fraction = self.rng.uniform(self.settings["geometry"]["crop_min_side"], 1)
        width, height = image.size
        cropped_w, cropped_h = max(1, round(width * fraction)), max(1, round(height * fraction))
        left = self.rng.randrange(width - cropped_w + 1)
        top = self.rng.randrange(height - cropped_h + 1)
        return F.crop(image, top, left, cropped_h, cropped_w)

    def orient(self, image: Image.Image) -> Image.Image:
        geometry = self.settings["geometry"]
        angle = self.rng.uniform(-geometry["rotation"], geometry["rotation"])
        image = F.rotate(image, angle, InterpolationMode.BILINEAR, fill=self.fill)
        return F.hflip(image) if self.rng.random() < geometry["flip_probability"] else image

    def jitter(self, image: Image.Image) -> Image.Image:
        adjustments = [
            (F.adjust_brightness, self.settings["color"]["brightness"]),
            (F.adjust_contrast, self.settings["color"]["contrast"]),
            (F.adjust_saturation, self.settings["color"]["saturation"]),
        ]
        self.rng.shuffle(adjustments)
        for operation, strength in adjustments:
            image = operation(image, self.rng.uniform(1 - strength, 1 + strength))
        return image

    def erase(self, tensor: torch.Tensor) -> torch.Tensor:
        config = self.settings["erasing"]
        if self.rng.random() >= config["probability"]:
            return tensor
        _, height, width = tensor.shape
        lower, upper = map(math.log, config["aspect"])
        for _ in range(10):
            area = height * width * self.rng.uniform(*config["area"])
            aspect = math.exp(self.rng.uniform(lower, upper))
            h, w = round(math.sqrt(area / aspect)), round(math.sqrt(area * aspect))
            if 0 < h < height and 0 < w < width:
                top = self.rng.randrange(height - h + 1)
                left = self.rng.randrange(width - w + 1)
                return F.erase(tensor, top, left, h, w, 0, inplace=False)
        return tensor

    def __call__(self, image: Image.Image) -> torch.Tensor:
        if "clahe" in self.operations:
            image = self.enhance(image)
        geometry = self.training and "geometry" in self.operations
        if geometry:
            image = self.crop(image)
        image = resize_image(image, self.settings["image_size"], self.strategy, self.fill)
        if geometry:
            image = self.orient(image)
        if self.training and "color" in self.operations:
            image = self.jitter(image)
        tensor = F.normalize(F.to_tensor(image), self.settings["mean"], self.settings["std"])
        if self.training and "erasing" in self.operations:
            tensor = self.erase(tensor)
        return tensor
