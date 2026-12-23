"""Generate Phase 2A visual comparisons and time real development-data loading."""

import argparse
import copy
import ctypes
import json
import sys
import time

import torch
from PIL import Image, ImageDraw
from torchvision.transforms import functional as F

from .init_project import ROOT
from .manifest_dataset import FrozenData, make_loader
from .preprocessing import Preprocess, load_settings, resize_image


def parent_peak_mib() -> float:
    if sys.platform != "win32":
        import resource
        unit = 2**20 if sys.platform == "darwin" else 1024
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / unit

    from ctypes import wintypes

    class ProcessMemory(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in (
                "peak", "working", "peak_paged", "paged",
                "peak_nonpaged", "nonpaged", "pagefile", "peak_pagefile",
            )
        ]

    values = ProcessMemory()
    values.cb = ctypes.sizeof(values)
    get_process = ctypes.windll.kernel32.GetCurrentProcess
    get_process.restype = wintypes.HANDLE
    get_memory = ctypes.windll.psapi.GetProcessMemoryInfo
    get_memory.argtypes = [wintypes.HANDLE, ctypes.POINTER(ProcessMemory), wintypes.DWORD]
    get_memory.restype = wintypes.BOOL
    if not get_memory(get_process(), ctypes.byref(values), values.cb):
        raise ctypes.WinError()
    return values.peak / 2**20


def visual_report(data: FrozenData, settings: dict, out) -> dict:
    dataset = data.dataset("trashnet", "train", settings=settings)
    p4 = Preprocess(settings, ("P1", "P2", "P3", "P4"), training=True)
    forced = copy.deepcopy(settings)
    forced["erasing"]["probability"] = 1
    erasing = Preprocess(forced, ("P1", "P2", "P3", "P4"), training=True)
    # Show individual effects side by side. The P3/P4/CLAHE cells illustrate
    # particular inherited pipelines without making a selection for Phase 2B.
    labels = ["Original", "Direct resize", "Letterbox", "Crop", "Rotate + flip",
              "Color jitter", "Random erasing", "CLAHE + letterbox"]
    tile = 156
    canvas = Image.new("RGB", (100 + tile * len(labels), 35 + tile * len(data.classes)), "white")
    draw = ImageDraw.Draw(canvas)
    for index, title in enumerate(labels):
        draw.text((104 + index * tile, 11), title, fill="black")
    comparison = {}
    for class_id, name in enumerate(data.classes):
        index = next(i for i, sample in enumerate(dataset.rows) if int(sample["class_id"]) == class_id)
        image = dataset.open_rgb(index)
        p4.seed(settings["seed"] + class_id)
        erasing.seed(settings["seed"] + class_id)
        letterbox = resize_image(image, settings["image_size"], "letterbox", p4.fill)
        crop = resize_image(p4.crop(image), settings["image_size"], "letterbox", p4.fill)
        rotated = F.hflip(F.rotate(letterbox, 12, F.InterpolationMode.BILINEAR, fill=p4.fill))
        jittered = p4.jitter(letterbox)
        mean = torch.tensor(settings["mean"])[:, None, None]
        std = torch.tensor(settings["std"])[:, None, None]
        normalized = F.normalize(F.to_tensor(letterbox), settings["mean"], settings["std"])
        erased = F.to_pil_image((erasing.erase(normalized) * std + mean).clamp(0, 1))
        enhanced = resize_image(p4.enhance(image), settings["image_size"], "letterbox", p4.fill)
        variants = [image, resize_image(image, settings["image_size"], "direct", p4.fill),
                    letterbox, crop, rotated, jittered, erased, enhanced]
        y = 32 + class_id * tile
        draw.text((8, y + tile // 2), name.capitalize(), fill="black")
        for column, frame in enumerate(variants):
            thumb = frame.copy()
            thumb.thumbnail((tile - 7, tile - 7), Image.Resampling.LANCZOS)
            x = 100 + column * tile + (tile - thumb.width) // 2
            canvas.paste(thumb, (x, y + (tile - thumb.height) // 2))
        comparison[name] = {"image_id": dataset.rows[index]["image_id"], "split": "train"}
    canvas.save(out / "preprocessing_grid.png")
    return comparison


def benchmark(data: FrozenData, settings: dict, device: str, workers: int, batches: int) -> dict:
    target = torch.device(device)
    cuda = target.type == "cuda"
    dataset = data.dataset("trashnet", "train", training=True,
                           lineage=("P1", "P2", "P3", "P4"), settings=settings)
    peak_before = parent_peak_mib()
    if cuda:
        torch.cuda.reset_peak_memory_stats(target)
    loader = make_loader(dataset, batch_size=settings["batch_size"], workers=workers,
                         seed=settings["seed"], device=device)
    started = tick = time.perf_counter()
    timings, count = [], 0
    stats = {}
    for batch in loader:
        images = batch["image"]
        assert list(images.shape) == [loader.batch_size, 3, settings["image_size"], settings["image_size"]]
        assert images.dtype == torch.float32
        assert batch["label"].dtype == torch.int64 and all(
            split == "train" for split in batch["metadata"]["split"]
        )
        if cuda:
            assert images.is_pinned()
            images = images.to(target, non_blocking=True)
            torch.cuda.synchronize(target)
            assert images.is_cuda
        now = time.perf_counter()
        timings.append(now - tick)
        count += len(images)
        if not stats:
            assert torch.isfinite(images).all().item()
            stats = {
                "shape": list(images.shape), "dtype": str(images.dtype),
                "minimum": images.min().item(), "maximum": images.max().item(),
                "mean": images.mean().item(), "std": images.std(unbiased=False).item(),
                "device": str(images.device),
            }
        tick = time.perf_counter()
        if len(timings) == batches:
            break
    if len(timings) != batches:
        raise ValueError("Requested batch count exceeds available full batches")
    return {
        "device": device, "workers": workers, "images": count, "batches": batches,
        "first_batch_s": timings[0], "elapsed_including_startup_s": now - started,
        "images_per_s_after_first": (count - loader.batch_size) / sum(timings[1:]),
        "parent_peak_before_mib": peak_before, "parent_peak_after_mib": parent_peak_mib(),
        "cuda_peak_allocated_mib": torch.cuda.max_memory_allocated(target) / 2**20 if cuda else None,
        "tensor": stats,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, nargs="+", default=None)
    parser.add_argument("--batches", type=int, default=5)
    args = parser.parse_args()
    if not 2 <= args.batches <= 52:
        parser.error("Use 2 to 52 full batches.")
    settings = load_settings()
    workers = args.workers if args.workers is not None else [settings["workers"]]
    torch.set_num_threads(1)
    data = FrozenData()
    out = ROOT / "reports/phase2a"
    out.mkdir(parents=True, exist_ok=True)
    samples = visual_report(data, settings, out)
    metrics = []
    devices = ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)
    for device in devices:
        for worker_count in workers:
            result = benchmark(data, settings, device, worker_count, args.batches)
            metrics.append(result)
            print(f"{device}, workers={worker_count}: {result['images']} images verified", flush=True)
    assert data.checksums == FrozenData().checksums
    report = {"frozen_checksums": data.checksums, "visual_samples": samples, "measurements": metrics}
    (out / "loader_measurements.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
