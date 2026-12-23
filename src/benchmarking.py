"""Synchronized batch-one timing primitives for Phase 8."""
from ctypes import Structure, byref, c_void_p, sizeof, windll
from ctypes.wintypes import BOOL, DWORD, HANDLE
from ctypes import c_size_t
from io import BytesIO
from time import perf_counter_ns

import numpy as np
from PIL import Image, ImageOps
import torch

METRICS = ("preprocess", "inference", "postprocess", "end_to_end")


class MemoryCounters(Structure):
    _fields_ = [("cb", DWORD), ("page_fault_count", DWORD)] + [
        (name, c_size_t) for name in (
            "peak_working_set", "working_set", "peak_paged_pool", "paged_pool",
            "peak_nonpaged_pool", "nonpaged_pool", "pagefile", "peak_pagefile",
        )
    ]


def cpu_memory():
    """Return the current process working set and OS-recorded process peak."""
    current_process = windll.kernel32.GetCurrentProcess
    current_process.restype = HANDLE
    memory_info = windll.psapi.GetProcessMemoryInfo
    memory_info.argtypes = (HANDLE, c_void_p, DWORD)
    memory_info.restype = BOOL
    result = MemoryCounters()
    result.cb = sizeof(result)
    if not memory_info(current_process(), byref(result), result.cb):
        raise OSError("Cannot read Windows working-set counters")
    return {"working_set_bytes": int(result.working_set),
            "process_peak_working_set_bytes": int(result.peak_working_set)}


def configure_threads(threads):
    if type(threads) is not int or threads < 1:
        raise ValueError("Expected a positive integer CPU thread count")
    torch.set_num_threads(threads)
    if torch.get_num_threads() != threads:
        raise RuntimeError("PyTorch did not apply the requested intra-op thread count")


def timed(operation, *, synchronize=None, clock=perf_counter_ns):
    if synchronize is not None:
        synchronize()
    start = clock()
    result = operation()
    if synchronize is not None:
        synchronize()
    return result, (clock() - start) / 1_000_000


def summarize(samples):
    values = np.asarray(samples, dtype=np.float64)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("Expected at least two finite, positive latency samples")
    mean = float(values.mean())
    return {"count": len(values), "mean_ms": mean, "median_ms": float(np.median(values)),
            "p95_ms": float(np.quantile(values, .95)), "sample_sd_ms": float(values.std(ddof=1)),
            "sequential_images_per_second": 1000 / mean}


def prepare(contents, transform):
    with Image.open(BytesIO(contents)) as image:
        batch = transform(ImageOps.exif_transpose(image).convert("RGB")).unsqueeze(0)
    if batch.shape != (1, 3, 224, 224) or batch.dtype != torch.float32:
        raise ValueError("Benchmark requires one FP32 224 × 224 RGB image")
    return batch


def postprocess(logits):
    confidence, label = logits.softmax(dim=1).max(dim=1)
    # One compact device-to-host transfer returns a host-visible class and confidence.
    label, confidence = torch.stack((label.float(), confidence), dim=1).cpu().tolist()[0]
    return int(label), confidence


def repetition(warmups, images, measure, sample_memory):
    for image in warmups:
        measure(image)
    baseline = sample_memory()
    peak = dict(baseline)
    samples = {name: [] for name in METRICS}
    for image in images:
        values = measure(image)
        for name in samples:
            samples[name].append(values[name])
        for key, value in sample_memory().items():
            peak[key] = max(peak[key], value)
    return {"samples_ms": samples, "summary": {name: summarize(values) for name, values in samples.items()},
            "memory_after_warmup": baseline, "memory_measured_max": peak}


class Pipeline:
    def __init__(self, model, transform, device):
        self.model, self.transform, self.device = model, transform, device
        self.synchronize = (lambda: torch.cuda.synchronize(device)) if device.type == "cuda" else None

    def classify(self, contents):
        return postprocess(self.model(prepare(contents, self.transform).to(self.device)))

    def measure(self, contents):
        _, end_to_end = timed(lambda: self.classify(contents), synchronize=self.synchronize)
        batch, preprocessing = timed(lambda: prepare(contents, self.transform))
        batch = batch.to(self.device)
        logits, inference = timed(lambda: self.model(batch), synchronize=self.synchronize)
        _, postprocessing = timed(lambda: postprocess(logits), synchronize=self.synchronize)
        return {"preprocess": preprocessing, "inference": inference, "postprocess": postprocessing,
                "end_to_end": end_to_end}
