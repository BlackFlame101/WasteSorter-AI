"""Atomic training snapshots and reproducible epoch-boundary RNG recovery."""

import os
import random
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch


def atomic_write(path: Path, writer) -> None:
    with NamedTemporaryFile(dir=path.parent, prefix=path.stem + "-", suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def save_checkpoint(path: Path, payload: dict) -> None:
    atomic_write(path, lambda stream: torch.save(payload, stream))


def capture_rng(loaders: dict, device: torch.device) -> dict:
    numpy = np.random.get_state()
    return {
        "python": random.getstate(), "numpy": (numpy[0], numpy[1].tolist(), *numpy[2:]),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        "loaders": {name: {"generator": loader.generator.get_state(),
                           "transform": loader.dataset.transform.rng.getstate()}
                    for name, loader in loaders.items()},
    }


def restore_rng(state: dict, loaders: dict, device: torch.device) -> None:
    random.setstate(state["python"])
    numpy = state["numpy"]
    np.random.set_state((numpy[0], np.array(numpy[1], dtype=np.uint32), *numpy[2:]))
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)
    for name, loader in loaders.items():
        loader.generator.set_state(state["loaders"][name]["generator"])
        loader.dataset.transform.rng.setstate(state["loaders"][name]["transform"])
