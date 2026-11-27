"""Append run lifecycle events to a JSON Lines ledger."""

import json
import os
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from .init_project import LEDGER, ROOT

TERMINAL_STATES = {"completed", "failed", "interrupted"}


@contextmanager
def _locked(path: Path):
    # Keep this separate from the ledger so locking never changes its contents.
    lock_path = path.with_suffix(".lock")
    with lock_path.open("a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX)
        yield


class ExperimentLog:
    def __init__(self, path: Path = ROOT / LEDGER):
        self.path = path

    def _append(self, event: dict, *, require_started: bool) -> None:
        with _locked(self.path), self.path.open("a+", encoding="utf-8") as file:
            file.seek(0)
            history = []
            for line in file:
                entry = json.loads(line)
                if entry["run_id"] == event["run_id"]:
                    history.append(entry["status"])

            if require_started and history != ["started"]:
                raise ValueError("Run must have exactly one start and no terminal event.")
            if not require_started and history:
                raise ValueError("Run ID already exists.")

            event["timestamp"] = datetime.now(timezone.utc).isoformat()
            file.write(json.dumps(event, allow_nan=False) + "\n")
            file.flush()
            os.fsync(file.fileno())

    def start(self, *, seed: int, config_hash: str, dataset_hash: str,
              git_revision: str, run_id: str | None = None) -> str:
        run_id = run_id or str(uuid4())
        self._append(
            {"run_id": run_id, "status": "started", "seed": seed,
             "config_hash": config_hash, "dataset_hash": dataset_hash,
             "git_revision": git_revision},
            require_started=False,
        )
        return run_id

    def finish(self, run_id: str, status: str, *, details: dict | None = None) -> None:
        if status not in TERMINAL_STATES:
            raise ValueError(f"Invalid terminal status: {status}")
        self._append(
            {"run_id": run_id, "status": status, "details": details or {}},
            require_started=True,
        )
