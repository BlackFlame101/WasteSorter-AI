"""Verify frozen configuration values and the Phase 0 data contracts."""

import csv
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from .experiment_log import ExperimentLog
from .init_project import LEDGER, MANIFEST, MANIFEST_COLUMNS, ROOT, initialize


def check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def configurations() -> None:
    import yaml

    def load(name: str) -> dict:
        return yaml.safe_load((ROOT / "configs" / f"{name}.yaml").read_text(encoding="utf-8"))

    dataset = load("dataset")
    training = load("training")
    experiments = load("experiments")
    benchmark = load("benchmark")
    expected_splits = {
        "trashnet": {"train": 0.70, "validation": 0.15, "test": 0.15},
        "realwaste": {"adaptation": 0.50, "validation": 0.20, "test": 0.30},
        "unknown": {"unknown_validation": 0.30, "unknown_test": 0.70},
    }
    for domain, expected in expected_splits.items():
        splits = dataset[domain]["splits"]
        check(math.isclose(sum(splits.values()), 1) and splits == expected,
              f"Invalid {domain} splits")
    check(dataset["classes"] == ["cardboard", "glass", "metal", "paper", "plastic"],
          "Class IDs changed")
    check(dataset["version"] == 3 and dataset["split_seed"] == 42, "Invalid protocol or split seed")
    personal = dataset["personal"]
    check((personal["split"], personal["unsupported_split"]) == ("test", "unknown_test"),
          "Personal images must remain test-only")
    check(training["final_seeds"] == [42, 123, 2027] and training["exploration_seed"] == 42,
          "Invalid training seeds")
    planned = experiments["planned_runs"]
    check(planned["total"] == sum(value for name, value in planned.items() if name != "total") == 63,
          "Invalid training run budget")
    check(experiments["adaptation"]["fractions"] == [0.10, 0.25, 0.50],
          "Adaptation fractions changed")
    calibration = experiments["calibration"]
    check(calibration["supported_correct_retention_min"] == 0.95
          and calibration["negative_result_unknown_rejection_below"] == 0.30,
          "Rejection targets changed")
    check(benchmark["batch_size"] == 1
          and benchmark["primary"] == {"device": "cpu", "threads": 4, "p95_ms_max": 100}
          and benchmark["secondary"] == {"device": "cpu", "threads": 1, "p95_ms_max": 50},
          "Benchmark targets changed")


def check_header(path: Path) -> None:
    with path.open(encoding="utf-8", newline="") as file:
        check(tuple(next(csv.reader(file), [])) == MANIFEST_COLUMNS, "Invalid manifest header")


def contracts() -> None:
    check_header(ROOT / MANIFEST)
    with TemporaryDirectory(dir=ROOT / "local") as directory:
        root = Path(directory)
        initialize(root)
        check_header(root / MANIFEST)
        check((root / LEDGER).stat().st_size == 0, "New ledger must be empty")

        ledger = ExperimentLog(root / LEDGER)
        run = ledger.start(seed=42, config_hash="smoke-config",
                           dataset_hash="smoke-data", git_revision="smoke",
                           run_id="phase0-smoke")
        ledger.finish(run, "failed", details={"reason": "simulated failure"})
        try:
            ledger.finish(run, "completed")
        except ValueError:
            pass
        else:
            raise ValueError("Duplicate terminal event accepted")

        before = (root / LEDGER).read_bytes()
        events = [json.loads(line) for line in before.splitlines()]
        check([event["status"] for event in events] == ["started", "failed"],
              "Unexpected ledger history")
        check(all(event["run_id"] == run for event in events), "Run IDs do not match")
        manifest = root / MANIFEST
        with manifest.open("ab") as file:
            file.write(b"preservation-probe\n")
        manifest_before = manifest.read_bytes()
        initialize(root)
        check(manifest.read_bytes() == manifest_before and (root / LEDGER).read_bytes() == before,
              "Initialization replaced existing data")



def main() -> None:
    configurations()
    contracts()
    print("PASS: protocol configuration, manifest header, append-only ledger, "
          "duplicate terminal guard and initialization preservation.")


if __name__ == "__main__":
    main()
