"""Create Phase 0 local directories and initialize empty data contracts."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = Path("data/manifests/images.csv")
LEDGER = Path("experiments/run_log.jsonl")
MANIFEST_COLUMNS = (
    "image_id", "dataset", "relative_path", "source_label", "class_id",
    "label_kind", "split", "object_id", "group_id", "sha256", "width",
    "height", "status", "notes",
)
DIRECTORIES = (
    "app", "checkpoints", "data/raw", "data/processed", "data/manifests",
    "experiments", "local", "notebooks", "reports", "tests",
)


def initialize(root: Path = ROOT) -> None:
    for directory in DIRECTORIES:
        (root / directory).mkdir(parents=True, exist_ok=True)
    for path, contents in ((MANIFEST, ",".join(MANIFEST_COLUMNS) + "\n"), (LEDGER, "")):
        try:
            with (root / path).open("x", encoding="utf-8", newline="") as file:
                file.write(contents)
        except FileExistsError:
            continue


if __name__ == "__main__":
    initialize()
    print("Local directories and empty contracts ready (existing contents preserved).")
