"""Download and safely extract the official public datasets."""

import argparse
import hashlib
import json
import shutil
import stat
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

from .init_project import ROOT

SOURCES = {
    "trashnet": {
        "page": "https://github.com/garythung/trashnet",
        "url": "https://raw.githubusercontent.com/garythung/trashnet/master/data/dataset-resized.zip",
        "archive": "dataset-resized.zip",
        "authors": ["Gary Thung", "Mindy Yang"],
        "license": "MIT (source repository)",
        "expected": {"cardboard": 403, "glass": 501, "metal": 410,
                     "paper": 594, "plastic": 482, "trash": 137},
    },
    "realwaste": {
        "page": "https://archive.ics.uci.edu/dataset/908/realwaste",
        "url": "https://archive.ics.uci.edu/static/public/908/realwaste.zip",
        "archive": "realwaste.zip",
        "authors": ["Sam Single", "Saeid Iranmanesh", "Raad Raad"],
        "license": "CC BY 4.0",
        "citation": "https://doi.org/10.3390/info14120633",
        "expected": {"cardboard": 461, "food organics": 411, "glass": 420,
                     "metal": 790, "miscellaneous trash": 495, "paper": 500,
                     "plastic": 921, "textile trash": 318, "vegetation": 436},
    },
}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif"}


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def extract(archive: Path, destination: Path) -> None:
    with ZipFile(archive) as zip_file:
        members = []
        seen = set()
        for entry in zip_file.infolist():
            name = PurePosixPath(entry.filename)
            if (not name.parts or name.is_absolute() or "\\" in entry.filename
                    or any(part in {".", ".."} or ":" in part or part != part.rstrip(" .")
                           or PurePosixPath(part).stem.upper() in
                           {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)),
                            *(f"LPT{i}" for i in range(1, 10))}
                           for part in name.parts)
                    or stat.S_ISLNK(entry.external_attr >> 16)):
                raise ValueError(f"Unsafe archive entry: {entry.filename}")
            target = destination.joinpath(*name.parts)
            key = name.as_posix().casefold()
            if key in seen or not target.resolve().is_relative_to(destination.resolve()):
                raise ValueError(f"Duplicate or unsafe archive entry: {entry.filename}")
            seen.add(key)
            members.append((entry, target))
        corrupt = zip_file.testzip()
        if corrupt:
            raise ValueError(f"Corrupt ZIP member: {corrupt}")
        for entry, target in members:
            if entry.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with zip_file.open(entry) as source, target.open("xb") as output:
                    shutil.copyfileobj(source, output)


def acquire(dataset: str, root: Path, offline: bool) -> None:
    source = SOURCES[dataset]
    archive = root / "data/archives" / source["archive"]
    target = root / "data/raw" / dataset
    provenance = target / ".source.json"
    archive.parent.mkdir(parents=True, exist_ok=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if not archive.exists() or not provenance.exists():
            raise ValueError(f"Cannot verify existing extraction at {target}")
        record = json.loads(provenance.read_text(encoding="utf-8"))
        if sha256(archive) != record["archive_sha256"]:
            raise ValueError(f"Archive changed for existing extraction at {target}")
        print(f"{dataset}: verified cached archive and extraction provenance")
        return

    with TemporaryDirectory(dir=target.parent) as temporary:
        staging = Path(temporary)
        incoming = staging / source["archive"]
        downloaded = not archive.exists()
        if downloaded:
            if offline:
                raise FileNotFoundError(f"Place the official ZIP at {archive}")
            print(f"Downloading {dataset} from {source['url']}", flush=True)
            with urlopen(source["url"], timeout=45) as response, incoming.open("xb") as output:
                shutil.copyfileobj(response, output)
        else:
            incoming = archive
        unpacked = staging / "unpacked"
        unpacked.mkdir()
        extract(incoming, unpacked)
        images = sum(p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
                     and "__MACOSX" not in p.parts and not p.name.startswith(".")
                     for p in unpacked.rglob("*"))
        if not images:
            raise ValueError(f"No supported image files in {incoming.name}")
        timestamp = datetime.now(timezone.utc).isoformat()
        record = {
            **source, "archive_sha256": sha256(incoming), "extracted_images": images,
            "downloaded_at_utc": timestamp if downloaded else None,
            "registered_at_utc": timestamp, "acquisition": "download" if downloaded else "local ZIP",
        }
        (unpacked / ".source.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        if downloaded:
            incoming.rename(archive)
        unpacked.rename(target)
    print(f"{dataset}: {images} extracted image files, SHA-256 {record['archive_sha256']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="*", metavar="DATASET")
    parser.add_argument("--offline", action="store_true", help="Use ZIPs already in data/archives.")
    args = parser.parse_args()
    failures = []
    for dataset in args.datasets or SOURCES:
        if dataset not in SOURCES:
            parser.error(f"Unknown dataset {dataset!r}. Choose from {', '.join(SOURCES)}.")
        try:
            acquire(dataset, ROOT, args.offline)
        except (OSError, ValueError, BadZipFile) as error:
            failures.append(f"{dataset}: {error}")
    if failures:
        parser.exit(1, "\n".join(failures) + "\n")


if __name__ == "__main__":
    main()

