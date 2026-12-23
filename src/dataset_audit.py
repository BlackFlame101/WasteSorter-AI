"""Inspect image integrity and produce duplicate review candidates."""

import hashlib
import itertools
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .acquire_datasets import IMAGE_SUFFIXES, sha256

FORMATS = {"JPEG", "PNG", "BMP", "WEBP", "TIFF"}
HASH_DISTANCE = 4
THUMBNAIL_MAE = 18
PUBLIC = ("trashnet", "realwaste")


def label_key(label: str) -> str:
    return "textile" if label.casefold() == "textile trash" else label.casefold()


def classify(config: dict, dataset: str, label: str) -> tuple[int | str, str]:
    key = label_key(label)
    if dataset == "personal" and key.startswith("unsupported/"):
        category = key.split("/", 1)[1]
        return ("", "ambiguous" if category == "miscellaneous" else "unsupported") if category in {
            "food", "vegetation", "textile", "miscellaneous"
        } else ("", "")
    if key in config["classes"]:
        return config["classes"].index(key), "supported"
    for kind in ("unsupported", "ambiguous"):
        if key in config["unknown"][kind].get(dataset, []):
            return "", kind
    return "", ""


def fingerprint(image: Image.Image) -> tuple[int, np.ndarray]:
    image = ImageOps.exif_transpose(image).convert("RGB")
    gray = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
    bits = np.packbits(gray[:, 1:] > gray[:, :-1])
    thumb = np.asarray(image.resize((32, 32), Image.Resampling.LANCZOS), dtype=np.int16)
    return int.from_bytes(bits.tobytes(), "big"), thumb


def discover(root: Path, dataset: str, config: dict) -> tuple[list[dict], list[str]]:
    base = root / "data/raw" / dataset
    if not base.is_dir():
        raise FileNotFoundError(f"Missing dataset directory: {base}")
    rows, unexpected = [], []
    for path in sorted(base.rglob("*")):
        parts = path.relative_to(base).parts
        if not path.is_file() or any(part.startswith(".") or part == "__MACOSX" for part in parts):
            continue
        relative = path.relative_to(root).as_posix()
        if not path.resolve().is_relative_to(base.resolve()):
            raise ValueError(f"Image path escapes its dataset: {relative}")
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            unexpected.append(relative)
            continue
        label = path.parent.name
        if dataset == "personal":
            label = "/".join(parts[:-1])
        class_id, kind = classify(config, dataset, label)
        object_id = ""
        if dataset == "personal":
            match = re.fullmatch(r"(.+)_obj(\d+)_\d+", path.stem, flags=re.IGNORECASE)
            if match:
                prefix, number = match.groups()
                if prefix.casefold() == label.casefold().split("/")[-1]:
                    object_id = f"personal:{label.casefold()}:obj{int(number)}"
        row = {
            "image_id": hashlib.sha256(relative.encode()).hexdigest(),
            "dataset": dataset, "relative_path": relative, "source_label": label,
            "class_id": class_id, "label_kind": kind, "split": "", "object_id": object_id,
            "group_id": "", "sha256": sha256(path), "width": "", "height": "",
            "status": "valid" if kind else "excluded",
            "notes": "" if kind else "Unexpected source label",
            "format": "", "exif_present": False, "exif_image_unique_id_present": False,
        }
        try:
            with Image.open(path) as image:
                row["width"], row["height"] = image.size
                row["format"] = image.format
                image.verify()
            with Image.open(path) as image:
                image.load()
                exif = image.getexif()
                row["exif_present"] = bool(exif)
                row["exif_image_unique_id_present"] = bool(
                    exif.get(42016) or exif.get_ifd(34665).get(42016)
                )
                if row["format"] not in FORMATS:
                    row.update(status="excluded", notes="Unsupported decoded format")
                else:
                    row["dhash"], row["thumb"] = fingerprint(image)
        except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as error:
            row.update(status="corrupt", notes=f"Decode failed ({type(error).__name__})")
        rows.append(row)
    return rows, unexpected


def near_duplicates(rows: list[dict], *, focus_dataset: str | None = None) -> list[dict]:
    # With at most four bit differences, at least one of five bands must match.
    buckets = defaultdict(list)
    matches = []
    for index, row in enumerate(rows):
        if "dhash" not in row:
            continue
        value = row["dhash"]
        keys = [(offset, (value >> offset) & ((1 << width) - 1))
                for offset, width in ((0, 13), (13, 13), (26, 13), (39, 13), (52, 12))]
        for previous in sorted(set(itertools.chain.from_iterable(buckets[k] for k in keys))):
            other = rows[previous]
            if focus_dataset and focus_dataset not in (row["dataset"], other["dataset"]):
                continue
            if row["sha256"] == other["sha256"]:
                continue
            distance = (value ^ other["dhash"]).bit_count()
            if distance <= HASH_DISTANCE:
                error = float(np.abs(row["thumb"] - other["thumb"]).mean())
                if error <= THUMBNAIL_MAE:
                    first, second = sorted((row, other), key=lambda item: item["image_id"])
                    matches.append({
                        "first_id": first["image_id"], "second_id": second["image_id"],
                        "first_sha256": first["sha256"], "second_sha256": second["sha256"],
                        "first_path": first["relative_path"], "second_path": second["relative_path"],
                        "hamming": distance, "thumbnail_mae": round(error, 4),
                        "decision": "",
                    })
        for key in keys:
            buckets[key].append(index)
    return sorted(matches, key=lambda pair: (pair["first_id"], pair["second_id"]))


def group_rows(rows: list[dict], confirmed: list[dict], precautionary=()) -> list[dict]:
    indices = {row["image_id"]: index for index, row in enumerate(rows)}
    parent = list(range(len(rows)))

    def leader(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def join(first: int, second: int) -> None:
        parent[leader(second)] = leader(first)

    keys = {}
    for index, row in enumerate(rows):
        for field in ("sha256", "object_id"):
            if row[field]:
                key = (field, row[field])
                join(index, keys.setdefault(key, index))
    for pair in confirmed:
        join(indices[pair["first_id"]], indices[pair["second_id"]])
    # Capture identity components before adding links used only for split assignment.
    identity_leaders = [leader(index) for index in range(len(rows))]
    for pair in precautionary:
        join(indices[pair["first_id"]], indices[pair["second_id"]])
    split_only_links = defaultdict(list)
    for pair in precautionary:
        first, second = pair["first_id"], pair["second_id"]
        split_only_links[leader(indices[first])].append([first, second])

    groups = defaultdict(list)
    for index, row in enumerate(rows):
        groups[leader(index)].append(row)

    report = []
    for group_leader, group in groups.items():
        if len(group) == 1 and not group[0]["object_id"]:
            continue
        group_id = min(row["image_id"] for row in group)
        for row in group:
            row["group_id"] = group_id
        valid = [row for row in group if row["status"] == "valid"]
        labels = {(row["label_kind"], label_key(row["source_label"])) for row in valid}
        domains = {row["dataset"] for row in group}
        links = split_only_links[group_leader]
        if links and (len(domains) != 1 or len(labels) > 1):
            raise ValueError(f"Precautionary grouping would combine conflicting sources or labels: {group_id}")
        reason = ""
        if "personal" in domains and len(domains) > 1:
            # The public freeze is immutable. Exclude the related personal photos.
            valid = [row for row in valid if row["dataset"] == "personal"]
            reason = "Shares a confirmed group with public data"
        elif len(domains) > 1:
            reason = "Cross-dataset duplicate or confirmed related group"
        elif len(labels) > 1:
            reason = "Conflicting labels in confirmed group"
        if reason:
            for row in valid:
                row.update(status="excluded", notes=reason)
        entry = {"group_id": group_id, "image_ids": sorted(row["image_id"] for row in group),
                 "datasets": sorted(domains), "exclusion": reason}
        if links:
            components = defaultdict(list)
            for image_id in entry["image_ids"]:
                components[identity_leaders[indices[image_id]]].append(image_id)
            entry["identity_components"] = sorted(components.values())
            entry["precautionary_split_links"] = sorted(links)
        report.append(entry)
    return sorted(report, key=lambda group: group["group_id"])

