"""Audit, review and freeze public data, or register independent personal photos."""

import argparse
import csv
import hashlib
import io
import json
import os
import random
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

import yaml
from PIL import Image, ImageOps

from .acquire_datasets import SOURCES, sha256
from .dataset_audit import PUBLIC, discover, group_rows, near_duplicates
from .dataset_splits import adaptation_subsets, assign_splits, validate
from .experiment_log import _locked
from .init_project import MANIFEST, MANIFEST_COLUMNS, ROOT

CANDIDATE_FIELDS = (
    "first_id", "second_id", "first_sha256", "second_sha256", "first_path", "second_path",
    "hamming", "thumbnail_mae", "decision",
)
CONFIRMED = {"duplicate", "same_object"}
DECISIONS = CONFIRMED | {"unrelated"}


def csv_bytes(fields, rows) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fields, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


def json_bytes(value) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")


def write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_bytes() == data:
        return
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(data)
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def review_candidates(candidates: list[dict], review: Path) -> tuple[list[dict], int]:
    bound_fields = CANDIDATE_FIELDS[:4]
    decisions = {}
    for row in load_csv(review) if review.exists() else []:
        key = tuple(row[field] for field in bound_fields)
        decision = row["decision"].strip()
        if decision:
            if decision not in DECISIONS or key in decisions:
                raise ValueError(f"Invalid or duplicate review decision in {review}")
            decisions[key] = decision

    confirmed, pending = [], 0
    for pair in candidates:
        key = tuple(pair[field] for field in bound_fields)
        pair["decision"] = decisions.get(key, "")
        if pair["decision"] in CONFIRMED:
            confirmed.append(pair)
        elif not pair["decision"]:
            pending += 1
    return confirmed, pending


def precautionary_links(candidates: list[dict], notes_path: Path) -> list[dict]:
    if not notes_path.exists():
        return []
    by_pair = {(pair["first_id"], pair["second_id"]): pair for pair in candidates}
    links = {}
    for note in load_csv(notes_path):
        if not note["review_note"].startswith("PRECAUTIONARY GROUP ONLY:"):
            continue
        key = note["first_id"], note["second_id"]
        candidate = by_pair.get(key)
        if (candidate is None or key in links or
                any(candidate[field] != note[field] for field in ("first_path", "second_path")) or
                candidate["decision"] != "same_object" or note["decision"] != "same_object"):
            raise ValueError(f"Invalid precautionary split link: {key}")
        links[key] = candidate
    return [links[key] for key in sorted(links)]


def apply_public_object_ids(rows: list[dict], path: Path) -> None:
    if not path.exists():
        return
    by_path = {row["relative_path"]: row for row in rows}
    seen = set()
    for entry in load_csv(path):
        relative, supplied = entry["relative_path"], entry["object_id"].strip()
        row = by_path.get(relative)
        if (row is None or relative in seen or entry["sha256"] != row["sha256"]
                or not supplied or not entry["evidence"].strip()):
            raise ValueError(f"Invalid or stale object evidence for {relative}")
        row["object_id"] = f"{row['dataset']}:{supplied}"
        seen.add(relative)


def provenance(root: Path) -> dict:
    records = {}
    for name, source in SOURCES.items():
        path = root / "data/raw" / name / ".source.json"
        if not path.is_file():
            raise FileNotFoundError(f"{name} has not been acquired. Run python -m src.acquire_datasets.")
        record = json.loads(path.read_text(encoding="utf-8"))
        if record["url"] != source["url"]:
            raise ValueError(f"Unexpected archive source for {name}")
        archive = root / "data/archives" / source["archive"]
        if sha256(archive) != record["archive_sha256"]:
            raise ValueError(f"Archive checksum changed for {name}")
        records[name] = record
    return records


def grids(root: Path, rows: list[dict], out: Path, seed: int) -> None:
    rng = random.Random(seed)
    for dataset, split in (("trashnet", "train"), ("realwaste", "validation")):
        sample = [r for r in rows if r["dataset"] == dataset and r["split"] == split]
        selected = []
        for label in sorted({r["source_label"] for r in sample}):
            images = [r for r in sample if r["source_label"] == label]
            selected.extend(rng.sample(images, k=min(4, len(images))))
        if not selected:
            continue
        from PIL import ImageDraw

        canvas = Image.new("RGB", (640, 144 * ((len(selected) + 3) // 4)), "white")
        draw = ImageDraw.Draw(canvas)
        for i, row in enumerate(selected):
            with Image.open(root / row["relative_path"]) as image:
                tile = ImageOps.contain(ImageOps.exif_transpose(image).convert("RGB"), (152, 119))
            x, y = (i % 4) * 160, (i // 4) * 144
            canvas.paste(tile, (x + 4, y))
            draw.text((x + 4, y + 120), row["source_label"], fill="black")
        output = io.BytesIO()
        canvas.save(output, format="PNG")
        write(out / f"{dataset}_{split}_grid.png", output.getvalue())


def imbalance(rows: list[dict]) -> float | None:
    counts = Counter(row["class_id"] for row in rows if row["label_kind"] == "supported")
    return round(max(counts.values()) / min(counts.values()), 4) if counts else None


def summarize(rows: list[dict], subsets: dict, groups: list[dict], candidates: list[dict],
              unexpected: list[str]) -> dict:
    by_id = {row["image_id"]: row for row in rows}
    domains = {}
    for dataset, source in SOURCES.items():
        members = [row for row in rows if row["dataset"] == dataset]
        valid = [row for row in members if row["status"] == "valid"]
        observed = Counter(row["source_label"].casefold() for row in members)
        domains[dataset] = {
            "published_counts": source["expected"], "observed_counts": dict(observed),
            "valid_class_counts": dict(Counter(row["source_label"] for row in valid)),
            "mapped_class_counts_before_exclusions": dict(Counter(
                str(row["class_id"]) for row in members if row["label_kind"] == "supported")),
            "mapped_class_counts_after_exclusions": dict(Counter(
                str(row["class_id"]) for row in valid if row["label_kind"] == "supported")),
            "statuses": dict(Counter(row["status"] for row in members)),
            "label_kinds": dict(Counter(row["label_kind"] or "unexpected" for row in members)),
            "valid_label_kinds": dict(Counter(row["label_kind"] for row in valid)),
            "formats": dict(Counter(row["format"] or "unknown" for row in members)),
            "metadata_audit": {
                "exif_present": sum(r["exif_present"] for r in members),
                "exif_image_unique_id_present": sum(r["exif_image_unique_id_present"] for r in members),
                "example_filenames": [Path(r["relative_path"]).name for r in members[:5]],
                "object_id_policy": "File names and EXIF image IDs alone do not establish physical identity.",
            },
            "supported_max_to_min_ratio": imbalance(valid),
            "dimensions": dict(Counter(f"{r['width']}x{r['height']}" for r in members if r["width"])),
            "aspect_ratios": dict(Counter(f"{r['width'] / r['height']:.3f}"
                                         for r in members if r["height"])),
            "split_counts": {split: dict(Counter(row["source_label"] for row in valid
                                                if row["split"] == split))
                             for split in sorted({row["split"] for row in valid}) if split},
        }
    hashes = Counter(row["sha256"] for row in rows)
    return {
        "domains": domains, "exact_duplicate_groups": sum(count > 1 for count in hashes.values()),
        "images_in_exact_duplicate_groups": sum(count for count in hashes.values() if count > 1),
        "near_duplicate_candidates": len(candidates),
        "review_decisions": dict(Counter(pair["decision"] or "pending" for pair in candidates)),
        "confirmed_groups": sum("precautionary_split_links" not in g for g in groups),
        "precautionary_split_groups": sum("precautionary_split_links" in g for g in groups),
        "precautionary_split_links": sum(len(g.get("precautionary_split_links", ())) for g in groups),
        "cross_dataset_groups": sum(len(g["datasets"]) > 1 for g in groups),
        "unexpected_files": unexpected,
        "public_images_with_verified_object_ids": sum(bool(r["object_id"]) for r in rows),
        "adaptation_subsets": {
            fraction: {
                "images": len(ids),
                "groups": len({by_id[i]["group_id"] or i for i in ids}),
                "classes": dict(Counter(by_id[i]["source_label"] for i in ids)),
            }
            for fraction, ids in subsets.items()
        },
    }


def audit_public(root: Path, config: dict, *, freeze: bool) -> bool:
    out = root / "reports/phase1"
    records = provenance(root)
    rows, unexpected = [], []
    for name in PUBLIC:
        images, files = discover(root, name, config)
        rows.extend(images)
        unexpected.extend(files)
    apply_public_object_ids(rows, root / "local/public_object_ids.csv")
    candidates = near_duplicates(rows)
    confirmed, pending = review_candidates(candidates, root / "local/duplicate_review.csv")
    precautionary = precautionary_links(candidates, root / "local/duplicate_review_notes.csv")
    confirmed = [pair for pair in confirmed if pair not in precautionary]
    groups = group_rows(rows, confirmed, precautionary)
    audit = summarize(rows, {}, groups, candidates, unexpected)
    write(out / "duplicate_candidates.csv", csv_bytes(CANDIDATE_FIELDS, candidates))
    integrity_fields = (*MANIFEST_COLUMNS, "format", "exif_present", "exif_image_unique_id_present")
    write(out / "image_integrity.csv", csv_bytes(integrity_fields, rows))
    write(out / "audit_pre_freeze.json", json_bytes(audit))
    print(f"Audited {len(rows)} public images. Near-duplicate candidates awaiting review: {pending}.")
    if not freeze:
        return True

    for domain, details in audit["domains"].items():
        if details["published_counts"] != details["observed_counts"]:
            raise ValueError(f"{domain} source counts differ from the official release. Inspect audit_pre_freeze.json.")
        survived = {label.casefold() for label in details["valid_class_counts"]}
        if survived != set(details["published_counts"]):
            raise ValueError(f"{domain} lost an entire category during integrity or duplicate review")
    if pending:
        raise ValueError("Complete the near-duplicate review before freezing splits")

    assign_splits(rows, config)
    experiment_path = root / "configs/experiments.yaml"
    experiments = yaml.safe_load(experiment_path.read_text(encoding="utf-8"))
    subsets = adaptation_subsets(rows, config["split_seed"], experiments["adaptation"]["fractions"])
    validate(rows, config, subsets)
    assignments = ("image_id", "dataset", "split", "group_id")
    outputs = {
        "images.csv": csv_bytes(MANIFEST_COLUMNS, rows),
        "splits.csv": csv_bytes(assignments, [row for row in rows if row["split"]]),
        "duplicate_groups.json": json_bytes(groups),
        "adaptation_subsets.json": json_bytes(subsets),
        "sources.json": json_bytes(records),
    }
    manifest_dir = (root / MANIFEST).parent
    checksum_path = manifest_dir / "phase1_checksums.json"
    checksums = {name: digest(data) for name, data in outputs.items()}
    inputs = {
        "dataset_config": sha256(root / "configs/dataset.yaml"),
        "experiments_config": sha256(experiment_path),
        "near_duplicate_decisions": digest(csv_bytes(CANDIDATE_FIELDS, candidates)),
        "precautionary_split_links": digest(json_bytes(precautionary)),
    }
    checksum_data = json_bytes({"outputs": checksums, "inputs": inputs})
    previous_manifest = root / MANIFEST
    if checksum_path.exists():
        if (checksum_path.read_bytes() != checksum_data or
                any(not (manifest_dir / name).is_file() or sha256(manifest_dir / name) != checksum
                    for name, checksum in checksums.items())):
            raise ValueError("Frozen artifacts differ. Use a documented revision in a separate workspace.")
    else:
        for name, data in outputs.items():
            path = manifest_dir / name
            allowed = {data}
            if path == previous_manifest:
                allowed.update({b"", csv_bytes(MANIFEST_COLUMNS, [])})
            if path.exists() and path.read_bytes() not in allowed:
                raise ValueError(f"Existing artifact differs: {path}. Preserve it before a documented revision.")
        # Independent retries can finish identical files. Publish the checksum marker last.
        for name, data in outputs.items():
            write(manifest_dir / name, data)
        write(checksum_path, checksum_data)
    grids(root, rows, out, config["split_seed"])
    summary = summarize(rows, subsets, groups, candidates, unexpected)
    summary["checksums"] = checksums
    summary["leakage_validation"] = "PASS for exact duplicates and confirmed groups"
    write(out / "audit_frozen.json", json_bytes(summary))
    print(f"Public freeze verified. Manifest SHA-256: {checksums['images.csv']}")
    return True


def register_personal(root: Path, config: dict) -> bool:
    public_manifest = root / MANIFEST
    frozen = json.loads(public_manifest.with_name("phase1_checksums.json").read_text(encoding="utf-8"))
    if sha256(public_manifest) != frozen["outputs"]["images.csv"]:
        raise ValueError("Public manifest checksum does not match the frozen record")
    public, _ = discover(root, "trashnet", config)
    realwaste, _ = discover(root, "realwaste", config)
    public.extend(realwaste)
    current = {r["image_id"]: r["sha256"] for r in public}
    if current != {r["image_id"]: r["sha256"] for r in load_csv(public_manifest)}:
        raise ValueError("Public images differ from the frozen manifest")
    personal, unexpected = discover(root, "personal", config)
    # Compare against all public source photos, including public exclusions.
    candidates = near_duplicates(public + personal, focus_dataset="personal")
    confirmed, pending = review_candidates(candidates, root / "local/personal_duplicate_review.csv")
    write(root / "reports/phase1/personal_duplicate_candidates.csv",
          csv_bytes(CANDIDATE_FIELDS, candidates))
    if pending:
        raise ValueError(f"Resolve {pending} personal near-duplicate candidates before registration")
    group_rows(public + personal, confirmed)
    assign_splits(personal, config)
    validate(personal, config, {})
    target = public_manifest.with_name("personal_images.csv")
    data = csv_bytes(MANIFEST_COLUMNS, personal)
    write(target, data)
    supported = Counter(r["source_label"] for r in personal if r["split"] == "test")
    report = {
        "supported": dict(supported), "unsupported_or_ambiguous": sum(
            r["split"] == "unknown_test" for r in personal),
        "status": "PASS" if all(supported[label] >= 20 for label in config["classes"]) else "PARTIAL",
        "without_object_id": sum(not r["object_id"] for r in personal),
        "unexpected_files": unexpected, "manifest_sha256": digest(data),
    }
    write(root / "reports/phase1/personal_registration.json", json_bytes(report))
    print(f"Personal registration {report['status']}: {sum(supported.values())} supported test photos.")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("audit", "freeze", "register-personal"))
    args = parser.parse_args()
    config = yaml.safe_load((ROOT / "configs/dataset.yaml").read_text(encoding="utf-8"))
    try:
        (ROOT / "local").mkdir(exist_ok=True)
        with _locked(ROOT / "local/phase1.lock"):
            if args.action == "register-personal":
                register_personal(ROOT, config)
            else:
                audit_public(ROOT, config, freeze=args.action == "freeze")
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()

