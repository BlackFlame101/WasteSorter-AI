"""Assign deterministic class-stratified splits without breaking related groups."""

import random
from collections import defaultdict


def strata(rows: list[dict]) -> dict:
    result = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row["status"] == "valid":
            key = (row["dataset"], row["source_label"].casefold())
            result[key][row["group_id"] or row["image_id"]].append(row)
    return result


def assign_splits(rows: list[dict], config: dict) -> None:
    rng = random.Random(config["split_seed"])
    for (dataset, _), groups in sorted(strata(rows).items()):
        items = list(sorted(groups.items()))
        kind = items[0][1][0]["label_kind"]
        if dataset == "personal":
            key = "split" if kind == "supported" else "unsupported_split"
            for _, group in items:
                for row in group:
                    row["split"] = config["personal"][key]
            continue
        ratios = config[dataset if kind == "supported" else "unknown"]["splits"]
        names = tuple(ratios)
        size = sum(map(len, groups.values()))
        targets = {name: size * ratios[name] for name in names}
        used = dict.fromkeys(names, 0)
        rng.shuffle(items)
        items.sort(key=lambda item: -len(item[1]))
        for _, group in items:
            # Choose the placement that minimizes squared deviation from target counts.
            split = max(names, key=lambda name: targets[name] - used[name])
            used[split] += len(group)
            for row in group:
                row["split"] = split


def adaptation_subsets(rows: list[dict], seed: int, fractions: list[float]) -> dict:
    pool = [row for row in rows if row["dataset"] == "realwaste" and row["split"] == "adaptation"]
    rng = random.Random(seed)
    subsets = {str(fraction): [] for fraction in fractions}
    for _, groups in sorted(strata(pool).items()):
        ordered = [group for _, group in sorted(groups.items())]
        rng.shuffle(ordered)
        prefix_sizes = [0]
        for group in ordered:
            prefix_sizes.append(prefix_sizes[-1] + len(group))
        lower = 0
        for fraction in fractions:
            goal = prefix_sizes[-1] * fraction
            lower = min(range(max(1, lower), len(prefix_sizes)),
                        key=lambda index: (abs(prefix_sizes[index] - goal), index))
            subsets[str(fraction)].extend(row["image_id"] for group in ordered[:lower] for row in group)
    return {fraction: sorted(ids) for fraction, ids in subsets.items()}


def validate(rows: list[dict], config: dict, subsets: dict) -> None:
    if len({row["image_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate image IDs")
    locations = {}
    adaptation = defaultdict(set)
    for row in rows:
        if row["status"] != "valid":
            if row["split"]:
                raise ValueError("Invalid image assigned to a split")
            continue
        domain, kind, split = row["dataset"], row["label_kind"], row["split"]
        if domain == "personal":
            allowed = {config["personal"]["split" if kind == "supported" else "unsupported_split"]}
        else:
            allowed = config[domain if kind == "supported" else "unknown"]["splits"]
        if split not in allowed or (kind == "supported") != isinstance(row["class_id"], int):
            raise ValueError(f"Invalid assignment: {row['relative_path']}")

        for field in ("sha256", "group_id", "object_id"):
            if row[field]:
                key = field, row[field]
                if locations.setdefault(key, (domain, split)) != (domain, split):
                    raise ValueError(f"Cross-split or cross-dataset leakage: {field} {row[field]}")
        if domain == "realwaste" and split == "adaptation":
            adaptation[row["group_id"] or row["image_id"]].add(row["image_id"])
    all_ids = set().union(*adaptation.values())
    previous = set()
    for _, ids in sorted(subsets.items(), key=lambda item: float(item[0])):
        current = set(ids)
        if len(current) != len(ids) or not previous <= current <= all_ids:
            raise ValueError("Adaptation subsets are not nested inside the RealWaste adaptation pool")
        if any(group & current and not group <= current for group in adaptation.values()):
            raise ValueError("Adaptation subset splits a related group")
        previous = current

