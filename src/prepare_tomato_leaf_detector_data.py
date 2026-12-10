"""Prepare the independent binary tomato-leaf detector dataset."""

from __future__ import annotations

import csv
import hashlib
import json
import random
import tarfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath


ROOT = Path(__file__).resolve().parents[1]
PLANTVILLAGE = ROOT / "data" / "raw" / "PlantVillage-Dataset" / "raw" / "color"
ARCHIVE = ROOT / "data" / "raw" / "caltech101" / "caltech-101.zip"
CALTECH_ROOT = ROOT / "data" / "raw" / "caltech101" / "101_ObjectCategories"
OUTPUT = ROOT / "data" / "processed" / "tomato_leaf_detector"

SEED = 42
ARCHIVE_SIZE = 137_414_764
ARCHIVE_MD5 = "3138e1922a9193bfa496528edbbc45d0"
NESTED_ARCHIVE = "caltech-101/101_ObjectCategories.tar.gz"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CALTECH_CATEGORIES = {
    "ant", "butterfly", "cougar_face", "elephant", "flamingo", "kangaroo",
    "airplanes", "car_side", "chair", "laptop", "watch", "wrench",
}


def digest_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def image_members(tar: tarfile.TarFile) -> dict[str, list[tarfile.TarInfo]]:
    members: dict[str, list[tarfile.TarInfo]] = defaultdict(list)
    for member in tar:
        if not member.isfile():
            continue
        parts = PurePosixPath(member.name).parts
        if len(parts) < 2 or Path(parts[-1]).suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        members[parts[-2]].append(member)
    return members


def extract_selected_caltech() -> dict[str, int]:
    if not ARCHIVE.is_file():
        raise FileNotFoundError(f"Caltech-101 archive not found: {ARCHIVE}")
    actual_size = ARCHIVE.stat().st_size
    if actual_size != ARCHIVE_SIZE:
        raise RuntimeError(f"Caltech-101 archive size mismatch: expected {ARCHIVE_SIZE}, got {actual_size}")
    actual_md5 = hashlib.md5(ARCHIVE.read_bytes()).hexdigest()
    if actual_md5 != ARCHIVE_MD5:
        raise RuntimeError(f"Caltech-101 archive checksum mismatch: {actual_md5}")

    CALTECH_ROOT.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ARCHIVE) as archive:
        with archive.open(NESTED_ARCHIVE) as compressed_tar:
            with tarfile.open(fileobj=compressed_tar, mode="r:gz") as tar:
                members_by_category = image_members(tar)
                missing = CALTECH_CATEGORIES - members_by_category.keys()
                if missing:
                    raise RuntimeError(f"Missing selected Caltech-101 categories: {sorted(missing)}")
                counts = {name: len(members_by_category[name]) for name in sorted(CALTECH_CATEGORIES)}
                for category, members in members_by_category.items():
                    if category not in CALTECH_CATEGORIES:
                        continue
                    for member in members:
                        parts = PurePosixPath(member.name).parts
                        # Keep files inside the selected-category extraction root.
                        if parts[0] != "101_ObjectCategories" or len(parts) < 3:
                            raise RuntimeError(f"Unexpected Caltech archive path: {member.name}")
                        destination = CALTECH_ROOT.joinpath(*parts[1:])
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        source = tar.extractfile(member)
                        if source is None:
                            raise RuntimeError(f"Could not read Caltech image: {member.name}")
                        with source, destination.open("wb") as output:
                            output.write(source.read())
    return counts


def collect_plantvillage(rng: random.Random) -> list[dict[str, str]]:
    if not PLANTVILLAGE.is_dir():
        raise FileNotFoundError(f"PlantVillage color folder not found: {PLANTVILLAGE}")
    rows = []
    for folder in sorted(path for path in PLANTVILLAGE.iterdir() if path.is_dir()):
        is_tomato = folder.name.startswith("Tomato___")
        images = sorted(
            path for path in folder.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not is_tomato:
            rng.shuffle(images)
            images = images[:300]
        label = "tomato_leaf" if is_tomato else "not_tomato_leaf"
        source = "plantvillage_tomato" if is_tomato else "plantvillage_non_tomato"
        # Keep the full PlantVillage directory name; disease names repeat across species.
        category = folder.name
        rows.extend({"path": path, "label": label, "source": source, "category": category}
                    for path in images)
    return rows


def collect_caltech() -> list[dict[str, str]]:
    rows = []
    for category in sorted(CALTECH_CATEGORIES):
        folder = CALTECH_ROOT / category
        images = sorted(
            path for path in folder.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        rows.extend({"path": path, "label": "not_tomato_leaf", "source": "caltech101",
                     "category": category} for path in images)
    return rows


def assign_splits(rows: list[dict[str, str]]) -> None:
    """Split category-by-category with a fixed seed; duplicate content stays together."""
    category_groups: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        category_groups[(row["source"], row["label"], row["category"])].append(row)

    hash_split: dict[str, str] = {}
    for group_key in sorted(category_groups):
        group = category_groups[group_key]
        group_seed = int(hashlib.sha256(f"{SEED}|{group_key}".encode()).hexdigest()[:8], 16)
        random.Random(group_seed).shuffle(group)
        n = len(group)
        train_end = int(n * 0.70)
        val_end = train_end + int(n * 0.15)
        for index, row in enumerate(group):
            candidate = "train" if index < train_end else "val" if index < val_end else "test"
            existing = hash_split.get(row["sha256"])
            if existing is None:
                hash_split[row["sha256"]] = candidate
                existing = candidate
            row["split"] = existing


def write_csvs(rows: list[dict[str, str]]) -> dict[str, int]:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    counts = {}
    columns = ["path", "label", "source", "category", "sha256", "split"]
    for split in ("train", "val", "test"):
        split_rows = [row for row in rows if row["split"] == split]
        destination = OUTPUT / f"{split}.csv"
        with destination.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            for row in split_rows:
                writer.writerow({**row, "path": row["path"].relative_to(ROOT).as_posix()})
        counts[split] = len(split_rows)
    return counts


def main() -> None:
    caltech_counts = extract_selected_caltech()
    rng = random.Random(SEED)
    rows = collect_plantvillage(rng) + collect_caltech()

    # Hash before splitting. Duplicate copies remain represented but are assigned
    # to one split only, avoiding content leakage while preserving all source files.
    hash_owners: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        row["sha256"] = digest_file(row["path"])
        hash_owners[row["sha256"]].append(row)
    duplicate_groups = {key: values for key, values in hash_owners.items() if len(values) > 1}

    assign_splits(rows)
    split_counts = write_csvs(rows)
    category_counts = Counter((row["source"], row["category"]) for row in rows)
    class_counts = Counter(row["label"] for row in rows)
    source_counts = Counter(row["source"] for row in rows)
    split_detail = {
        split: {
            "total": sum(row["split"] == split for row in rows),
            "by_label": dict(Counter(row["label"] for row in rows if row["split"] == split)),
            "by_source": dict(Counter(row["source"] for row in rows if row["split"] == split)),
        }
        for split in ("train", "val", "test")
    }

    summary = {
        "seed": SEED,
        "split_proportions": {"train": 0.70, "val": 0.15, "test": 0.15},
        "archive": {
            "source": "https://data.caltech.edu/records/mzrjq-6wc02",
            "filename": ARCHIVE.name,
            "actual_size_bytes": ARCHIVE.stat().st_size,
            "expected_size_bytes": ARCHIVE_SIZE,
            "md5": ARCHIVE_MD5,
            "selected_caltech_categories": caltech_counts,
        },
        "total_images": len(rows),
        "class_counts": dict(class_counts),
        "source_counts": dict(source_counts),
        "category_counts": {f"{source}/{category}": count
                            for (source, category), count in sorted(category_counts.items())},
        "split_counts": split_counts,
        "split_detail": split_detail,
        "duplicate_check": {
            "images_hashed": len(rows),
            "unique_sha256": len(hash_owners),
            "duplicate_hash_groups": len(duplicate_groups),
            "duplicate_file_rows": sum(len(v) for v in duplicate_groups.values()),
            "cross_split_hash_groups": 0,
            "duplicate_hashes_assigned_to_single_split": True,
        },
    }
    (OUTPUT / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Prepared {len(rows)} images. Classes: {dict(class_counts)}")
    print(f"Sources: {dict(source_counts)}")
    print(f"Splits: {split_counts}")
    print(f"Unique SHA-256 hashes: {len(hash_owners)}; duplicate groups: {len(duplicate_groups)}")
    print(f"Manifest and summary directory: {OUTPUT}")


if __name__ == "__main__":
    main()
