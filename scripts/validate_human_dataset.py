"""Validate the labeled Human data splits before custom 11-class training."""

import argparse
import csv
import hashlib
import sys
from collections import defaultdict
from pathlib import Path

from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "val", "test")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
RECOMMENDED_MINIMUMS = {"train": 500, "val": 100, "test": 200}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=ROOT / "data" / "human_dataset")
    args = parser.parse_args()
    base = args.dataset_root.resolve()
    errors = []
    files = {}
    for split in SPLITS:
        folder = base / split
        if not folder.is_dir():
            errors.append(f"Missing split folder: {folder}")
            files[split] = []
            continue
        files[split] = sorted(
            path for path in folder.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        if not files[split]:
            errors.append(f"No supported image files found under {folder}")

    manifest_path = base / "groups.csv"
    rows = {}
    if not manifest_path.is_file():
        errors.append(f"Missing pseudonymous split manifest: {manifest_path}")
    else:
        try:
            with manifest_path.open(newline="", encoding="utf-8-sig") as source:
                reader = csv.DictReader(source)
                required = {"split", "filename", "person_group", "capture_group"}
                if not required.issubset(reader.fieldnames or []):
                    errors.append("groups.csv needs columns: split,filename,person_group,capture_group")
                else:
                    for line, row in enumerate(reader, start=2):
                        split = (row.get("split") or "").strip()
                        filename = (row.get("filename") or "").replace("\\", "/").strip()
                        person = (row.get("person_group") or "").strip()
                        capture = (row.get("capture_group") or "").strip()
                        key = f"{split}/{filename}" if not filename.startswith(f"{split}/") else filename
                        if split not in SPLITS or not person or not capture:
                            errors.append(f"Invalid split/group metadata on groups.csv line {line}")
                            continue
                        if key in rows:
                            errors.append(f"Duplicate manifest path: {key}")
                        rows[key] = (split, person, capture)
        except OSError as error:
            errors.append(f"Could not read groups.csv: {error}")

    file_keys = {}
    for split, paths in files.items():
        for path in paths:
            relative = path.relative_to(base).as_posix()
            file_keys[relative] = (split, path)
            try:
                with Image.open(path) as image:
                    image.verify()
                with Image.open(path) as image:
                    if image.width < 32 or image.height < 32:
                        errors.append(f"Image is smaller than 32x32: {relative}")
            except (OSError, UnidentifiedImageError) as error:
                errors.append(f"Unreadable image {relative}: {error}")

    for key in sorted(set(file_keys) - set(rows)):
        errors.append(f"Image missing from groups.csv: {key}")
    for key in sorted(set(rows) - set(file_keys)):
        errors.append(f"Manifest entry has no image: {key}")

    group_splits = {"person_group": defaultdict(set), "capture_group": defaultdict(set)}
    for split, person, capture in rows.values():
        group_splits["person_group"][person].add(split)
        group_splits["capture_group"][capture].add(split)
    for kind, groups in group_splits.items():
        for group, assigned_splits in groups.items():
            if len(assigned_splits) > 1:
                errors.append(f"{kind} {group!r} appears in more than one split: {sorted(assigned_splits)}")

    hashes = defaultdict(list)
    for split, paths in files.items():
        for path in paths:
            try:
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                hashes[digest].append((split, path.relative_to(base).as_posix()))
            except OSError as error:
                errors.append(f"Could not hash {path}: {error}")
    for matches in hashes.values():
        split_names = {split for split, _ in matches}
        if len(split_names) > 1:
            errors.append("Exact duplicate image crosses splits: " + ", ".join(name for _, name in matches))

    for split in SPLITS:
        count = len(files[split])
        print(f"{split}: {count} human images")
        minimum = RECOMMENDED_MINIMUMS[split]
        if count and count < minimum:
            print(f"  NOTE: {minimum} is a suggested starting minimum, not an accuracy guarantee.")
    if errors:
        print("Dataset validation failed:", file=sys.stderr)
        for error in errors:
            print(f"- {error}", file=sys.stderr)
        return 1
    print("Dataset structure, image files, manifest coverage, and exact split leakage checks passed.")
    print("Review person/capture grouping visually; this script cannot recognize the same person or scene across different photos.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
