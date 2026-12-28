"""
Step 1 - Data preparation
-------------------------
Splits the apple/orange images into training, validation and test sets.

Source : "Apple vs Orange Binary Classification" by kipshidze, Kaggle (MIT licence)
         https://www.kaggle.com/datasets/kipshidze/apple-vs-orange-binary-classification

What it does:
  1. Reads the images directly from the downloaded ZIP file.
  2. Finds images that look almost the same and keeps them together in one split,
     so the test set does not contain near-copies of training images (data leakage).
  3. Splits each class into 65% training, 15% validation and 20% test.

Usage:
  python prepare_data.py --zip path/to/apple-vs-orange.zip --out data
"""

import argparse
import csv
import io
import random
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

from PIL import Image

CLASSES = ("apple", "orange")                       # the two classes of this problem
SHARES = {"train": 0.65, "val": 0.15, "test": 0.20}  # size of each split
MAX_DIFFERENCE = 5                                  # hash bits that near-copies may differ by
SEED = 42                                           # fixed seed: the split is always the same


def image_hash(image):
    """Return a 64-bit 'difference hash'; similar pictures get similar hashes."""
    small = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    pixels = list(small.tobytes())
    bits = 0
    for row in range(8):
        for column in range(8):
            left, right = pixels[row * 9 + column], pixels[row * 9 + column + 1]
            bits = (bits << 1) | (left > right)
    return bits


def group_near_copies(items):
    """Put images with almost the same hash into the same group."""
    groups = []
    for item in items:
        matches = [g for g in groups
                   if any((item["hash"] ^ other["hash"]).bit_count() <= MAX_DIFFERENCE for other in g)]
        merged = [item]
        for group in matches:                       # the item may connect several groups
            merged = group + merged
            groups.remove(group)
        groups.append(merged)
    return groups


def main():
    parser = argparse.ArgumentParser(description="Prepare the apple/orange dataset")
    parser.add_argument("--zip", required=True, type=Path, help="path to the downloaded ZIP")
    parser.add_argument("--out", default=Path("data"), type=Path, help="output folder")
    args = parser.parse_args()

    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"Folder '{args.out}' is not empty. Remove or rename it first.")

    rng = random.Random(SEED)
    counts, rows, sizes = Counter(), [], Counter()

    with zipfile.ZipFile(args.zip) as archive:
        for label in CLASSES:
            # Read every image of this class
            items = []
            for info in archive.infolist():
                path = PurePosixPath(info.filename)
                if info.is_dir() or path.parent.name != label:
                    continue
                data = archive.read(info)
                with Image.open(io.BytesIO(data)) as image:
                    sizes[f"{image.width}x{image.height} {image.mode}"] += 1
                    items.append({"name": path.name, "data": data, "hash": image_hash(image)})

            # Shuffle the groups and fill test, then validation, then training
            groups = group_near_copies(items)
            near_copies = sum(len(g) for g in groups if len(g) > 1)
            print(f"{label}: {len(items)} images, {near_copies} of them have a near-copy")
            rng.shuffle(groups)
            targets = {s: round(len(items) * SHARES[s]) for s in ("test", "val")}
            for number, group in enumerate(groups):
                split = next((s for s in ("test", "val")
                              if counts[(s, label)] + len(group) <= targets[s]), "train")
                folder = args.out / split / label
                folder.mkdir(parents=True, exist_ok=True)
                for item in group:
                    (folder / item["name"]).write_bytes(item["data"])   # exact copy
                    counts[(split, label)] += 1
                    rows.append((split, label, f"{label}_{number:03d}", item["name"]))

    # Save the list of images, so the split can be checked by anyone
    with open(args.out / "split_list.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("split", "class", "group", "file"))
        writer.writerows(sorted(rows))

    # Print a summary
    print("Image types:", dict(sizes))
    print(f"{'split':<8}{'apple':>8}{'orange':>8}{'total':>8}")
    for split in SHARES:
        apple, orange = counts[(split, "apple")], counts[(split, "orange")]
        print(f"{split:<8}{apple:>8}{orange:>8}{apple + orange:>8}")
    seen = {}
    for split, _, group, _ in rows:
        seen.setdefault(group, set()).add(split)
    print("Near-copy groups found in more than one split:", sum(len(s) > 1 for s in seen.values()))


if __name__ == "__main__":
    main()
