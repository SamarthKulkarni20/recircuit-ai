
from pathlib import Path
from collections import Counter, defaultdict
from PIL import Image
import hashlib
import math
import re
import yaml

ROOT = Path(__file__).resolve().parent
REPORT_DIR = ROOT / "reports"
REPORT_DIR.mkdir(exist_ok=True)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

DATASETS = {
    "primary": ROOT / "data/raw/primary/fine",
    "supplementary": ROOT / "data/raw/supplementary"
}

report = []
all_hashes = defaultdict(list)


def log(message=""):
    print(message)
    report.append(str(message))


def validate_dataset(name, root):

    log("\n" + "=" * 60)
    log(f"DATASET: {name.upper()}")
    log("=" * 60)

    with open(root / "data.yaml", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    names = config["names"]

    if isinstance(names, list):
        names = dict(enumerate(names))

    class_counts = {}
    board_splits = defaultdict(set)
    image_sizes = Counter()
    total_issues = Counter()
    total_images = 0

    for split in ["train", "val", "test"]:

        if name == "primary":
            image_dir = root / "images" / split
            label_dir = root / "labels" / split
        else:
            folder = "valid" if split == "val" else split
            image_dir = root / folder / "images"
            label_dir = root / folder / "labels"

        log(f"\n--- {split.upper()} ---")

        if not image_dir.is_dir() or not label_dir.is_dir():
            log("ERROR: Missing split directory")
            total_issues["missing_split"] += 1
            continue

        images = sorted(
            p for p in image_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )

        labels = sorted(label_dir.glob("*.txt"))

        image_stems = {p.stem for p in images}
        label_stems = {p.stem for p in labels}

        issues = Counter()
        counts = Counter()

        issues["missing_labels"] = len(image_stems - label_stems)
        issues["orphan_labels"] = len(label_stems - image_stems)
        issues["duplicate_image_stems"] = len(images) - len(image_stems)

        total_images += len(images)

        for img in images:

            try:
                with Image.open(img) as im:
                    image_sizes[im.size] += 1
                    im.verify()

                with Image.open(img) as im:
                    im.load()

                digest = hashlib.sha256(img.read_bytes()).hexdigest()

                all_hashes[digest].append(
                    (name, split, img.name)
                )

            except Exception:
                issues["image_read_errors"] += 1

            if name == "primary":
                board = re.sub(
                    r"_x\d+_y\d+$", "", img.stem
                )
                board_splits[board].add(split)

        for label in labels:

            try:
                lines = label.read_text(
                    encoding="utf-8-sig"
                ).splitlines()

            except Exception:
                issues["unreadable_labels"] += 1
                continue

            lines = [line for line in lines if line.strip()]

            if not lines:
                issues["empty_labels"] += 1

            seen = set()

            for line in lines:

                parts = line.split()

                if len(parts) != 5:
                    issues["invalid_format"] += 1
                    continue

                try:
                    cls = int(parts[0])
                    x, y, w, h = map(float, parts[1:])
                except ValueError:
                    issues["invalid_values"] += 1
                    continue

                if cls not in names:
                    issues["invalid_class_ids"] += 1
                    continue

                if not all(
                    math.isfinite(v) for v in (x, y, w, h)
                ):
                    issues["invalid_coordinates"] += 1
                    continue

                if not (
                    0 <= x <= 1 and
                    0 <= y <= 1 and
                    0 < w <= 1 and
                    0 < h <= 1
                ):
                    issues["invalid_coordinates"] += 1
                    continue

                box = (cls, x, y, w, h)

                if box in seen:
                    issues["duplicate_annotations"] += 1

                seen.add(box)

                tolerance = 0.0001

                if (
                    x - w / 2 < -tolerance or
                    y - h / 2 < -tolerance or
                    x + w / 2 > 1 + tolerance or
                    y + h / 2 > 1 + tolerance
                ):
                    issues["out_of_bounds_boxes"] += 1

                counts[cls] += 1

        class_counts[split] = counts
        total_issues.update(issues)

        log(f"Images: {len(images)}")
        log(f"Labels: {len(labels)}")
        log(f"Annotations: {sum(counts.values())}")

        log("Validation findings:")

        for issue, count in sorted(issues.items()):
            log(f"  {issue}: {count}")

    log("\nCLASS DISTRIBUTION")
    log(f"{'Class':<25}{'Train':>10}{'Val':>10}{'Test':>10}{'Total':>10}")

    for cls, class_name in names.items():

        train = class_counts.get("train", {}).get(cls, 0)
        val = class_counts.get("val", {}).get(cls, 0)
        test = class_counts.get("test", {}).get(cls, 0)

        log(
            f"{class_name:<25}"
            f"{train:>10}{val:>10}{test:>10}"
            f"{train + val + test:>10}"
        )

    log("\nIMAGE DIMENSIONS")

    for size, count in image_sizes.most_common(10):
        log(f"{size}: {count}")

    log("\nTOTAL VALIDATION FINDINGS")

    for issue, count in sorted(total_issues.items()):
        log(f"{issue}: {count}")

    log(f"\nTotal images: {total_images}")

    if name == "primary":

        leakage = {
            board: splits
            for board, splits in board_splits.items()
            if len(splits) > 1
        }

        log("\nBOARD-LEVEL SPLIT CHECK")
        log(f"Unique board identifiers: {len(board_splits)}")
        log(f"Boards appearing in multiple splits: {len(leakage)}")

        for board, splits in list(leakage.items())[:10]:
            log(f"  {board}: {sorted(splits)}")


for name, root in DATASETS.items():
    validate_dataset(name, root)


log("\n" + "=" * 60)
log("EXACT IMAGE DUPLICATE CHECK")
log("=" * 60)

duplicates = [
    entries for entries in all_hashes.values()
    if len(entries) > 1
]

cross_split = [
    entries for entries in duplicates
    if len({entry[1] for entry in entries}) > 1
]

cross_dataset = [
    entries for entries in duplicates
    if len({entry[0] for entry in entries}) > 1
]

log(f"Exact duplicate image groups: {len(duplicates)}")
log(f"Cross-split duplicate groups: {len(cross_split)}")
log(f"Cross-dataset duplicate groups: {len(cross_dataset)}")

for entries in duplicates[:10]:
    log(str(entries))

log("\nVALIDATION COMPLETED")

report_path = REPORT_DIR / "dataset_validation.txt"

report_path.write_text(
    "\n".join(report),
    encoding="utf-8"
)

print(f"\nReport saved to: {report_path}")
