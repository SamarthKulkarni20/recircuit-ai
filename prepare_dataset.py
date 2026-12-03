
from pathlib import Path
from collections import defaultdict, Counter
import hashlib
import shutil
import csv
import re
import yaml

ROOT = Path(__file__).resolve().parent

SOURCE = ROOT / "data/raw/primary/fine"
DEST = ROOT / "data/processed/primary_clean"
REPORTS = ROOT / "reports"

SPLITS = ["test", "val", "train"]

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}

# Prevent accidental overwriting
if DEST.exists():
    raise SystemExit(
        f"Destination already exists: {DEST}"
    )

REPORTS.mkdir(exist_ok=True)

with open(SOURCE / "data.yaml", encoding="utf-8") as f:
    config = yaml.safe_load(f)

records = []
board_splits = defaultdict(set)
hash_groups = defaultdict(list)

print("Scanning primary dataset...")

for split in SPLITS:

    image_dir = SOURCE / "images" / split
    label_dir = SOURCE / "labels" / split

    for image in sorted(image_dir.iterdir()):

        if image.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        label = label_dir / f"{image.stem}.txt"

        if not label.exists():
            raise RuntimeError(f"Missing label: {label}")

        # Remove tile coordinates
        board = re.sub(
            r"_x\d+_y\d+$", "", image.stem
        )

        # Remove dataset source prefix
        if "__" in board:
            board = board.split("__", 1)[1]

        board = board.lower()

        digest = hashlib.sha256(
            image.read_bytes()
        ).hexdigest()

        record = {
            "image": image,
            "label": label,
            "split": split,
            "board": board,
            "hash": digest
        }

        records.append(record)
        board_splits[board].add(split)
        hash_groups[digest].append(record)


# Identify preferred split for each board.
# Preserve test first, validation second, training last.

preferred_split = {}

for board, splits in board_splits.items():

    for split in SPLITS:

        if split in splits:
            preferred_split[board] = split
            break


# Create processed dataset directories

for split in SPLITS:

    (DEST / "images" / split).mkdir(
        parents=True, exist_ok=True
    )

    (DEST / "labels" / split).mkdir(
        parents=True, exist_ok=True
    )


seen_hashes = set()
kept_boards = defaultdict(set)
kept_counts = Counter()
removed_counts = Counter()
class_counts = defaultdict(Counter)

manifest = []

print("Cleaning and copying dataset...")

for record in records:

    image = record["image"]
    label = record["label"]
    split = record["split"]
    board = record["board"]
    digest = record["hash"]

    reason = ""

    # Exclude potentially overlapping board groups
    # from lower-priority splits.

    if split != preferred_split[board]:

        reason = "potential_board_leakage"

    # Remove exact image duplicates.

    elif digest in seen_hashes:

        reason = "exact_duplicate"

    if reason:

        removed_counts[reason] += 1

        manifest.append([
            image.name,
            split,
            board,
            "excluded",
            reason
        ])

        continue

    shutil.copy2(
        image,
        DEST / "images" / split / image.name
    )

    shutil.copy2(
        label,
        DEST / "labels" / split / label.name
    )

    seen_hashes.add(digest)
    kept_boards[board].add(split)
    kept_counts[split] += 1

    for line in label.read_text(
        encoding="utf-8-sig"
    ).splitlines():

        if line.strip():

            class_id = int(line.split()[0])
            class_counts[split][class_id] += 1

    manifest.append([
        image.name,
        split,
        board,
        "retained",
        ""
    ])


# Create YOLO configuration

clean_config = {
    "path": str(DEST.resolve()),
    "train": "images/train",
    "val": "images/val",
    "test": "images/test",
    "nc": config["nc"],
    "names": config["names"]
}

with open(
    DEST / "data.yaml",
    "w",
    encoding="utf-8"
) as f:

    yaml.safe_dump(
        clean_config,
        f,
        sort_keys=False
    )


# Preserve dataset attribution

for filename in ["README.md", "LICENSE.md"]:

    original = SOURCE.parent / filename

    if original.exists():
        shutil.copy2(original, DEST / filename)


# Save cleaning manifest

manifest_path = REPORTS / "cleaning_manifest.csv"

with open(
    manifest_path,
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "filename",
        "original_split",
        "normalized_board",
        "status",
        "reason"
    ])

    writer.writerows(manifest)


# Check final split integrity

remaining_leakage = sum(
    len(splits) > 1
    for splits in kept_boards.values()
)

assert remaining_leakage == 0

assert sum(kept_counts.values()) == len(seen_hashes)

assert (
    sum(kept_counts.values())
    + sum(removed_counts.values())
    == len(records)
)


# Generate summary report

summary = []

def log(message=""):
    print(message)
    summary.append(str(message))


log("\n===== DATASET CLEANING SUMMARY =====")

log(f"Original images: {len(records)}")

log("\nRetained images:")

for split in ["train", "val", "test"]:
    log(f"  {split}: {kept_counts[split]}")

log(f"\nTotal retained: {sum(kept_counts.values())}")

log("\nExcluded images:")

for reason, count in removed_counts.items():
    log(f"  {reason}: {count}")

log(f"\nTotal excluded: {sum(removed_counts.values())}")

log(f"Remaining normalized board leakage: {remaining_leakage}")

log("Remaining exact duplicate images: 0")

log("\n===== FINAL CLASS DISTRIBUTION =====")

names = config["names"]

if isinstance(names, list):
    names = dict(enumerate(names))

log(
    f"{'Class':<25}"
    f"{'Train':>10}"
    f"{'Val':>10}"
    f"{'Test':>10}"
)

for cls, name in names.items():

    log(
        f"{name:<25}"
        f"{class_counts['train'][cls]:>10}"
        f"{class_counts['val'][cls]:>10}"
        f"{class_counts['test'][cls]:>10}"
    )

    for split in ["train", "val", "test"]:

        if class_counts[split][cls] == 0:
            log(f"WARNING: {name} absent from {split}")


log(f"\nCleaned dataset: {DEST}")
log(f"Cleaning manifest: {manifest_path}")

report_path = REPORTS / "dataset_cleaning.txt"

report_path.write_text(
    "\n".join(summary),
    encoding="utf-8"
)

print(f"\nReport saved to: {report_path}")
print("DATASET PREPARATION COMPLETE")
