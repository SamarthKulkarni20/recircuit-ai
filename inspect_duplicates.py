
from pathlib import Path
from collections import defaultdict
import hashlib
import re

ROOT = Path(__file__).resolve().parent

PRIMARY = ROOT / "data/raw/primary/fine"
SUPPLEMENTARY = ROOT / "data/raw/supplementary"

REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)

hashes = defaultdict(list)
boards = defaultdict(list)
report = []


def log(message=""):
    print(message)
    report.append(str(message))


for split in ["train", "val", "test"]:

    primary_dir = PRIMARY / "images" / split

    supplementary_split = "valid" if split == "val" else split

    supplementary_dir = (
        SUPPLEMENTARY / supplementary_split / "images"
    )

    for dataset, directory in [
        ("primary", primary_dir),
        ("supplementary", supplementary_dir)
    ]:

        for image in sorted(directory.iterdir()):

            if image.suffix.lower() not in {
                ".jpg", ".jpeg", ".png", ".webp", ".bmp"
            }:
                continue

            digest = hashlib.sha256(
                image.read_bytes()
            ).hexdigest()

            hashes[digest].append(
                (dataset, split, image)
            )

            if dataset == "primary":

                board = re.sub(
                    r"_x\d+_y\d+$", "", image.stem
                )

                # Remove source prefix
                if "__" in board:
                    board = board.split("__", 1)[1]

                board = board.lower()

                boards[board].append(
                    (split, image.name)
                )


log("===== DUPLICATE IMAGE GROUPS =====")

duplicate_groups = [
    entries for entries in hashes.values()
    if len(entries) > 1
]

log(f"Total duplicate groups: {len(duplicate_groups)}")

for i, entries in enumerate(duplicate_groups, 1):

    splits = {entry[1] for entry in entries}

    log(f"\nGroup {i}")

    if len(splits) > 1:
        log("WARNING: CROSS-SPLIT DUPLICATE")

    for dataset, split, image in entries:
        log(f"  {dataset} | {split} | {image.name}")


log("\n===== NORMALIZED BOARD CHECK =====")

affected_boards = {}

for board, entries in boards.items():

    splits = {entry[0] for entry in entries}

    if len(splits) > 1:
        affected_boards[board] = entries

log(f"Unique normalized board IDs: {len(boards)}")
log(f"Potential cross-split boards: {len(affected_boards)}")

for board, entries in sorted(affected_boards.items()):

    log(f"\nBoard: {board}")

    for split, filename in entries:
        log(f"  {split}: {filename}")


log("\n===== MALFORMED SUPPLEMENTARY LABELS =====")

for split in ["train", "valid", "test"]:

    label_dir = SUPPLEMENTARY / split / "labels"

    for label in sorted(label_dir.glob("*.txt")):

        lines = label.read_text(
            encoding="utf-8-sig"
        ).splitlines()

        for line_number, line in enumerate(lines, 1):

            if not line.strip():
                continue

            if len(line.split()) != 5:

                log(f"\nFile: {label.name}")
                log(f"Split: {split}")
                log(f"Line: {line_number}")
                log(f"Content: {line}")


output = REPORTS / "duplicate_analysis.txt"

output.write_text(
    "\n".join(report),
    encoding="utf-8"
)

print(f"\nReport saved to: {output}")
