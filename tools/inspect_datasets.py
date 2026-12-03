"""Inspect the primary and supplementary PCB component datasets.

This script only reads metadata and archive contents. It does not extract the
primary ZIP, modify dataset files, merge datasets, or train a model.

Run from the project root:

    python tools/inspect_datasets.py
"""

from __future__ import annotations

import hashlib
import re
import struct
import zipfile
from collections import Counter, defaultdict
from pathlib import Path


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
LABEL_EXTENSION = ".txt"
PRIMARY_LABEL_SAMPLE = 10
# JPEG size markers sat inside this prefix for every primary image checked.
HEADER_READ_BYTES = 65536
TILE_NAME = re.compile(r"^(?P<prefix>.+)_x(?P<x>-?\d+)_y(?P<y>-?\d+)$")


def project_root() -> Path:
    """Locate the project root from this file or the current directory."""
    candidates = [Path(__file__).resolve().parent.parent, Path.cwd()]
    for candidate in candidates:
        if (candidate / "data" / "raw").is_dir():
            return candidate
    return candidates[0]


def load_yaml(path: Path) -> dict:
    """Load a dataset YAML file."""
    return _load_yaml_text(path.read_text(encoding="utf-8"), str(path))


def _load_yaml_text(text: str, source: str = "YAML text") -> dict:
    """Load dataset YAML from text.

    PyYAML is used when it is already installed. A small fallback parser covers
    the flat files in this project so the inspection does not require a new
    package install.
    """
    try:
        import yaml  # type: ignore
    except ImportError:
        return _parse_simple_yaml(text)

    loaded = yaml.safe_load(text)
    if not isinstance(loaded, dict):
        raise ValueError(f"{source} did not contain a YAML mapping")
    return loaded


def _parse_simple_yaml(text: str) -> dict:
    """Parse the simple dataset YAML files shipped with this project."""
    data: dict = {}
    names_list: list[str] | None = None
    names_map: dict[int, str] = {}
    nested: dict | None = None
    nested_key: str | None = None
    mode: str | None = None

    for raw_line in text.splitlines():
        if not raw_line.strip() or raw_line.lstrip().startswith("#"):
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" "))
        line = raw_line.strip()

        if indent == 0 and line.endswith(":") and ": " not in line:
            key = line[:-1]
            if key == "names":
                mode = "names"
                names_list = []
                names_map = {}
                nested = None
                nested_key = None
            else:
                mode = "nested"
                nested_key = key
                nested = {}
                data[key] = nested
            continue

        if mode == "names" and indent > 0:
            if line.startswith("- "):
                assert names_list is not None
                names_list.append(_yaml_scalar(line[2:]))
            else:
                key, value = line.split(":", 1)
                names_map[int(key.strip())] = _yaml_scalar(value.strip())
            continue

        if mode == "nested" and indent > 0 and nested is not None:
            key, value = line.split(":", 1)
            nested[key.strip()] = _yaml_scalar(value.strip())
            continue

        mode = None
        nested = None
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        data[key.strip()] = _yaml_scalar(value.strip())

    if names_list:
        data["names"] = names_list
    elif names_map:
        data["names"] = [names_map[index] for index in sorted(names_map)]
    return data


def _yaml_scalar(value: str):
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        value = value[1:-1]
    if value in {".", ""}:
        return value
    try:
        return int(value)
    except ValueError:
        return value


def class_names(metadata: dict) -> list[str]:
    names = metadata.get("names", [])
    if isinstance(names, dict):
        return [str(names[key]) for key in sorted(names, key=lambda item: int(item))]
    if isinstance(names, list):
        return [str(name) for name in names]
    raise ValueError(f"Unsupported names field: {type(names).__name__}")


def is_image(path: str) -> bool:
    return Path(path).suffix.lower() in IMAGE_EXTENSIONS


def is_label(path: str) -> bool:
    return Path(path).suffix.lower() == LABEL_EXTENSION


def stem_key(path: str) -> str:
    """Pair images and labels by filename stem, ignoring the parent folder."""
    return Path(path).stem.lower()


def split_name(path: str) -> str:
    """Return train, val/valid, or test when the path contains that folder."""
    parts = path.replace("\\", "/").lower().split("/")
    for part in parts:
        if part in {"train", "valid", "val", "test"}:
            return part
    return "(no split)"


def jpeg_size(header: bytes) -> tuple[int, int] | None:
    """Return (width, height) from a JPEG header, or None if not found."""
    if len(header) < 4 or header[0:2] != b"\xff\xd8":
        return None
    index = 2
    sof_markers = {
        0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7,
        0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF,
    }
    while index + 9 < len(header):
        if header[index] != 0xFF:
            index += 1
            continue
        while index < len(header) and header[index] == 0xFF:
            index += 1
        if index >= len(header):
            break
        marker = header[index]
        index += 1
        if marker in sof_markers:
            height, width = struct.unpack(">HH", header[index + 3:index + 7])
            return width, height
        if marker in {0xD8, 0xD9} or 0xD0 <= marker <= 0xD7:
            continue
        if index + 2 > len(header):
            break
        segment_length = struct.unpack(">H", header[index:index + 2])[0]
        index += segment_length
    return None


def image_size(header: bytes, suffix: str) -> tuple[int, int] | None:
    suffix = suffix.lower()
    if suffix in {".jpg", ".jpeg"}:
        return jpeg_size(header)
    if suffix == ".png" and header.startswith(b"\x89PNG\r\n\x1a\n") and len(header) >= 24:
        width, height = struct.unpack(">II", header[16:24])
        return width, height
    return None


def summarize_label_text(text: str, class_count: int | None) -> dict:
    """Validate one YOLO label file. Coordinates are normalized."""
    boxes = 0
    empty_lines = 0
    malformed = 0
    out_of_range_class = 0
    out_of_range_coord = 0
    class_ids: Counter[int] = Counter()
    samples: list[str] = []
    malformed_examples: list[str] = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            empty_lines += 1
            continue
        parts = line.split()
        if len(parts) != 5:
            malformed += 1
            if len(malformed_examples) < 2:
                malformed_examples.append(line)
            continue
        try:
            class_id = int(parts[0])
            coords = [float(value) for value in parts[1:]]
        except ValueError:
            malformed += 1
            continue
        boxes += 1
        class_ids[class_id] += 1
        if class_count is not None and not 0 <= class_id < class_count:
            out_of_range_class += 1
        if any(value < 0 or value > 1 for value in coords):
            out_of_range_coord += 1
        if len(samples) < 3:
            samples.append(line)
    return {
        "boxes": boxes,
        "empty_lines": empty_lines,
        "malformed": malformed,
        "out_of_range_class": out_of_range_class,
        "out_of_range_coord": out_of_range_coord,
        "class_ids": class_ids,
        "samples": samples,
        "malformed_examples": malformed_examples,
    }


def pair_report(image_paths: list[str], label_paths: list[str]) -> dict:
    images_by_stem = {stem_key(path): path for path in image_paths}
    labels_by_stem = {stem_key(path): path for path in label_paths}
    image_stems = set(images_by_stem)
    label_stems = set(labels_by_stem)
    return {
        "matched": len(image_stems & label_stems),
        "images_without_labels": sorted(image_stems - label_stems),
        "labels_without_images": sorted(label_stems - image_stems),
        "duplicate_image_stems": len(image_paths) - len(image_stems),
        "duplicate_label_stems": len(label_paths) - len(label_stems),
    }


def print_class_list(names: list[str]) -> None:
    for index, name in enumerate(names):
        print(f"  {index:2d}  {name}")


def inspect_primary_zip(zip_path: Path, class_count: int) -> dict:
    """Inventory the primary archive from its central directory."""
    result: dict = {"path": str(zip_path), "exists": zip_path.is_file()}
    if not zip_path.is_file():
        result["error"] = "Primary ZIP was not found."
        return result

    result["zip_bytes"] = zip_path.stat().st_size
    with zipfile.ZipFile(zip_path) as archive:
        infos = archive.infolist()
        files = [info for info in infos if not info.is_dir()]
        directories = [info.filename for info in infos if info.is_dir()]
        names = [info.filename.replace("\\", "/") for info in files]
        extensions = Counter(Path(name).suffix.lower() or "(none)" for name in names)
        images = [name for name in names if is_image(name)]
        labels = [name for name in names if is_label(name)]
        other = [name for name in names if not is_image(name) and not is_label(name)]

        folder_counts: Counter[str] = Counter()
        for name in names:
            parts = name.split("/")
            if len(parts) >= 4:
                folder = "/".join(parts[:3])
            elif len(parts) > 1:
                folder = "/".join(parts[:-1])
            else:
                folder = "(root)"
            folder_counts[folder] += 1

        images_by_split: Counter[str] = Counter(split_name(name) for name in images)
        labels_by_split: Counter[str] = Counter(split_name(name) for name in labels)

        pairs_by_split = {}
        splits = sorted(set(images_by_split) | set(labels_by_split))
        for split in splits:
            split_images = [name for name in images if split_name(name) == split]
            split_labels = [name for name in labels if split_name(name) == split]
            pairs_by_split[split] = pair_report(split_images, split_labels)

        label_scan = Counter()
        label_boxes = 0
        malformed = 0
        out_of_range_class = 0
        out_of_range_coord = 0
        empty_label_files = 0
        empty_by_split: Counter[str] = Counter()
        unreadable = 0
        for name in labels:
            try:
                text = archive.read(name).decode("utf-8")
            except UnicodeDecodeError:
                unreadable += 1
                continue
            summary = summarize_label_text(text, class_count)
            label_scan.update(summary["class_ids"])
            label_boxes += summary["boxes"]
            malformed += summary["malformed"]
            out_of_range_class += summary["out_of_range_class"]
            out_of_range_coord += summary["out_of_range_coord"]
            if summary["boxes"] == 0 and summary["malformed"] == 0:
                empty_label_files += 1
                empty_by_split[split_name(name)] += 1

        sample_names = labels[:PRIMARY_LABEL_SAMPLE]
        samples = []
        for name in sample_names:
            text = archive.read(name).decode("utf-8", errors="replace")
            summary = summarize_label_text(text, class_count)
            samples.append({
                "name": name,
                "boxes": summary["boxes"],
                "lines": summary["samples"],
                "malformed": summary["malformed"],
            })

        dimension_counts: Counter[tuple[int, int]] = Counter()
        dimension_failures = 0
        widths: list[int] = []
        heights: list[int] = []
        for name in images:
            # Read only the header so a full tile is not loaded into memory.
            with archive.open(name) as member:
                header = member.read(HEADER_READ_BYTES)
            size = image_size(header, Path(name).suffix)
            if size is None:
                dimension_failures += 1
                continue
            dimension_counts[size] += 1
            widths.append(size[0])
            heights.append(size[1])

        sources_by_split: dict[str, set[str]] = defaultdict(set)
        unparsed_tiles = 0
        for name in images:
            match = TILE_NAME.match(Path(name).stem)
            if match is None:
                unparsed_tiles += 1
                continue
            sources_by_split[split_name(name)].add(match.group("prefix"))
        split_keys = set(sources_by_split)
        cross_split_sources = set()
        for left in split_keys:
            for right in split_keys:
                if left < right:
                    cross_split_sources |= sources_by_split[left] & sources_by_split[right]

        inner_yaml_name = "fine/data.yaml"
        inner_names = None
        inner_yaml_error = None
        if inner_yaml_name in names:
            try:
                inner_meta = _load_yaml_text(archive.read(inner_yaml_name).decode("utf-8"))
                inner_names = class_names(inner_meta)
            except (UnicodeDecodeError, ValueError, KeyError) as exc:
                inner_yaml_error = str(exc)
        else:
            inner_yaml_error = "fine/data.yaml was not in the archive."

        result.update({
            "entry_count": len(infos),
            "file_count": len(files),
            "directory_entries": len(directories),
            "image_count": len(images),
            "label_count": len(labels),
            "other_count": len(other),
            "other_examples": other[:15],
            "extensions": extensions,
            "folder_counts": folder_counts,
            "images_by_split": images_by_split,
            "labels_by_split": labels_by_split,
            "pairs_by_split": pairs_by_split,
            "label_scan": label_scan,
            "label_boxes": label_boxes,
            "malformed": malformed,
            "out_of_range_class": out_of_range_class,
            "out_of_range_coord": out_of_range_coord,
            "empty_label_files": empty_label_files,
            "empty_by_split": empty_by_split,
            "unreadable_labels": unreadable,
            "samples": samples,
            "dimension_counts": dimension_counts,
            "dimension_failures": dimension_failures,
            "width_range": (min(widths), max(widths)) if widths else None,
            "height_range": (min(heights), max(heights)) if heights else None,
            "square_1024": dimension_counts.get((1024, 1024), 0),
            "sources_by_split": {split: len(items) for split, items in sources_by_split.items()},
            "source_total": len(set().union(*sources_by_split.values())) if sources_by_split else 0,
            "unparsed_tiles": unparsed_tiles,
            "cross_split_sources": len(cross_split_sources),
            "inner_names": inner_names,
            "inner_yaml_error": inner_yaml_error,
        })
    return result


def inspect_split_directory(split_dir: Path, class_count: int) -> dict:
    image_dir = split_dir / "images"
    label_dir = split_dir / "labels"
    image_paths = []
    label_paths = []
    if image_dir.is_dir():
        image_paths = sorted(
            path for path in image_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
    if label_dir.is_dir():
        label_paths = sorted(
            path for path in label_dir.iterdir()
            if path.is_file() and path.suffix.lower() == LABEL_EXTENSION
        )

    extensions = Counter(path.suffix.lower() for path in image_paths)
    class_ids: Counter[int] = Counter()
    boxes = 0
    malformed = 0
    malformed_examples = []
    out_of_range_class = 0
    out_of_range_coord = 0
    empty_label_files = 0
    samples = []
    for label_path in label_paths:
        text = label_path.read_text(encoding="utf-8", errors="replace")
        summary = summarize_label_text(text, class_count)
        class_ids.update(summary["class_ids"])
        boxes += summary["boxes"]
        malformed += summary["malformed"]
        for example in summary["malformed_examples"]:
            if len(malformed_examples) < 4:
                malformed_examples.append(f"{label_path.name}: {example}")
        out_of_range_class += summary["out_of_range_class"]
        out_of_range_coord += summary["out_of_range_coord"]
        if summary["boxes"] == 0 and summary["malformed"] == 0:
            empty_label_files += 1
        if len(samples) < 3 and summary["samples"]:
            samples.append({"name": label_path.name, "lines": summary["samples"]})

    dimensions: Counter[tuple[int, int]] = Counter()
    dimension_failures = 0
    for image_path in image_paths:
        header = image_path.read_bytes()[:HEADER_READ_BYTES]
        size = image_size(header, image_path.suffix)
        if size is None:
            dimension_failures += 1
        else:
            dimensions[size] += 1

    image_names = [path.name for path in image_paths]
    label_names = [path.name for path in label_paths]
    return {
        "images": len(image_paths),
        "labels": len(label_paths),
        "extensions": extensions,
        "pairs": pair_report(image_names, label_names),
        "class_ids": class_ids,
        "boxes": boxes,
        "malformed": malformed,
        "malformed_examples": malformed_examples,
        "out_of_range_class": out_of_range_class,
        "out_of_range_coord": out_of_range_coord,
        "empty_label_files": empty_label_files,
        "samples": samples,
        "dimensions": dimensions,
        "dimension_failures": dimension_failures,
        "image_dir_exists": image_dir.is_dir(),
        "label_dir_exists": label_dir.is_dir(),
    }


def print_primary(metadata: dict, names: list[str], zip_report: dict) -> None:
    print("=" * 72)
    print("PRIMARY DATASET")
    print("=" * 72)
    print(f"YAML path field: {metadata.get('path')}")
    print(f"YAML splits: train={metadata.get('train')}  val={metadata.get('val')}  test={metadata.get('test')}")
    print(f"YAML class count (nc): {metadata.get('nc')}")
    print(f"Parsed class count: {len(names)}")
    print("Classes:")
    print_class_list(names)
    if not zip_report.get("exists"):
        print(f"ZIP inspection failed: {zip_report.get('error')}")
        return

    print(f"ZIP bytes (verified): {zip_report['zip_bytes']:,}")
    print(f"ZIP entries: {zip_report['entry_count']:,}  files: {zip_report['file_count']:,}  directory entries: {zip_report['directory_entries']:,}")
    print(f"Images: {zip_report['image_count']:,}  labels: {zip_report['label_count']:,}  other files: {zip_report['other_count']:,}")
    print("Extensions:")
    for extension, count in zip_report["extensions"].most_common():
        print(f"  {extension or '(none)'}: {count:,}")
    print("Archive folders:")
    for folder, count in sorted(zip_report["folder_counts"].items()):
        print(f"  {folder}: {count:,}")
    print("Images by split:")
    for split, count in sorted(zip_report["images_by_split"].items()):
        print(f"  {split}: {count:,}")
    print("Labels by split:")
    for split, count in sorted(zip_report["labels_by_split"].items()):
        print(f"  {split}: {count:,}")
    print("Image/label stem matching by split:")
    for split, pairs in sorted(zip_report["pairs_by_split"].items()):
        missing_images = len(pairs["images_without_labels"])
        missing_labels = len(pairs["labels_without_images"])
        print(
            f"  {split}: matched={pairs['matched']:,}  "
            f"images_without_labels={missing_images:,}  "
            f"labels_without_images={missing_labels:,}"
        )
        if missing_images:
            print(f"    example image without label: {pairs['images_without_labels'][0]}")
        if missing_labels:
            print(f"    example label without image: {pairs['labels_without_images'][0]}")
    print("Full label scan inside ZIP (verified, not extracted):")
    print(f"  boxes: {zip_report['label_boxes']:,}")
    print(f"  empty label files: {zip_report['empty_label_files']:,}")
    for split, count in sorted(zip_report["empty_by_split"].items()):
        print(f"    {split}: {count:,}")
    print(f"  malformed lines: {zip_report['malformed']:,}")
    print(f"  class ids outside 0..nc-1: {zip_report['out_of_range_class']:,}")
    print(f"  coordinates outside [0, 1]: {zip_report['out_of_range_coord']:,}")
    print(f"  unreadable label files: {zip_report['unreadable_labels']:,}")
    print("  boxes by class id:")
    for class_id in range(len(names)):
        count = zip_report["label_scan"].get(class_id, 0)
        print(f"    {class_id:2d}  {names[class_id]}: {count:,}")
    extra_ids = sorted(set(zip_report["label_scan"]) - set(range(len(names))))
    if extra_ids:
        print(f"  unexpected class ids: {extra_ids}")
    print("Image dimensions (header scan of every image in the ZIP):")
    print(f"  1024x1024: {zip_report['square_1024']:,}")
    other_sizes = zip_report["image_count"] - zip_report["square_1024"] - zip_report["dimension_failures"]
    print(f"  other sizes: {other_sizes:,}")
    print(f"  distinct sizes: {len(zip_report['dimension_counts']):,}")
    if zip_report["width_range"]:
        print(f"  width range: {zip_report['width_range'][0]} to {zip_report['width_range'][1]}")
        print(f"  height range: {zip_report['height_range'][0]} to {zip_report['height_range'][1]}")
    print(f"  unreadable dimensions: {zip_report['dimension_failures']}")
    neither_side_1024 = [
        (size, count)
        for size, count in zip_report["dimension_counts"].items()
        if size[0] != 1024 and size[1] != 1024
    ]
    print("  sizes with neither side equal to 1024:")
    if neither_side_1024:
        for size, count in sorted(neither_side_1024, key=lambda item: (-item[1], item[0])):
            print(f"    {size[0]}x{size[1]}: {count}")
    else:
        print("    none")
    print("Tile source prefixes parsed from filenames (*_x*_y*):")
    for split, count in sorted(zip_report["sources_by_split"].items()):
        print(f"  {split}: {count:,}")
    print(f"  unique prefixes: {zip_report['source_total']:,}")
    print(f"  prefixes shared by more than one split: {zip_report['cross_split_sources']:,}")
    print(f"  filenames that did not match the tile pattern: {zip_report['unparsed_tiles']:,}")
    if zip_report["inner_names"] is None:
        print(f"Inner fine/data.yaml: {zip_report['inner_yaml_error']}")
    else:
        same = zip_report["inner_names"] == names
        print(f"Inner fine/data.yaml class list matches outer data.yaml: {same}")
    print(f"Annotation samples (first {len(zip_report['samples'])} label files in ZIP order):")
    for sample in zip_report["samples"]:
        preview = " | ".join(sample["lines"][:2]) if sample["lines"] else "(empty)"
        print(f"  {sample['name']}  boxes={sample['boxes']}  malformed={sample['malformed']}")
        print(f"    {preview}")
    if zip_report["other_examples"]:
        print("Other files:")
        for name in zip_report["other_examples"]:
            print(f"  {name}")


def source_repeat_summary(root: Path) -> dict:
    """Group Roboflow exports that share the filename before '.rf.'."""
    groups: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for split in ("train", "valid", "test"):
        image_dir = root / split / "images"
        if not image_dir.is_dir():
            continue
        for path in image_dir.iterdir():
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            source = path.stem.split(".rf.")[0]
            digest = hashlib.md5(path.read_bytes()).hexdigest()
            groups[source].append((split, digest))

    identical_groups = 0
    cross_split_groups = 0
    for items in groups.values():
        splits = {split for split, _digest in items}
        digests = {digest for _split, digest in items}
        if len(items) > 1 and len(digests) == 1:
            identical_groups += 1
        if len(splits) > 1:
            cross_split_groups += 1
    return {
        "groups": len(groups),
        "copies": Counter(len(items) for items in groups.values()),
        "identical_groups": identical_groups,
        "cross_split_groups": cross_split_groups,
    }


def print_supplementary(metadata: dict, names: list[str], root: Path) -> None:
    print()
    print("=" * 72)
    print("SUPPLEMENTARY DATASET")
    print("=" * 72)
    print(f"YAML path field: {metadata.get('path')}")
    print(f"YAML splits: train={metadata.get('train')}  val={metadata.get('val')}  test={metadata.get('test')}")
    roboflow = metadata.get("roboflow") or {}
    if isinstance(roboflow, dict):
        print(f"Roboflow license field: {roboflow.get('license')}")
        print(f"Roboflow url: {roboflow.get('url')}")
        print(f"Roboflow version: {roboflow.get('version')}")
    print(f"YAML class count (nc): {metadata.get('nc')}")
    print(f"Parsed class count: {len(names)}")
    print("Classes:")
    print_class_list(names)

    class_count = len(names)
    combined: Counter[int] = Counter()
    total_boxes = 0
    for split_name_ in ("train", "valid", "test"):
        report = inspect_split_directory(root / split_name_, class_count)
        combined.update(report["class_ids"])
        total_boxes += report["boxes"]
        print(f"Split '{split_name_}':")
        print(f"  image dir exists: {report['image_dir_exists']}  label dir exists: {report['label_dir_exists']}")
        print(f"  images: {report['images']:,}  labels: {report['labels']:,}")
        print(f"  extensions: {dict(report['extensions'])}")
        pairs = report["pairs"]
        print(
            f"  matched stems: {pairs['matched']:,}  "
            f"images_without_labels: {len(pairs['images_without_labels']):,}  "
            f"labels_without_images: {len(pairs['labels_without_images']):,}"
        )
        print(f"  boxes: {report['boxes']:,}  empty label files: {report['empty_label_files']:,}")
        print(f"  malformed lines: {report['malformed']:,}")
        for example in report["malformed_examples"]:
            print(f"    malformed example: {example}")
        print(f"  class ids outside 0..nc-1: {report['out_of_range_class']:,}")
        print(f"  coordinates outside [0, 1]: {report['out_of_range_coord']:,}")
        print("  image dimensions (all images in this split):")
        for size, count in report["dimensions"].most_common():
            print(f"    {size[0]}x{size[1]}: {count:,}")
        print(f"    unreadable dimensions: {report['dimension_failures']:,}")
        if report["samples"]:
            print("  annotation samples:")
            for sample in report["samples"]:
                print(f"    {sample['name']}: {' | '.join(sample['lines'][:2])}")

    print(f"Boxes across train/valid/test: {total_boxes:,}")
    repeats = source_repeat_summary(root)
    print("Source groups (filename before '.rf.'):")
    print(f"  groups: {repeats['groups']:,}")
    print(f"  copy counts: {dict(sorted(repeats['copies'].items()))}")
    print(f"  groups whose files are byte-identical: {repeats['identical_groups']:,}")
    print(f"  groups present in more than one split: {repeats['cross_split_groups']:,}")
    print("Classes actually present in label files:")
    present = 0
    for class_id, name in enumerate(names):
        count = combined.get(class_id, 0)
        if count:
            present += 1
        print(f"  {class_id:2d}  {name}: {count:,}")
    print(f"Class ids with at least one box: {present} of {len(names)}")
    unused = [f"{class_id}:{names[class_id]}" for class_id in range(len(names)) if combined.get(class_id, 0) == 0]
    if unused:
        print("Class names declared in YAML but absent from labels:")
        for item in unused:
            print(f"  {item}")


def main() -> None:
    root = project_root()
    primary_dir = root / "data" / "raw" / "primary"
    supplementary_dir = root / "data" / "raw" / "supplementary"
    print(f"Project root: {root}")

    primary_yaml_path = primary_dir / "data.yaml"
    supplementary_yaml_path = supplementary_dir / "data.yaml"
    primary_meta = load_yaml(primary_yaml_path)
    supplementary_meta = load_yaml(supplementary_yaml_path)
    primary_names = class_names(primary_meta)
    supplementary_names = class_names(supplementary_meta)

    print(f"Primary README exists: {(primary_dir / 'README.md').is_file()}")
    print(f"Primary LICENSE exists: {(primary_dir / 'LICENSE.md').is_file()}")
    print(f"Supplementary README.md exists: {(supplementary_dir / 'README.md').is_file()}")
    print(f"Supplementary README.dataset.txt exists: {(supplementary_dir / 'README.dataset.txt').is_file()}")
    print(f"Supplementary README.roboflow.txt exists: {(supplementary_dir / 'README.roboflow.txt').is_file()}")
    print(f"Supplementary LICENSE file exists: any named LICENSE*: {any(supplementary_dir.glob('LICENSE*'))}")

    zip_report = inspect_primary_zip(primary_dir / "images_and_labels.zip", len(primary_names))
    print_primary(primary_meta, primary_names, zip_report)
    print_supplementary(supplementary_meta, supplementary_names, supplementary_dir)


if __name__ == "__main__":
    main()
