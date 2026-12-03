from pathlib import Path
from functools import lru_cache
from io import BytesIO

import numpy as np
import cv2
from PIL import Image, ImageOps
from ultralytics import YOLO

from config import (
    MODEL_PATH,
    CLASS_NAMES,
    IMAGE_SIZE,
    CONFIDENCE_THRESHOLD,
    IOU_THRESHOLD,
    MAX_DETECTIONS,
    DEVICE,
    TILE_SIZE,
    TILE_OVERLAP,
    MAX_UPLOAD_MB,
)


# -------------------------------------------------
# Model loading
# -------------------------------------------------

@lru_cache(maxsize=1)
def load_model(model_path=str(MODEL_PATH)):
    """Load and cache the trained PCB detection model."""

    model_path = Path(model_path)

    if not model_path.is_file():
        raise FileNotFoundError(
            f"Trained model not found: {model_path}"
        )

    model = YOLO(str(model_path))

    actual_names = {
        int(key): value
        for key, value in model.names.items()
    }

    if actual_names != CLASS_NAMES:
        raise ValueError(
            "Model classes do not match the configured PCB classes."
        )

    return model


def model_available():
    """Check whether trained weights are available."""

    return MODEL_PATH.is_file()


# -------------------------------------------------
# Image validation
# -------------------------------------------------

def load_image(image_bytes):
    """Validate uploaded bytes and return an RGB image."""

    if not image_bytes:
        raise ValueError("The uploaded image is empty.")

    max_bytes = MAX_UPLOAD_MB * 1024 * 1024

    if len(image_bytes) > max_bytes:
        raise ValueError(
            f"Image exceeds the {MAX_UPLOAD_MB} MB limit."
        )

    try:
        with Image.open(BytesIO(image_bytes)) as image:

            if image.format not in ("JPEG", "PNG"):
                raise ValueError("Only JPEG and PNG are supported.")

            width, height = image.size

            if width < 32 or height < 32:
                raise ValueError("Image dimensions are too small.")

            if width * height > 40_000_000:
                raise ValueError("Image exceeds 40 megapixels.")

            image = ImageOps.exif_transpose(image)
            image = image.convert("RGB")

            return np.array(image)

    except Exception as error:
        raise ValueError(
            f"Unable to load image: {error}"
        ) from error


# -------------------------------------------------
# Tile generation
# -------------------------------------------------

def tile_positions(length, tile_size, stride):
    """Generate tile positions with complete edge coverage."""

    if length <= tile_size:
        return [0]

    positions = list(
        range(0, length - tile_size + 1, stride)
    )

    final_position = length - tile_size

    if positions[-1] != final_position:
        positions.append(final_position)

    return positions


def generate_tiles(
    image,
    tile_size=TILE_SIZE,
    overlap=TILE_OVERLAP,
):
    """Yield overlapping tiles and their original coordinates."""

    if tile_size <= 0:
        raise ValueError("Tile size must be positive.")

    if not 0 <= overlap < 1:
        raise ValueError("Overlap must be between 0 and 1.")

    height, width = image.shape[:2]

    stride = max(
        1,
        int(tile_size * (1 - overlap))
    )

    x_positions = tile_positions(
        width, tile_size, stride
    )

    y_positions = tile_positions(
        height, tile_size, stride
    )

    for y in y_positions:
        for x in x_positions:

            tile = image[
                y:y + tile_size,
                x:x + tile_size
            ]

            yield tile, x, y


# -------------------------------------------------
# Bounding box utilities
# -------------------------------------------------

def calculate_iou(box_a, box_b):
    """Calculate intersection over union for two boxes."""

    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    intersection_width = max(
        0,
        min(ax2, bx2) - max(ax1, bx1)
    )

    intersection_height = max(
        0,
        min(ay2, by2) - max(ay1, by1)
    )

    intersection = (
        intersection_width * intersection_height
    )

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


def remove_duplicates(
    detections,
    iou_threshold=IOU_THRESHOLD,
):
    """Apply class-aware non-maximum suppression."""

    remaining = sorted(
        detections,
        key=lambda item: item["confidence"],
        reverse=True,
    )

    selected = []

    while remaining:

        best = remaining.pop(0)
        selected.append(best)

        remaining = [
            item
            for item in remaining
            if (
                item["class_id"] != best["class_id"]
                or calculate_iou(
                    best["bbox"],
                    item["bbox"]
                ) <= iou_threshold
            )
        ]

    return selected


# -------------------------------------------------
# YOLO inference
# -------------------------------------------------

def predict_tile(
    model,
    tile,
    offset_x=0,
    offset_y=0,
    confidence=CONFIDENCE_THRESHOLD,
):
    """Detect components and translate box coordinates."""

    # Ultralytics expects BGR for NumPy image inputs.
    tile_bgr = cv2.cvtColor(
        tile,
        cv2.COLOR_RGB2BGR
    )

    results = model.predict(
        source=tile_bgr,
        imgsz=IMAGE_SIZE,
        conf=confidence,
        iou=IOU_THRESHOLD,
        max_det=MAX_DETECTIONS,
        device=DEVICE,
        verbose=False,
    )

    detections = []

    for result in results:

        if result.boxes is None:
            continue

        for box in result.boxes:

            class_id = int(box.cls.item())
            score = float(box.conf.item())

            x1, y1, x2, y2 = (
                box.xyxy[0].cpu().tolist()
            )

            detections.append({
                "class_id": class_id,
                "class_name": CLASS_NAMES[class_id],
                "confidence": score,
                "bbox": [
                    x1 + offset_x,
                    y1 + offset_y,
                    x2 + offset_x,
                    y2 + offset_y,
                ],
            })

    return detections


def detect_components(
    image,
    confidence=CONFIDENCE_THRESHOLD,
    use_tiling=True,
    progress_callback=None,
):
    """Run full-image or tiled PCB component detection."""

    if not 0 < confidence <= 1:
        raise ValueError("Invalid confidence threshold.")

    model = load_model()

    height, width = image.shape[:2]

    if use_tiling and max(height, width) > TILE_SIZE:

        tiles = list(generate_tiles(image))

    else:

        tiles = [(image, 0, 0)]

    all_detections = []

    for index, (tile, x, y) in enumerate(tiles):

        detections = predict_tile(
            model=model,
            tile=tile,
            offset_x=x,
            offset_y=y,
            confidence=confidence,
        )

        all_detections.extend(detections)

        if progress_callback is not None:
            progress_callback(
                (index + 1) / len(tiles)
            )

    merged = remove_duplicates(all_detections)

    valid_detections = []

    # Clip bounding boxes to the original image.
    for item in merged:

        x1, y1, x2, y2 = item["bbox"]

        item["bbox"] = [
            max(0, min(width, x1)),
            max(0, min(height, y1)),
            max(0, min(width, x2)),
            max(0, min(height, y2)),
        ]

        x1, y1, x2, y2 = item["bbox"]

        if x2 > x1 and y2 > y1:
            valid_detections.append(item)

    return valid_detections


# -------------------------------------------------
# Image annotation
# -------------------------------------------------

CATEGORY_COLORS = {
    "Safety inspection": (220, 38, 38),
    "Potential reuse": (22, 163, 74),
    "Material recovery": (37, 99, 235),
    "Recycling": (8, 145, 178),
    "Manual inspection": (217, 119, 6),
    "Non-component marking": (128, 128, 128),
}


def annotate_image(
    image,
    detections,
    show_labels=True,
    show_confidence=True,
):
    """Draw component boxes using recovery-category colors."""

    annotated = image.copy()

    height, width = annotated.shape[:2]

    thickness = max(
        1,
        min(4, round(max(height, width) / 1000))
    )

    font_scale = max(
        0.35,
        min(0.8, max(height, width) / 3000)
    )

    for item in detections:

        x1, y1, x2, y2 = map(
            int, item["bbox"]
        )

        color = CATEGORY_COLORS.get(
            item.get("category"),
            (34, 197, 94)
        )

        cv2.rectangle(
            annotated,
            (x1, y1),
            (x2, y2),
            color,
            thickness,
        )

        if not show_labels:
            continue

        label = item["class_name"]

        if show_confidence:
            label += f" {item['confidence']:.0%}"

        (text_width, text_height), baseline = (
            cv2.getTextSize(
                label,
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                1,
            )
        )

        label_y = max(
            text_height + baseline + 4,
            y1
        )

        cv2.rectangle(
            annotated,
            (x1, label_y - text_height - baseline - 4),
            (x1 + text_width + 4, label_y),
            color,
            -1,
        )

        cv2.putText(
            annotated,
            label,
            (x1 + 2, label_y - baseline - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    return annotated


def save_image(image, output_path):
    """Save an RGB image to disk."""

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    Image.fromarray(image).save(output_path)

    return output_path


if __name__ == "__main__":

    print("Detection module loaded successfully")
    print("Model available:", model_available())
    print("Model path:", MODEL_PATH)
    print("Inference device:", DEVICE)
    print("Tile size:", TILE_SIZE)
    print("Tile overlap:", TILE_OVERLAP)
    print("Confidence threshold:", CONFIDENCE_THRESHOLD)

    synthetic_image = np.zeros(
        (2048, 2048, 3),
        dtype=np.uint8
    )

    tiles = list(generate_tiles(synthetic_image))

    print("Tiles for 2048 x 2048 image:", len(tiles))
    print("Detection utilities initialized successfully")