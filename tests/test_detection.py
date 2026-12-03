from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from detection import (
    load_image,
    generate_tiles,
    calculate_iou,
    remove_duplicates,
    annotate_image,
    save_image,
)


def test_small_image_single_tile():

    image = np.zeros((640, 640, 3), dtype=np.uint8)

    tiles = list(generate_tiles(image))

    assert len(tiles) == 1
    assert tiles[0][1:] == (0, 0)


def test_large_image_tiles():

    image = np.zeros((2048, 2048, 3), dtype=np.uint8)

    tiles = list(generate_tiles(image))

    assert len(tiles) == 9


def test_complete_tile_coverage():

    height, width = 1800, 2500

    image = np.zeros(
        (height, width, 3),
        dtype=np.uint8
    )

    coverage = np.zeros(
        (height, width),
        dtype=bool
    )

    for tile, x, y in generate_tiles(image):

        h, w = tile.shape[:2]

        coverage[y:y+h, x:x+w] = True

    assert coverage.all()


def test_identical_boxes():

    box = [10, 10, 50, 50]

    assert calculate_iou(box, box) == 1.0


def test_non_overlapping_boxes():

    assert calculate_iou(
        [0, 0, 10, 10],
        [20, 20, 30, 30]
    ) == 0.0


def test_partial_overlap():

    result = calculate_iou(
        [0, 0, 10, 10],
        [5, 0, 15, 10]
    )

    assert result == pytest.approx(1 / 3)


def test_duplicate_removal():

    detections = [
        {
            "class_id": 0,
            "confidence": 0.95,
            "bbox": [10, 10, 50, 50],
        },
        {
            "class_id": 0,
            "confidence": 0.80,
            "bbox": [11, 11, 51, 51],
        },
    ]

    result = remove_duplicates(detections)

    assert len(result) == 1
    assert result[0]["confidence"] == 0.95


def test_different_classes_preserved():

    detections = [
        {
            "class_id": 0,
            "confidence": 0.95,
            "bbox": [10, 10, 50, 50],
        },
        {
            "class_id": 1,
            "confidence": 0.90,
            "bbox": [10, 10, 50, 50],
        },
    ]

    assert len(remove_duplicates(detections)) == 2


def test_valid_image_loading():

    buffer = BytesIO()

    Image.new(
        "RGB",
        (100, 100)
    ).save(buffer, format="PNG")

    image = load_image(buffer.getvalue())

    assert image.shape == (100, 100, 3)


def test_invalid_image():

    with pytest.raises(ValueError):
        load_image(b"invalid image")


def test_empty_image():

    with pytest.raises(ValueError):
        load_image(b"")


def test_annotation():

    image = np.zeros(
        (100, 100, 3),
        dtype=np.uint8
    )

    detections = [{
        "class_name": "Resistor",
        "confidence": 0.95,
        "bbox": [20, 20, 70, 70],
        "category": "Recycling",
    }]

    annotated = annotate_image(
        image,
        detections
    )

    assert annotated.shape == image.shape
    assert np.any(annotated != image)
    assert not np.any(image)


def test_image_saving(tmp_path):

    image = np.zeros(
        (100, 100, 3),
        dtype=np.uint8
    )

    path = save_image(
        image,
        tmp_path / "test.png"
    )

    assert path.exists()


def test_empty_detections():

    assert remove_duplicates([]) == []