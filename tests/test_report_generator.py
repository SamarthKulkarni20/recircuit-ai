import pytest
from PIL import Image

from recovery_rules import (
    analyze_detections,
    generate_summary,
)

from report_generator import (
    aggregate_components,
    generate_pdf_report,
    generate_markdown_report,
)


@pytest.fixture
def sample_analysis():

    detections = [
        {"class_name": "Resistor", "confidence": 0.95},
        {"class_name": "Resistor", "confidence": 0.85},
        {"class_name": "Electrolytic Capacitor", "confidence": 0.91},
        {"class_name": "Marker", "confidence": 0.98},
    ]

    analyzed = analyze_detections(detections)

    return analyzed, generate_summary(analyzed)


def test_component_aggregation(sample_analysis):

    analyzed, summary = sample_analysis

    groups = aggregate_components(analyzed)

    resistor = next(
        item for item in groups
        if item["component"] == "Resistor"
    )

    assert resistor["count"] == 2

    assert resistor["average_confidence"] == pytest.approx(
        0.90
    )


def test_pdf_generation(tmp_path, sample_analysis):

    analyzed, summary = sample_analysis

    path = generate_pdf_report(
        analysis_id="test-001",
        filename="test.jpg",
        analyzed_detections=analyzed,
        summary=summary,
        output_path=tmp_path / "report.pdf",
    )

    assert path.exists()
    assert path.read_bytes().startswith(b"%PDF")
    assert path.stat().st_size > 1000


def test_pdf_with_image(tmp_path, sample_analysis):

    analyzed, summary = sample_analysis

    image_path = tmp_path / "annotated.png"

    Image.new(
        "RGB",
        (1024, 768),
        "green",
    ).save(image_path)

    path = generate_pdf_report(
        analysis_id="test-002",
        filename="test.jpg",
        analyzed_detections=analyzed,
        summary=summary,
        annotated_path=image_path,
        output_path=tmp_path / "image_report.pdf",
    )

    assert path.exists()


def test_markdown_generation(tmp_path, sample_analysis):

    analyzed, summary = sample_analysis

    path = generate_markdown_report(
        analysis_id="test-003",
        filename="test.jpg",
        analyzed_detections=analyzed,
        summary=summary,
        output_path=tmp_path / "report.md",
    )

    content = path.read_text(encoding="utf-8")

    assert "PCB Environmental Recovery Report" in content
    assert "Resistor" in content
    assert "Safety inspection" in content


def test_empty_detection_report(tmp_path):

    analyzed = []
    summary = generate_summary(analyzed)

    path = generate_pdf_report(
        analysis_id="test-empty",
        filename="empty.jpg",
        analyzed_detections=analyzed,
        summary=summary,
        output_path=tmp_path / "empty.pdf",
    )

    assert path.exists()


def test_special_characters(tmp_path, sample_analysis):

    analyzed, summary = sample_analysis

    path = generate_pdf_report(
        analysis_id="test-special",
        filename="PCB & Components <test>.jpg",
        analyzed_detections=analyzed,
        summary=summary,
        output_path=tmp_path / "special.pdf",
    )

    assert path.exists()


def test_empty_aggregation():

    assert aggregate_components([]) == []