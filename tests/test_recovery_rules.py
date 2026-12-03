import pytest

from recovery_rules import (
    validate_rules,
    get_recovery_rule,
    analyze_detections,
    generate_summary,
)


def test_all_model_classes_have_rules():
    assert validate_rules() is True


def test_electrolytic_capacitor_safety():
    result = get_recovery_rule("Electrolytic Capacitor", 0.95)

    assert result["safety_flag"] is True
    assert result["priority"] == 0


def test_connector_reuse():
    result = get_recovery_rule("Connector", 0.90)

    assert result["category"] == "Potential reuse"


def test_low_confidence_detection():
    result = get_recovery_rule("Resistor", 0.40)

    assert result["manual_review"] is True
    assert result["category"] == "Manual inspection"


def test_low_confidence_safety_preserved():
    result = get_recovery_rule("Electrolytic Capacitor", 0.40)

    assert result["safety_flag"] is True
    assert result["manual_review"] is True
    assert result["priority"] == 0


def test_unknown_component():
    result = get_recovery_rule("Unrecognized Component", 0.90)

    assert result["category"] == "Manual inspection"
    assert result["manual_review"] is True


def test_marker_exclusion():
    detections = [
        {"class_name": "Marker", "confidence": 0.95},
        {"class_name": "Resistor", "confidence": 0.90},
    ]

    summary = generate_summary(
        analyze_detections(detections)
    )

    assert summary["total_detections"] == 2
    assert summary["total_components"] == 1
    assert summary["excluded_markers"] == 1


def test_priority_sorting():
    detections = [
        {"class_name": "Resistor", "confidence": 0.95},
        {"class_name": "Electrolytic Capacitor", "confidence": 0.90},
    ]

    results = analyze_detections(detections)

    assert results[0]["priority"] == 0
    assert results[1]["priority"] == 3


def test_empty_detections():
    summary = generate_summary(analyze_detections([]))

    assert summary["total_components"] == 0
    assert summary["safety_flags"] == 0


def test_invalid_confidence():
    with pytest.raises(ValueError):
        get_recovery_rule("Resistor", 1.5)


def test_uncertain_marker_requires_review():
    result = get_recovery_rule("Marker", 0.40)

    assert result["manual_review"] is True
    assert result["category"] == "Manual inspection"