import pytest

from database import (
    initialize_database,
    save_analysis,
    get_analysis,
    get_recent_analyses,
    get_dashboard_stats,
    update_report_path,
    delete_analysis,
    get_connection,
)

from recovery_rules import (
    analyze_detections,
    generate_summary,
)


@pytest.fixture
def test_db(tmp_path):

    db_path = tmp_path / "test_analyses.db"

    initialize_database(db_path)

    return db_path


@pytest.fixture
def saved_analysis(test_db):

    detections = [
        {
            "class_name": "Resistor",
            "confidence": 0.95,
            "bbox": [10, 20, 40, 60],
        },
        {
            "class_name": "Electrolytic Capacitor",
            "confidence": 0.91,
            "bbox": [100, 120, 180, 200],
        },
        {
            "class_name": "Marker",
            "confidence": 0.98,
            "bbox": [200, 220, 250, 260],
        },
    ]

    analyzed = analyze_detections(detections)
    summary = generate_summary(analyzed)

    analysis_id = save_analysis(
        filename="synthetic_test.jpg",
        analyzed_detections=analyzed,
        summary=summary,
        db_path=test_db,
    )

    return analysis_id


def test_database_creation(test_db):

    assert test_db.exists()


def test_save_and_retrieve(test_db, saved_analysis):

    result = get_analysis(
        saved_analysis,
        db_path=test_db,
    )

    assert result is not None
    assert result["total_detections"] == 3
    assert result["total_components"] == 2
    assert result["safety_flags"] == 1
    assert len(result["detections"]) == 3


def test_recent_analyses(test_db, saved_analysis):

    results = get_recent_analyses(db_path=test_db)

    assert len(results) == 1
    assert results[0]["analysis_id"] == saved_analysis


def test_dashboard_statistics(test_db, saved_analysis):

    stats = get_dashboard_stats(db_path=test_db)

    assert stats["total_analyses"] == 1
    assert stats["total_components"] == 2
    assert stats["safety_flags"] == 1
    assert "Marker" not in stats["component_counts"]


def test_update_report(test_db, saved_analysis):

    updated = update_report_path(
        saved_analysis,
        "outputs/reports/test.pdf",
        db_path=test_db,
    )

    assert updated is True

    result = get_analysis(
        saved_analysis,
        db_path=test_db,
    )

    assert result["report_path"] == "outputs/reports/test.pdf"


def test_delete_analysis(test_db, saved_analysis):

    deleted = delete_analysis(
        saved_analysis,
        db_path=test_db,
    )

    assert deleted is True

    assert get_analysis(
        saved_analysis,
        db_path=test_db,
    ) is None

    with get_connection(test_db) as conn:

        count = conn.execute(
            "SELECT COUNT(*) FROM detections"
        ).fetchone()[0]

    assert count == 0


def test_nonexistent_analysis(test_db):

    assert get_analysis(
        "invalid-id",
        db_path=test_db,
    ) is None


def test_empty_database(test_db):

    stats = get_dashboard_stats(db_path=test_db)

    assert stats["total_analyses"] == 0
    assert stats["total_components"] == 0
    assert stats["safety_flags"] == 0


def test_bounding_box_preservation(test_db, saved_analysis):

    result = get_analysis(
        saved_analysis,
        db_path=test_db,
    )

    resistor = next(
        item for item in result["detections"]
        if item["class_name"] == "Resistor"
    )

    assert resistor["bbox"] == [10, 20, 40, 60]