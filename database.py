import sqlite3
import json
import uuid

from pathlib import Path
from datetime import datetime, timezone
from contextlib import contextmanager

from config import DATABASE_PATH


@contextmanager
def get_connection(db_path=DATABASE_PATH):
    """Open and safely close a database connection."""

    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(str(db_path))
    connection.row_factory = sqlite3.Row

    try:
        connection.execute("PRAGMA foreign_keys = ON")
        yield connection
        connection.commit()

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


def initialize_database(db_path=DATABASE_PATH):
    """Create database tables if they do not exist."""

    with get_connection(db_path) as conn:

        conn.executescript("""
            CREATE TABLE IF NOT EXISTS analyses (
                analysis_id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                created_at TEXT NOT NULL,
                image_path TEXT,
                annotated_path TEXT,
                report_path TEXT,
                model_name TEXT NOT NULL,
                confidence_threshold REAL NOT NULL,
                total_detections INTEGER NOT NULL,
                total_components INTEGER NOT NULL,
                safety_flags INTEGER NOT NULL,
                manual_review_count INTEGER NOT NULL,
                summary_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS detections (
                detection_id INTEGER PRIMARY KEY AUTOINCREMENT,
                analysis_id TEXT NOT NULL,
                class_name TEXT NOT NULL,
                confidence REAL NOT NULL,
                bbox_json TEXT,
                category TEXT NOT NULL,
                priority INTEGER NOT NULL,
                materials TEXT,
                recommendation TEXT,
                precaution TEXT,
                safety_flag INTEGER NOT NULL,
                manual_review INTEGER NOT NULL,

                FOREIGN KEY (analysis_id)
                    REFERENCES analyses(analysis_id)
                    ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS component_reviews (
                review_id INTEGER PRIMARY KEY AUTOINCREMENT,
                detection_id INTEGER NOT NULL REFERENCES detections(detection_id) ON DELETE CASCADE,
                action TEXT NOT NULL,
                note TEXT NOT NULL,
                created_at TEXT NOT NULL,
                before_json TEXT NOT NULL,
                after_json TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_component_reviews_detection
            ON component_reviews(detection_id, review_id);

            CREATE INDEX IF NOT EXISTS idx_detection_analysis
            ON detections(analysis_id);

            CREATE INDEX IF NOT EXISTS idx_analysis_date
            ON analyses(created_at);
        """)


def save_analysis(
    filename,
    analyzed_detections,
    summary,
    image_path=None,
    annotated_path=None,
    report_path=None,
    model_name="YOLO26n",
    confidence_threshold=0.35,
    analysis_id=None,
    db_path=DATABASE_PATH,
):
    """Save a complete PCB analysis and its detections."""

    initialize_database(db_path)

    analysis_id = analysis_id or uuid.uuid4().hex

    created_at = datetime.now(
        timezone.utc
    ).isoformat()

    with get_connection(db_path) as conn:

        conn.execute("""
            INSERT INTO analyses (
                analysis_id,
                filename,
                created_at,
                image_path,
                annotated_path,
                report_path,
                model_name,
                confidence_threshold,
                total_detections,
                total_components,
                safety_flags,
                manual_review_count,
                summary_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            analysis_id,
            filename,
            created_at,
            str(image_path) if image_path else None,
            str(annotated_path) if annotated_path else None,
            str(report_path) if report_path else None,
            model_name,
            confidence_threshold,
            summary["total_detections"],
            summary["total_components"],
            summary["safety_flags"],
            summary["manual_review_count"],
            json.dumps(summary),
        ))

        for item in analyzed_detections:

            conn.execute("""
                INSERT INTO detections (
                    analysis_id,
                    class_name,
                    confidence,
                    bbox_json,
                    category,
                    priority,
                    materials,
                    recommendation,
                    precaution,
                    safety_flag,
                    manual_review
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                analysis_id,
                item["class_name"],
                float(item["confidence"]),
                json.dumps(item.get("bbox")),
                item["category"],
                item["priority"],
                item.get("materials"),
                item.get("recommendation"),
                item.get("precaution"),
                int(item["safety_flag"]),
                int(item["manual_review"]),
            ))

    return analysis_id


def get_recent_analyses(limit=20, db_path=DATABASE_PATH):
    """Retrieve recent PCB analyses."""

    initialize_database(db_path)

    with get_connection(db_path) as conn:

        rows = conn.execute("""
            SELECT *
            FROM analyses
            ORDER BY created_at DESC
            LIMIT ?
        """, (max(0, int(limit)),)).fetchall()

    return [dict(row) for row in rows]


def get_analysis(analysis_id, db_path=DATABASE_PATH):
    """Retrieve a single analysis and all its detections."""

    initialize_database(db_path)

    with get_connection(db_path) as conn:

        analysis = conn.execute("""
            SELECT *
            FROM analyses
            WHERE analysis_id = ?
        """, (analysis_id,)).fetchone()

        if analysis is None:
            return None

        detections = conn.execute("""
            SELECT *
            FROM detections
            WHERE analysis_id = ?
            ORDER BY priority ASC, confidence DESC, detection_id ASC
        """, (analysis_id,)).fetchall()
        reviews = conn.execute("""
            SELECT r.* FROM component_reviews r JOIN detections d
            ON r.detection_id = d.detection_id WHERE d.analysis_id = ?
            ORDER BY r.review_id ASC
        """, (analysis_id,)).fetchall()

    result = dict(analysis)
    result["review_events"] = []
    review_lookup = {}
    display_ids = {row["detection_id"]: i for i, row in enumerate(sorted(detections, key=lambda r: r["detection_id"]), 1)}
    for row in reviews:
        event = dict(row)
        event["before"] = json.loads(event.pop("before_json"))
        event["after"] = json.loads(event.pop("after_json"))
        event["display_id"] = display_ids[event["detection_id"]]
        result["review_events"].append(event)
        review_lookup.setdefault(event["detection_id"], []).append(event)

    result["summary"] = json.loads(
        result.pop("summary_json")
    )

    result["detections"] = []

    for row in detections:

        item = dict(row)

        item["bbox"] = json.loads(
            item.pop("bbox_json")
        )

        item["safety_flag"] = bool(item["safety_flag"])
        item["manual_review"] = bool(item["manual_review"])
        item["component"] = item["class_name"]

        events = review_lookup.get(item["detection_id"], [])
        item["_display_id"] = display_ids[item["detection_id"]]
        item["original_class"] = events[0]["before"]["class_name"] if events else item["class_name"]
        item["review_status"] = events[-1]["action"] if events else "unreviewed"
        result["detections"].append(item)

    return result


def update_report_path(
    analysis_id,
    report_path,
    db_path=DATABASE_PATH,
):
    """Associate a generated PDF with an existing analysis."""

    with get_connection(db_path) as conn:

        cursor = conn.execute("""
            UPDATE analyses
            SET report_path = ?
            WHERE analysis_id = ?
        """, (str(report_path), analysis_id))

        return cursor.rowcount > 0


def delete_analysis(analysis_id, db_path=DATABASE_PATH):
    """Delete an analysis and its associated detection records."""

    initialize_database(db_path)

    with get_connection(db_path) as conn:

        cursor = conn.execute("""
            DELETE FROM analyses
            WHERE analysis_id = ?
        """, (analysis_id,))

        return cursor.rowcount > 0


def get_dashboard_stats(db_path=DATABASE_PATH):
    """Calculate aggregate dashboard statistics."""

    initialize_database(db_path)

    with get_connection(db_path) as conn:

        totals = conn.execute("""
            SELECT
                COUNT(*) AS total_analyses,
                COALESCE(SUM(total_detections), 0)
                    AS total_detections,
                COALESCE(SUM(total_components), 0)
                    AS total_components,
                COALESCE(SUM(safety_flags), 0)
                    AS safety_flags,
                COALESCE(SUM(manual_review_count), 0)
                    AS manual_review_count
            FROM analyses
        """).fetchone()

        categories = conn.execute("""
            SELECT category, COUNT(*) AS count
            FROM detections
            WHERE category != 'Non-component marking'
            GROUP BY category
            ORDER BY count DESC
        """).fetchall()

        components = conn.execute("""
            SELECT class_name, COUNT(*) AS count
            FROM detections
            WHERE category != 'Non-component marking'
            GROUP BY class_name
            ORDER BY count DESC
        """).fetchall()

    return {
        **dict(totals),
        "category_counts": {
            row["category"]: row["count"]
            for row in categories
        },
        "component_counts": {
            row["class_name"]: row["count"]
            for row in components
        },
    }


if __name__ == "__main__":

    initialize_database()

    print("Database initialized successfully")
    print("Database location:", DATABASE_PATH)

    print("\n===== DATABASE STATISTICS =====")

    print(json.dumps(
        get_dashboard_stats(),
        indent=4
    ))