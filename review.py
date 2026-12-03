"""Persistent component review; original AI values are preserved in the audit log."""
import json
from datetime import datetime, timezone
from config import DATABASE_PATH, CLASS_NAMES
from database import get_connection, initialize_database
from recovery_rules import get_recovery_rule, generate_summary

FIELDS = ('class_name', 'confidence', 'category', 'priority', 'materials',
          'recommendation', 'precaution', 'safety_flag', 'manual_review')


def save_review(analysis_id, detection_id, action, corrected_class=None, note='',
                db_path=DATABASE_PATH):
    """Atomically update effective classification, audit history and saved counts."""
    if action not in ('confirm', 'correct', 'uncertain', 'restore'):
        raise ValueError('Invalid review action.')
    note = str(note).strip()
    if len(note) > 500:
        raise ValueError('Review notes must be at most 500 characters.')
    if action == 'correct' and corrected_class not in CLASS_NAMES.values():
        raise ValueError('Select a supported component class.')
    if action in ('correct', 'uncertain') and not note:
        raise ValueError('Enter a brief reason for this review.')
    initialize_database(db_path)
    with get_connection(db_path) as conn:
        conn.execute('BEGIN IMMEDIATE')
        row = conn.execute('SELECT * FROM detections WHERE analysis_id=? AND detection_id=?',
                           (analysis_id, detection_id)).fetchone()
        if row is None:
            raise ValueError('Detection not found in this analysis.')
        before = {key: row[key] for key in FIELDS}
        first = conn.execute('SELECT before_json FROM component_reviews WHERE detection_id=? ORDER BY review_id LIMIT 1',
                             (detection_id,)).fetchone()
        original = json.loads(first['before_json']) if first else before
        if action == 'restore':
            after = original.copy()
        else:
            name = corrected_class if action == 'correct' else before['class_name']
            # A human review does not change or create a model confidence score.
            rule = get_recovery_rule(name, 1.0)
            after = {**before, **{k: rule[k] for k in FIELDS if k in rule and k != 'confidence'},
                     'class_name': name, 'confidence': original['confidence']}
            if action == 'uncertain':
                after.update(category='Manual inspection', priority=4, manual_review=True,
                             recommendation='Identity uncertain. Refer for specialist identification before recovery.',
                             precaution='Do not assume safety from visual inspection.')
            # Never silently dismiss an existing safety flag when changing identity.
            if before['safety_flag'] or original['safety_flag'] or after['safety_flag']:
                after.update(safety_flag=True, category='Safety inspection', priority=0,
                             manual_review=True)
                if not rule['safety_flag'] or action == 'uncertain':
                    after.update(recommendation='Retained safety concern. Refer for specialist assessment before recovery.',
                                 precaution='Previous or current classification raises a safety concern. Visual review is not safety clearance.')
            # Manual identification remains preliminary; Other still requires inspection.
        conn.execute('UPDATE detections SET ' + ','.join(k+'=?' for k in FIELDS) +
                     ' WHERE detection_id=? AND analysis_id=?',
                     (*[after[k] for k in FIELDS], detection_id, analysis_id))
        conn.execute('INSERT INTO component_reviews(detection_id,action,note,created_at,before_json,after_json) VALUES (?,?,?,?,?,?)',
                     (detection_id, action, note, datetime.now(timezone.utc).isoformat(),
                      json.dumps(before), json.dumps(after)))
        rows = conn.execute('SELECT * FROM detections WHERE analysis_id=?', (analysis_id,)).fetchall()
        summary = generate_summary([dict(r, component=r['class_name']) for r in rows])
        conn.execute('UPDATE analyses SET total_detections=?,total_components=?,safety_flags=?,manual_review_count=?,summary_json=? WHERE analysis_id=?',
                     (summary['total_detections'], summary['total_components'], summary['safety_flags'],
                      summary['manual_review_count'], json.dumps(summary), analysis_id))
        return summary
