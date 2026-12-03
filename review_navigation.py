"""Stable review navigation, independent of Streamlit and recovery priority."""


def next_unreviewed(detections, current_id):
    """Find the next unreviewed visible ID, wrapping once; exclude current."""
    candidates = sorted(d['_display_id'] for d in detections
                        if d['_display_id'] != current_id
                        and d['review_status'] in ('unreviewed', 'restore'))
    if not candidates:
        return None
    return next((i for i in candidates if i > current_id), candidates[0])


def neighbor(ids, current_id, step):
    """Return adjacent ID in visible order, clamped at either end."""
    ids = sorted(ids)
    if current_id not in ids:
        return ids[0] if ids else None
    return ids[max(0, min(len(ids)-1, ids.index(current_id)+step))]
