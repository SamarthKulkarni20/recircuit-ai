from review_navigation import next_unreviewed, neighbor


def detection(i, status='unreviewed'):
    return {'_display_id': i, 'review_status': status}


def test_advance_in_stable_id_order():
    assert next_unreviewed([detection(3), detection(1), detection(2)], 1) == 2


def test_skip_reviewed():
    assert next_unreviewed([detection(1), detection(2, 'confirm'), detection(3)], 1) == 3


def test_wrap_to_earlier_unreviewed():
    assert next_unreviewed([detection(1), detection(2, 'correct'), detection(3)], 3) == 1


def test_restored_is_unreviewed():
    assert next_unreviewed([detection(1), detection(2, 'restore')], 1) == 2


def test_complete_or_only_current():
    assert next_unreviewed([detection(1), detection(2, 'confirm')], 1) is None
    assert next_unreviewed([], 1) is None


def test_neighbors():
    assert neighbor([8, 2, 5], 5, 1) == 8
    assert neighbor([8, 2, 5], 5, -1) == 2
    assert neighbor([2, 5], 2, -1) == 2
    assert neighbor([2, 5], 5, 1) == 5
    assert neighbor([], 5, 1) is None
