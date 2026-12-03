from safety_assessment import (
    SAFETY_CHECKS,
    evaluate_manual_checks,
)


def test_default_assessment():

    result = evaluate_manual_checks({})

    assert result["flagged_count"] == 0
    assert result["uncertain_count"] == 6


def test_battery_flag():

    result = evaluate_manual_checks({
        "battery": "Present"
    })

    assert result["flagged_count"] == 1
    assert result["uncertain_count"] == 5


def test_all_checks_not_observed():

    responses = {
        key: "Not observed"
        for key in SAFETY_CHECKS
    }

    result = evaluate_manual_checks(responses)

    assert result["flagged_count"] == 0
    assert result["uncertain_count"] == 0


def test_all_checks_present():

    responses = {
        key: "Present"
        for key in SAFETY_CHECKS
    }

    result = evaluate_manual_checks(responses)

    assert result["flagged_count"] == 6
    assert result["uncertain_count"] == 0


def test_unsure_response():

    result = evaluate_manual_checks({
        "battery": "Unsure"
    })

    assert result["flagged_count"] == 0
    assert result["uncertain_count"] == 6


def test_mixed_responses():

    result = evaluate_manual_checks({
        "battery": "Present",
        "damage": "Not observed",
        "capacitor": "Unsure",
        "power": "Present",
        "contamination": "Not observed",
        "unknown": "Not assessed",
    })

    assert result["flagged_count"] == 2
    assert result["uncertain_count"] == 2


def test_invalid_response_remains_unresolved():

    result = evaluate_manual_checks({
        "battery": "Invalid"
    })

    assert result["uncertain_count"] == 6