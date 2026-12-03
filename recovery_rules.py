from collections import Counter
from config import CLASS_NAMES, SAFETY_DISCLAIMER


RECOVERY_RULES = {
    "Electrolytic Capacitor": {
        "category": "Safety inspection",
        "priority": 0,
        "materials": "Aluminium, electrolyte, paper, plastic",
        "recommendation": (
            "Refer for specialist inspection before material recovery."
        ),
        "precaution": (
            "May retain electrical charge or contain degraded electrolyte. "
            "Do not puncture, heat or dismantle."
        ),
        "safety_flag": True,
    },

    "Connector": {
        "category": "Potential reuse",
        "priority": 1,
        "materials": "Copper alloys, plastic, possible metal plating",
        "recommendation": (
            "Assess for reuse through professional inspection and testing."
        ),
        "precaution": "Check for corrosion and physical damage.",
        "safety_flag": False,
    },

    "Switch/Button": {
        "category": "Potential reuse",
        "priority": 1,
        "materials": "Plastic, copper alloys, contact metals",
        "recommendation": (
            "Consider reuse after appropriate functional testing."
        ),
        "precaution": "Do not assume electrical functionality.",
        "safety_flag": False,
    },

    "IC": {
        "category": "Material recovery",
        "priority": 2,
        "materials": "Silicon, copper, epoxy, possible precious metals",
        "recommendation": (
            "Send to an authorized electronic material recovery facility."
        ),
        "precaution": "Avoid uncontrolled heating or chemical extraction.",
        "safety_flag": False,
    },

    "Transistor": {
        "category": "Material recovery",
        "priority": 2,
        "materials": "Semiconductor materials, copper, encapsulation",
        "recommendation": (
            "Process through specialized electronic waste recovery."
        ),
        "precaution": "Avoid crushing or uncontrolled thermal processing.",
        "safety_flag": False,
    },

    "Inductor": {
        "category": "Material recovery",
        "priority": 2,
        "materials": "Copper winding, ferrite or other magnetic materials",
        "recommendation": (
            "Refer to an authorized facility for metal recovery."
        ),
        "precaution": "Avoid uncontrolled mechanical separation.",
        "safety_flag": False,
    },

    "Oscillator": {
        "category": "Material recovery",
        "priority": 2,
        "materials": "Quartz or semiconductor elements, metals, ceramic",
        "recommendation": (
            "Include in specialized electronic material recovery."
        ),
        "precaution": "Verify the component type before processing.",
        "safety_flag": False,
    },

    "Resistor": {
        "category": "Recycling",
        "priority": 3,
        "materials": "Ceramic, carbon or metal films, metal terminals",
        "recommendation": (
            "Process through authorized PCB recycling."
        ),
        "precaution": "Avoid burning or uncontrolled grinding.",
        "safety_flag": False,
    },

    "Capacitor": {
        "category": "Recycling",
        "priority": 3,
        "materials": "Ceramic or polymer dielectric, metal electrodes",
        "recommendation": (
            "Recycle through an authorized facility after type verification."
        ),
        "precaution": (
            "Electrical charge and dielectric composition "
            "cannot be determined visually."
        ),
        "safety_flag": False,
    },

    "Diode": {
        "category": "Recycling",
        "priority": 3,
        "materials": "Semiconductor materials, metal terminals, packaging",
        "recommendation": "Include in authorized PCB recycling.",
        "precaution": "Avoid uncontrolled thermal processing.",
        "safety_flag": False,
    },

    "LED": {
        "category": "Recycling",
        "priority": 3,
        "materials": "Semiconductor materials, metals, resin or plastic",
        "recommendation": "Process through authorized e-waste recycling.",
        "precaution": "Avoid crushing and burning.",
        "safety_flag": False,
    },

    "Other": {
        "category": "Manual inspection",
        "priority": 4,
        "materials": "Unknown",
        "recommendation": (
            "Identify the component manually before assigning a recovery route."
        ),
        "precaution": "Do not assume that an unidentified component is safe.",
        "safety_flag": False,
    },

    "Marker": {
        "category": "Non-component marking",
        "priority": 5,
        "materials": "Not applicable",
        "recommendation": (
            "Exclude from recoverable electronic component counts."
        ),
        "precaution": "Not applicable.",
        "safety_flag": False,
    },
}


def get_recovery_rule(class_name, confidence=1.0):
    """Return a recovery recommendation for a detected component."""

    confidence = float(confidence)

    if not 0.0 <= confidence <= 1.0:
        raise ValueError("Confidence must be between 0 and 1.")

    rule = RECOVERY_RULES.get(
        class_name,
        RECOVERY_RULES["Other"]
    ).copy()

    rule["component"] = class_name
    rule["confidence"] = round(confidence, 4)
    rule["manual_review"] = (
        class_name not in RECOVERY_RULES
        or class_name == "Other"
    )

    # Additional review for uncertain predictions
    if confidence < 0.50:
        rule["manual_review"] = True

        # Preserve safety-sensitive classifications
        if not rule["safety_flag"]:
            rule["category"] = "Manual inspection"
            rule["priority"] = 4

        rule["recommendation"] = (
            "Low-confidence detection. Verify component identity. "
            + rule["recommendation"]
        )

    return rule


def analyze_detections(detections):
    """Apply recovery rules to a list of detected components."""

    analyzed = []

    for detection in detections:

        class_name = detection["class_name"]
        confidence = detection["confidence"]

        rule = get_recovery_rule(class_name, confidence)

        result = {
            **detection,
            **rule,
        }

        analyzed.append(result)

    return sorted(
        analyzed,
        key=lambda item: (
            item["priority"],
            -item["confidence"]
        )
    )


def generate_summary(analyzed_detections):
    """Generate an aggregated environmental recovery summary."""

    components = [
        item for item in analyzed_detections
        if item["category"] != "Non-component marking"
    ]

    category_counts = Counter(
        item["category"] for item in components
    )

    component_counts = Counter(
        item["component"] for item in components
    )

    safety_count = sum(
        item["safety_flag"] for item in components
    )

    manual_review_count = sum(
        item["manual_review"] for item in components
    )

    return {
        "total_detections": len(analyzed_detections),
        "total_components": len(components),
        "excluded_markers": (
            len(analyzed_detections) - len(components)
        ),
        "unique_component_types": len(component_counts),
        "component_counts": dict(component_counts),
        "category_counts": dict(category_counts),
        "safety_flags": safety_count,
        "manual_review_count": manual_review_count,
        "disclaimer": SAFETY_DISCLAIMER,
    }


def validate_rules():
    """Check whether every trained model class has a recovery rule."""

    expected = set(CLASS_NAMES.values())
    available = set(RECOVERY_RULES)

    missing = expected - available
    extra = available - expected

    if missing or extra:
        raise ValueError(
            f"Missing rules: {missing}, Extra rules: {extra}"
        )

    return True


if __name__ == "__main__":

    import json

    validate_rules()

    print("All 13 recovery rules validated successfully.")

    # Synthetic test data - not actual model predictions
    sample_detections = [
        {"class_name": "Resistor", "confidence": 0.94},
        {"class_name": "IC", "confidence": 0.91},
        {"class_name": "Electrolytic Capacitor", "confidence": 0.87},
        {"class_name": "Connector", "confidence": 0.92},
        {"class_name": "LED", "confidence": 0.42},
        {"class_name": "Marker", "confidence": 0.95},
        {"class_name": "Other", "confidence": 0.81},
    ]

    analyzed = analyze_detections(sample_detections)
    summary = generate_summary(analyzed)

    print("\n===== RECOVERY PLAN =====")

    for item in analyzed:
        print(
            f"{item['component']:25} | "
            f"{item['category']:25} | "
            f"Priority {item['priority']}"
        )

    print("\n===== SUMMARY =====")
    print(json.dumps(summary, indent=4))