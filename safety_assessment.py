import streamlit as st

from config import SAFETY_DISCLAIMER


SAFETY_CHECKS = {
    "battery": {
        "label": "Battery or battery holder present",
        "recommendation": (
            "Refer the board to an authorized facility "
            "for battery identification and handling."
        ),
    },
    "damage": {
        "label": "Burn marks, corrosion or physical damage",
        "recommendation": (
            "Avoid further handling until the board "
            "has been assessed by qualified personnel."
        ),
    },
    "capacitor": {
        "label": "Swollen, leaking or damaged capacitor",
        "recommendation": (
            "Refer for specialist inspection. Capacitors "
            "may retain electrical charge."
        ),
    },
    "power": {
        "label": "High-voltage or power-supply circuitry",
        "recommendation": (
            "Electrical safety assessment is required "
            "before any recovery activity."
        ),
    },
    "contamination": {
        "label": "Visible leakage or unknown contamination",
        "recommendation": (
            "Refer to an authorized e-waste handler "
            "for contamination assessment."
        ),
    },
    "unknown": {
        "label": "Unidentified or unfamiliar components",
        "recommendation": (
            "Manual component identification is required "
            "before selecting a recovery route."
        ),
    },
}


def evaluate_manual_checks(responses):

    flagged = []
    uncertain = []

    for key, check in SAFETY_CHECKS.items():

        response = responses.get(key, "Not assessed")

        if response == "Present":

            flagged.append({
                "issue": check["label"],
                "recommendation": check["recommendation"],
            })

        elif response != "Not observed":

            uncertain.append(check["label"])

    return {
        "flagged": flagged,
        "uncertain": uncertain,
        "flagged_count": len(flagged),
        "uncertain_count": len(uncertain),
    }


def safety_assessment_panel(result):

    detections = result.get("detections", [])

    analysis_id = result["analysis_id"]

    safety_detections = [
        item for item in detections
        if item.get("safety_flag", False)
    ]

    review_detections = [
        item for item in detections
        if item.get("manual_review", False)
    ]

    st.subheader("Safety assessment")

    st.caption(
        "AI and manual-review safety indicators combined with "
        "a separate manual inspection checklist."
    )

    cols = st.columns(3)

    cols[0].metric(
        "Safety flags",
        len(safety_detections),
    )

    cols[1].metric(
        "Manual-review predictions",
        len(review_detections),
    )

    cols[2].metric(
        "Trained classes",
        13,
    )

    if safety_detections:

        st.warning(
            f"{len(safety_detections)} potentially "
            "safety-sensitive component records "
            "require specialist verification."
        )

        for item in safety_detections:

            with st.expander(
                f"{item['class_name']} — "
                f"{item['confidence']:.1%} original AI confidence"
            ):

                st.write(
                    item.get("precaution", "")
                )

                st.write(
                    item.get("recommendation", "")
                )

    else:

        st.info(
            "No predefined safety flags are present in this record. "
            "This does not establish that the PCB is safe."
        )

    st.divider()

    st.subheader("Model coverage limitations")

    st.warning(
        "Batteries, transformers and heat sinks are not "
        "separate trained detection classes in this model."
    )

    st.markdown("""
The model cannot verify:

- Residual electrical charge.
- Toxic or hazardous material composition.
- Electrical functionality.
- Internal component damage.
- Actual suitability for reuse.
- Absence of hazardous components.
    """)

    st.divider()

    st.subheader("Manual inspection checklist")

    st.caption(
        "Record visible observations only. Do not dismantle, "
        "energize or physically test components for this checklist."
    )

    responses = {}

    for key, check in SAFETY_CHECKS.items():

        responses[key] = st.radio(
            check["label"],
            [
                "Not assessed",
                "Present",
                "Not observed",
                "Unsure",
            ],
            horizontal=True,
            key=f"{analysis_id}_safety_{key}",
        )

    assessment = evaluate_manual_checks(responses)

    st.divider()

    st.subheader("Inspection summary")

    left, right = st.columns(2)

    left.metric(
        "Reported concerns",
        assessment["flagged_count"],
    )

    right.metric(
        "Unresolved checks",
        assessment["uncertain_count"],
    )

    if assessment["flagged"]:

        st.error(
            "Potential safety concerns reported. "
            "Specialist assessment is required."
        )

        for issue in assessment["flagged"]:

            st.markdown(
                f"**{issue['issue']}**"
            )

            st.write(
                issue["recommendation"]
            )

    if assessment["uncertain"]:

        st.warning(
            "The manual assessment is incomplete "
            "or contains uncertain observations."
        )

    if (
        not assessment["flagged"]
        and not assessment["uncertain"]
    ):

        st.info(
            "No visible concerns were reported in the "
            "manual checklist. This is not a safety clearance."
        )

    # Generate a separate manual inspection record.

    lines = [
        "# Manual PCB Safety Inspection",
        "",
        f"Analysis ID: {analysis_id}",
        "",
        "## AI-generated indicators",
        "",
        f"- AI safety flags: {len(safety_detections)}",
        f"- Manual-review predictions: {len(review_detections)}",
        "",
        "## Manual observations",
        "",
    ]

    for key, check in SAFETY_CHECKS.items():

        lines.append(
            f"- {check['label']}: {responses[key]}"
        )

    lines.extend([
        "",
        "## Inspection summary",
        "",
        f"- Reported concerns: {assessment['flagged_count']}",
        f"- Unresolved checks: {assessment['uncertain_count']}",
        "",
        "## Recommended follow-up",
        "",
    ])

    for issue in assessment["flagged"]:

        lines.append(
            f"- {issue['issue']}: "
            f"{issue['recommendation']}"
        )

    lines.extend([
        "",
        "## Disclaimer",
        "",
        SAFETY_DISCLAIMER,
        "",
        "Manual observations do not constitute "
        "electrical or chemical safety certification.",
    ])

    st.download_button(
        "Download manual safety assessment",
        data="\n".join(lines),
        file_name=(
            f"Safety_Assessment_{analysis_id[:8]}.md"
        ),
        mime="text/markdown",
        key=f"{analysis_id}_safety_download",
        use_container_width=True,
    )

    st.caption(
        "Manual observations are session-based. "
        "Download the assessment to retain a copy. "
        "Existing database records and AI reports "
        "are not modified."
    )

    st.divider()

    st.caption(SAFETY_DISCLAIMER)