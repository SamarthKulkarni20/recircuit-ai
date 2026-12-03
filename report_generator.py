from pathlib import Path
from datetime import datetime
from collections import Counter
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    LongTable,
    TableStyle,
    Image as PDFImage,
)

from config import (
    PROJECT_TITLE,
    APP_NAME,
    REPORTS_DIR,
    SAFETY_DISCLAIMER,
)


# -------------------------------------------------
# Report styling
# -------------------------------------------------

PRIMARY = colors.HexColor("#174C3C")
SECONDARY = colors.HexColor("#334155")
LIGHT = colors.HexColor("#F1F5F9")
BORDER = colors.HexColor("#CBD5E1")


def get_styles():

    styles = getSampleStyleSheet()

    styles.add(ParagraphStyle(
        name="ReportTitle",
        fontName="Helvetica-Bold",
        fontSize=19,
        leading=24,
        textColor=PRIMARY,
        spaceAfter=12,
    ))

    styles.add(ParagraphStyle(
        name="SectionTitle",
        fontName="Helvetica-Bold",
        fontSize=13,
        leading=17,
        textColor=PRIMARY,
        spaceBefore=14,
        spaceAfter=8,
    ))

    styles.add(ParagraphStyle(
        name="ReportBody",
        fontName="Helvetica",
        fontSize=10,
        leading=14,
        textColor=SECONDARY,
        spaceAfter=6,
    ))

    styles.add(ParagraphStyle(
        name="TableText",
        fontName="Helvetica",
        fontSize=8,
        leading=11,
        textColor=SECONDARY,
    ))

    styles.add(ParagraphStyle(
        name="TableHeader",
        fontName="Helvetica-Bold",
        fontSize=9,
        leading=12,
        textColor=colors.white,
    ))

    return styles


def paragraph(value, style):

    return Paragraph(
        escape(str(value)),
        style
    )


def make_table(headers, rows, widths, styles):

    data = [[
        paragraph(header, styles["TableHeader"])
        for header in headers
    ]]

    for row in rows:

        data.append([
            paragraph(value, styles["TableText"])
            for value in row
        ])

    table = LongTable(
        data,
        colWidths=widths,
        repeatRows=1,
        hAlign="LEFT",
    )

    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), PRIMARY),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        (
            "ROWBACKGROUNDS",
            (0, 1),
            (-1, -1),
            [colors.white, LIGHT],
        ),
    ]))

    return table


# -------------------------------------------------
# Component aggregation
# -------------------------------------------------

def aggregate_components(detections):

    grouped = {}

    for item in detections:

        key = (
            item["class_name"],
            item["category"],
        )

        if key not in grouped:

            grouped[key] = {
                "component": item["class_name"],
                "category": item["category"],
                "priority": item["priority"],
                "count": 0,
                "confidence_sum": 0.0,
                "materials": item.get("materials", ""),
                "recommendation": item.get("recommendation", ""),
                "precaution": item.get("precaution", ""),
                "safety_flag": False,
                "manual_review": False,
            }

        group = grouped[key]

        group["count"] += 1
        group["confidence_sum"] += item["confidence"]

        group["safety_flag"] |= bool(
            item.get("safety_flag", False)
        )

        group["manual_review"] |= bool(
            item.get("manual_review", False)
        )

    results = []

    for group in grouped.values():

        group["average_confidence"] = (
            group.pop("confidence_sum") / group["count"]
        )

        results.append(group)

    return sorted(
        results,
        key=lambda item: (
            item["priority"],
            -item["count"],
            item["component"],
        )
    )


# -------------------------------------------------
# Page header and footer
# -------------------------------------------------

def draw_page(canvas, document):

    canvas.saveState()

    width, height = A4

    canvas.setStrokeColor(PRIMARY)

    canvas.line(
        18 * mm,
        height - 13 * mm,
        width - 18 * mm,
        height - 13 * mm,
    )

    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(SECONDARY)

    canvas.drawString(
        18 * mm,
        height - 10 * mm,
        APP_NAME,
    )

    canvas.line(
        18 * mm,
        15 * mm,
        width - 18 * mm,
        15 * mm,
    )

    canvas.drawString(
        18 * mm,
        10 * mm,
        "Preliminary environmental decision support",
    )

    canvas.drawRightString(
        width - 18 * mm,
        10 * mm,
        f"Page {document.page}",
    )

    canvas.restoreState()


# -------------------------------------------------
# PDF generation
# -------------------------------------------------

def generate_pdf_report(
    analysis_id,
    filename,
    analyzed_detections,
    summary,
    annotated_path=None,
    output_path=None,
    model_name="YOLO26n",
    confidence_threshold=0.35,
    review_events=None,
):

    if output_path is None:

        output_path = (
            REPORTS_DIR / f"{analysis_id}.pdf"
        )

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    document = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=22 * mm,
        bottomMargin=22 * mm,
        title="PCB Environmental Recovery Report",
        author=APP_NAME,
    )

    styles = get_styles()
    story = []

    def heading(value):

        story.append(
            paragraph(value, styles["SectionTitle"])
        )

    def body(value):

        story.append(
            paragraph(value, styles["ReportBody"])
        )

    story.append(paragraph(
        "PCB Environmental Recovery Report",
        styles["ReportTitle"],
    ))

    body(PROJECT_TITLE)
    if review_events:
        body("REVIEWED RECORD — Original AI confidence values are retained; human review does not certify safety.")

    body(f"Analysis ID: {analysis_id}")
    body(f"Image: {filename}")

    body(
        "Generated: "
        + datetime.now().astimezone().strftime(
            "%d %B %Y, %H:%M %Z"
        )
    )

    body(f"Detection model: {model_name}")

    body(
        f"Confidence threshold: "
        f"{confidence_threshold:.0%}"
    )

    # 1. Executive summary

    heading("1. Analysis Summary")

    metrics = [
        ("Total detections", summary["total_detections"]),
        ("Estimated components", summary["total_components"]),
        ("Excluded markings", summary["excluded_markers"]),
        ("Component types", summary["unique_component_types"]),
        ("Safety flags", summary["safety_flags"]),
        ("Manual review required", summary["manual_review_count"]),
    ]

    story.append(make_table(
        ["Metric", "Value"],
        metrics,
        [110 * mm, 64 * mm],
        styles,
    ))

    # 2. Annotated image

    heading("2. Annotated PCB Image")

    if annotated_path and Path(annotated_path).is_file():

        image = PDFImage(str(annotated_path))

        scale = min(
            (174 * mm) / image.imageWidth,
            (110 * mm) / image.imageHeight,
        )

        image.drawWidth = image.imageWidth * scale
        image.drawHeight = image.imageHeight * scale

        story.append(image)
        story.append(Spacer(1, 5 * mm))

        body(
            ("Bounding boxes identify AI detections with reviewed recovery categories. " if review_events else "Bounding boxes indicate model predictions. ") +
            "Colors represent preliminary recovery categories."
        )

    else:

        body("Annotated image not available.")

    # 3. Recovery distribution

    heading("3. Recovery Category Distribution")

    category_rows = []

    total = summary["total_components"]

    for category, count in sorted(
        summary["category_counts"].items(),
        key=lambda item: -item[1],
    ):

        percentage = (
            100 * count / total if total else 0
        )

        category_rows.append([
            category,
            count,
            f"{percentage:.1f}%",
        ])

    if category_rows:

        story.append(make_table(
            ["Recovery category", "Count", "Share"],
            category_rows,
            [104 * mm, 30 * mm, 40 * mm],
            styles,
        ))

    else:

        body("No recoverable components identified.")

    body(
        "Percentages represent detection counts, "
        "not material mass or actual recovery efficiency."
    )

    # 4. Component inventory

    heading("4. Component Inventory")

    groups = aggregate_components(
        analyzed_detections
    )

    inventory_rows = [
        [
            item["component"],
            item["count"],
            f"{item['average_confidence']:.1%}",
            item["category"],
            item["priority"],
        ]
        for item in groups
    ]

    if inventory_rows:

        story.append(make_table(
            [
                "Component",
                "Count",
                "Avg. AI conf.",
                "Recovery route",
                "Priority",
            ],
            inventory_rows,
            [
                46 * mm,
                17 * mm,
                27 * mm,
                64 * mm,
                20 * mm,
            ],
            styles,
        ))

    else:

        body("No components detected.")

    # 5. Safety assessment

    heading("5. Safety Assessment")

    flagged = [
        item for item in groups
        if item["safety_flag"]
    ]

    if flagged:

        for item in flagged:

            body(
                f"{item['component']} "
                f"({item['count']} detections): "
                f"{item['precaution']}"
            )

    else:

        body(
            "No predefined safety-sensitive components "
            "are flagged in this record. This does not "
            "establish that the PCB is safe."
        )

    body(
        "The model does not detect batteries as a "
        "dedicated class. Undetected hazardous materials "
        "may still be present."
    )

    # 6. Recovery recommendations

    heading("6. Material Recovery Recommendations")

    recommendation_rows = [
        [
            item["component"],
            item["materials"],
            item["recommendation"],
        ]
        for item in groups
        if item["category"] != "Non-component marking"
    ]

    if recommendation_rows:

        story.append(make_table(
            [
                "Component",
                "Possible materials",
                "Recommended action",
            ],
            recommendation_rows,
            [
                38 * mm,
                57 * mm,
                79 * mm,
            ],
            styles,
        ))

    else:

        body("No component-specific recommendations available.")

    # 7. Environmental handling

    heading("7. Environmental Handling Guidelines")

    guidelines = [
        "Refer discarded PCBs to authorized e-waste recyclers.",
        "Prioritize professional assessment of safety-sensitive components.",
        "Consider reuse only after appropriate functional and safety testing.",
        "Avoid open burning, uncontrolled heating and chemical extraction.",
        "Do not treat predicted component counts as measured material quantities.",
        "Ensure unidentified components receive manual inspection.",
    ]

    for index, guideline in enumerate(guidelines, 1):

        body(f"{index}. {guideline}")

    # 8. Limitations

    heading("8. Limitations and Disclaimer")

    body(SAFETY_DISCLAIMER)

    body(
        "Predictions may contain missed components, "
        "incorrect classifications or duplicate detections. "
        "Material descriptions are indicative and have "
        "not been chemically verified."
    )

    if review_events:
        heading("9. Manual Component Review Audit")
        body("Current classifications reflect manual review. All confidence values refer to the original AI prediction, not the corrected identity. Manual review is not safety clearance.")
        for event in review_events:
            body(f"Component #{event['display_id']} | {event['action']} | {event['before']['class_name']} -> {event['after']['class_name']} | {event['created_at']} | Note: {event['note'] or 'None'}")

    document.build(
        story,
        onFirstPage=draw_page,
        onLaterPages=draw_page,
    )

    return output_path


# -------------------------------------------------
# Markdown report generation
# -------------------------------------------------

def generate_markdown_report(
    analysis_id,
    filename,
    analyzed_detections,
    summary,
    output_path=None,
    review_events=None,
):

    if output_path is None:

        output_path = (
            REPORTS_DIR / f"{analysis_id}.md"
        )

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    def clean(value):

        return (
            str(value)
            .replace("|", "\\|")
            .replace("\n", " ")
            .replace("\r", " ")
        )

    lines = [
        "# PCB Environmental Recovery Report",
        "",
        f"**Analysis ID:** {clean(analysis_id)}",
        f"**Image:** {clean(filename)}",
        "",
        "## 1. Analysis Summary",
        "",
        f"- Total detections: {summary['total_detections']}",
        f"- Estimated components: {summary['total_components']}",
        f"- Excluded markers: {summary['excluded_markers']}",
        f"- Safety flags: {summary['safety_flags']}",
        f"- Manual review: {summary['manual_review_count']}",
        "",
        "## 2. Recovery Distribution",
        "",
        "| Category | Count |",
        "|---|---:|",
    ]

    for category, count in summary["category_counts"].items():

        lines.append(
            f"| {clean(category)} | {count} |"
        )

    lines.extend([
        "",
        "## 3. Component Inventory",
        "",
        "| Component | Count | Original AI confidence | Category | Priority |",
        "|---|---:|---:|---|---:|",
    ])

    groups = aggregate_components(
        analyzed_detections
    )

    for item in groups:

        lines.append(
            f"| {clean(item['component'])} "
            f"| {item['count']} "
            f"| {item['average_confidence']:.1%} "
            f"| {clean(item['category'])} "
            f"| {item['priority']} |"
        )

    lines.extend([
        "",
        "## 4. Recovery Recommendations",
        "",
    ])

    for item in groups:

        if item["category"] == "Non-component marking":
            continue

        lines.extend([
            f"### {clean(item['component'])}",
            "",
            f"- Possible materials: {clean(item['materials'])}",
            f"- Recommendation: {clean(item['recommendation'])}",
            f"- Precaution: {clean(item['precaution'])}",
            "",
        ])

    lines.extend([
        "## 5. Safety and Limitations",
        "",
        SAFETY_DISCLAIMER,
        "",
        "The model does not detect batteries as a dedicated class.",
        "",
        "Component counts do not represent measured material mass.",
    ])

    if review_events:
        lines.extend(["", "## 6. Manual Component Review Audit", "", "Confidence values refer to original AI predictions, not corrected identities. Manual review is not safety clearance.", ""])
        for event in review_events:
            lines.append(f"- Component #{event['display_id']} | {clean(event['action'])} | {clean(event['before']['class_name'])} -> {clean(event['after']['class_name'])} | {clean(event['created_at'])} | Note: {clean(event['note'] or 'None')}")

    output_path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    return output_path


if __name__ == "__main__":

    from tempfile import TemporaryDirectory

    from recovery_rules import (
        analyze_detections,
        generate_summary,
    )

    # Synthetic detections for report testing only.

    sample = [
        {"class_name": "Resistor", "confidence": 0.95},
        {"class_name": "Resistor", "confidence": 0.91},
        {"class_name": "IC", "confidence": 0.92},
        {"class_name": "Electrolytic Capacitor", "confidence": 0.88},
        {"class_name": "Connector", "confidence": 0.94},
        {"class_name": "LED", "confidence": 0.42},
        {"class_name": "Marker", "confidence": 0.98},
    ]

    analyzed = analyze_detections(sample)
    summary = generate_summary(analyzed)

    test_directory = REPORTS_DIR / "synthetic_test"

    pdf_path = generate_pdf_report(
        analysis_id="SYNTHETIC-TEST-001",
        filename="synthetic_test.jpg",
        analyzed_detections=analyzed,
        summary=summary,
        output_path=test_directory / "test_report.pdf",
    )

    markdown_path = generate_markdown_report(
        analysis_id="SYNTHETIC-TEST-001",
        filename="synthetic_test.jpg",
        analyzed_detections=analyzed,
        summary=summary,
        output_path=test_directory / "test_report.md",
    )

    print("PDF report generated:", pdf_path)
    print("Markdown report generated:", markdown_path)
    print("REPORT GENERATION SUCCESSFUL")