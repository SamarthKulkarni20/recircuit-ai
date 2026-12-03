import uuid
import time
import json
from visualization import interactive_pcb_view
from reviewed_reports import build_reviewed_reports
from model_performance import performance_page
from safety_assessment import safety_assessment_panel
from ui.theme import apply_theme, heading, metric, hero
from pathlib import Path

import pandas as pd
import streamlit as st
import plotly.express as px

from config import (
    APP_NAME,
    PROJECT_TITLE,
    APP_VERSION,
    MODEL_PATH,
    ANNOTATED_DIR,
    OUTPUT_DIR,
    REPORTS_DIR,
    CLASS_NAMES,
    CONFIDENCE_THRESHOLD,
    MAX_UPLOAD_MB,
    SAFETY_DISCLAIMER,
    initialize_directories,
)

from detection import (
    model_available,
    load_image,
    detect_components,
    annotate_image,
    save_image,
)

from recovery_rules import (
    analyze_detections,
    generate_summary,
)

from database import (
    initialize_database,
    save_analysis,
    get_analysis,
    get_recent_analyses,
    get_dashboard_stats,
)

from report_generator import (
    aggregate_components,
    generate_pdf_report,
    generate_markdown_report,
)


# =================================================
# APPLICATION CONFIGURATION
# =================================================

st.set_page_config(
    page_title="ReCircuit AI",
    page_icon="♻",
    layout="wide",
    initial_sidebar_state="expanded",
)

initialize_directories()
initialize_database()

ORIGINAL_DIR = OUTPUT_DIR / "original"
ORIGINAL_DIR.mkdir(parents=True, exist_ok=True)

CATEGORY_COLORS = {
    "Safety inspection": "#EF4444",
    "Potential reuse": "#22C55E",
    "Material recovery": "#3B82F6",
    "Recycling": "#06B6D4",
    "Manual inspection": "#F59E0B",
    "Non-component marking": "#94A3B8",
}


# =================================================
# CUSTOM STYLING
# =================================================

apply_theme()

# =================================================
# SHARED UI COMPONENTS
# =================================================

def page_heading(title, description):

    heading(title, description)


def show_metrics(summary):

    cols = st.columns(4)

    cols[0].metric(
        "Total detections",
        summary["total_detections"],
    )

    cols[1].metric(
        "Estimated components",
        summary["total_components"],
    )

    cols[2].metric(
        "Safety flags",
        summary["safety_flags"],
    )

    cols[3].metric(
        "Manual review",
        summary["manual_review_count"],
    )


def show_category_chart(category_counts):

    if not category_counts:

        st.info("No recovery category data available.")
        return

    df = pd.DataFrame(
        category_counts.items(),
        columns=["Category", "Count"],
    )

    fig = px.pie(
        df,
        names="Category",
        values="Count",
        hole=0.70,
        color="Category",
        color_discrete_map=CATEGORY_COLORS,
    )

    fig.update_traces(
        textposition="inside",
        textinfo="percent",
        marker=dict(line=dict(color="#111d2d", width=3)),
    )

    fig.update_layout(
        template="plotly_dark",
        font=dict(color="#cbd5e1", size=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=20, b=20, l=20, r=20),
        legend=dict(
            orientation="h",
            y=-0.15,
        ),
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )


def show_component_chart(component_counts):

    if not component_counts:

        st.info("No component data available.")
        return

    df = pd.DataFrame(
        component_counts.items(),
        columns=["Component", "Count"],
    )

    df = df.sort_values(
        "Count",
        ascending=True,
    )

    fig = px.bar(
        df,
        x="Count",
        y="Component",
        orientation="h",
        text="Count",
    )

    fig.update_traces(
        marker_color="#34D399",
        marker_line_width=0,
        textposition="auto",
    )

    fig.update_layout(
        template="plotly_dark",
        font=dict(color="#cbd5e1", size=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=20, b=20, l=20, r=20),
        xaxis_title="Detected quantity",
        yaxis_title=None,
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )


def show_safety_alerts(detections):

    flagged = [
        item for item in detections
        if item.get("safety_flag")
    ]

    st.subheader("Safety assessment")

    if flagged:

        st.warning(
            f"{len(flagged)} potentially safety-sensitive "
            "component detections require specialist inspection."
        )

        groups = aggregate_components(flagged)

        for item in groups:

            st.markdown(
                f"**{item['component']} — "
                f"{item['count']} detection(s)**"
            )

            st.write(item["precaution"])

    else:

        st.info(
            "No predefined safety-sensitive components "
            "were flagged. This does not establish "
            "that the PCB is safe."
        )

    st.caption(
        "Batteries are not a dedicated detection class "
        "in the current model."
    )


def show_inventory(detections):

    groups = aggregate_components(detections)

    if not groups:

        st.info("No components detected.")
        return

    rows = []

    for item in groups:

        rows.append({
            "Component": item["component"],
            "Quantity": item["count"],
            "Mean AI confidence": item["average_confidence"],
            "Recovery category": item["category"],
            "Priority": item["priority"],
            "Manual review": item["manual_review"],
        })

    df = pd.DataFrame(rows)
    search = st.text_input("Search component inventory", key="inventory_search")
    if search:
        df = df[df["Component"].str.contains(search, case=False, regex=False)]
    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Mean AI confidence":
                st.column_config.ProgressColumn(
                    "Mean AI confidence",
                    min_value=0,
                    max_value=1,
                    format="%.2f",
                ),
        },
    )


def show_recommendations(detections):

    groups = aggregate_components(detections)

    for item in sorted(groups, key=lambda item: item["priority"]):

        if item["category"] == "Non-component marking":
            continue

        title = (
            f"{item['component']} | "
            f"{item['category']} | "
            f"Quantity: {item['count']}"
        )

        with st.expander(title):

            st.markdown("**Possible materials**")
            st.write(item["materials"])

            st.markdown("**Recommended recovery route**")
            st.write(item["recommendation"])

            st.markdown("**Precautions**")
            st.write(item["precaution"])

            if item["manual_review"]:
                st.warning("Manual verification required.")


def show_downloads(result):

    st.subheader("Report center")
    st.caption("Download the saved decision-support record for this analysis.")

    analysis_id = result["analysis_id"]

    events = result.get("review_events", [])
    if events:
        st.info("Manual reviews exist. Generate updated reports from the current reviewed record. The original AI reports remain unchanged.")
        cache_key = f"reviewed_report_{analysis_id}"
        revision = events[-1]["review_id"]
        if st.button("Generate reviewed PDF and Markdown", key=f"generate_{analysis_id}", type="primary"):
            try:
                st.session_state[cache_key] = (revision, build_reviewed_reports(result))
            except Exception as error:
                st.error(f"Report generation failed: {error}")
        saved = st.session_state.get(cache_key)
        if saved and saved[0] == revision:
            a,b = st.columns(2)
            a.download_button("Reviewed PDF", saved[1][0], file_name=f"PCB_Reviewed_{analysis_id[:8]}.pdf", mime="application/pdf", key=f"reviewed_pdf_{analysis_id}")
            b.download_button("Reviewed Markdown", saved[1][1], file_name=f"PCB_Reviewed_{analysis_id[:8]}.md", mime="text/markdown", key=f"reviewed_md_{analysis_id}")
        st.caption("Original AI reports below are historical snapshots and do not include the manual reviews.")

    pdf_path = result.get("report_path")

    markdown_path = (
        REPORTS_DIR / f"{analysis_id}.md"
    )

    cols = st.columns(2)

    if pdf_path and Path(pdf_path).is_file():

        cols[0].download_button(
            label="Download original AI PDF" if events else "Download PDF report",
            data=Path(pdf_path).read_bytes(),
            file_name=f"PCB_Report_{analysis_id[:8]}.pdf",
            mime="application/pdf",
            key=f"pdf_{analysis_id}",
            use_container_width=True,
        )

    else:

        cols[0].caption("PDF report unavailable.")

    if markdown_path.is_file():

        cols[1].download_button(
            label="Download original AI Markdown" if events else "Download Markdown report",
            data=markdown_path.read_bytes(),
            file_name=f"PCB_Report_{analysis_id[:8]}.md",
            mime="text/markdown",
            key=f"md_{analysis_id}",
            use_container_width=True,
        )

    else:

        cols[1].caption("Markdown report unavailable.")


# =================================================
# ANALYSIS RESULTS
# =================================================

def display_analysis(result):

    summary = result["summary"]
    detections = result["detections"]

    st.subheader("Analysis results")

    st.caption(
        f"Analysis ID: {result['analysis_id']}"
    )

    show_metrics(summary)
    if result.get("review_events"):
        st.info("This analysis includes manual review. Inventory, recovery routes and safety flags reflect the reviewed record; confidence refers to the original AI prediction.")

    if summary["total_detections"] == 0:

        st.warning(
            "No detections met the selected confidence "
            "threshold. This does not establish that "
            "the board contains no components or hazards."
        )

    tabs = st.tabs([
        "Visual results",
        "Component inventory",
        "Recovery plan",
        "Safety assessment",
        "Reports",
    ])

    with tabs[0]:

        interactive_pcb_view(result)

        st.markdown("#### Recovery category legend")

        legend_columns = st.columns(3)

        for index, (category, color) in enumerate(
            CATEGORY_COLORS.items()
        ):

            with legend_columns[index % 3]:

                st.markdown(
                    f'<span style="color:{color}">●</span> '
                    f'{category}',
                    unsafe_allow_html=True,
                )

        st.divider()

        st.subheader("Recovery distribution")

        st.caption(
            "Charts represent the complete saved analysis, "
            "not the current visualization filters."
        )

        chart_left, chart_right = st.columns(2)

        with chart_left:

            show_category_chart(
                summary["category_counts"]
            )

        with chart_right:

            show_component_chart(
                summary["component_counts"]
            )

    with tabs[1]:

        show_inventory(detections)

        with st.expander("Individual detection records"):

            if detections:

                df = pd.DataFrame(detections)

                columns = [
                    "_display_id",
                    "class_name",
                    "original_class",
                    "review_status",
                    "confidence",
                    "category",
                    "priority",
                    "manual_review",
                ]

                st.dataframe(
                    df[columns].rename(columns={"_display_id": "ID", "confidence": "Original AI confidence"}),
                    use_container_width=True,
                    hide_index=True,
                )

    with tabs[2]:

        st.subheader("Recommended recovery routes")

        show_recommendations(detections)

    with tabs[3]:

        safety_assessment_panel(result)

    with tabs[4]:

        show_downloads(result)

    st.divider()
    st.caption(SAFETY_DISCLAIMER)


# =================================================
# PAGE 1: DASHBOARD
# =================================================

def dashboard_page():

    hero()
    left, right = st.columns(2)
    left.button("Start PCB analysis", type="primary", use_container_width=True,
                on_click=navigate, args=("Analyze PCB",))
    right.button("Explore model analytics", use_container_width=True,
                 on_click=navigate, args=("Model Performance",))
    stats = get_dashboard_stats()
    st.subheader("Recovery intelligence")
    cols = st.columns(4)
    for col, label, value, detail, color in zip(cols,
        ["PCB analyses", "Estimated components", "Safety flags", "Manual reviews"],
        [stats['total_analyses'], stats['total_components'], stats['safety_flags'], stats['manual_review_count']],
        ["Saved records", "Visual predictions", "Specialist inspection", "Verification required"],
        ["#34D399", "#22D3EE", "#F87171", "#FBBF24"]):
        with col:
            metric(label, f"{value:,}", detail, color)

    st.caption(
        "Cumulative AI detections and manual reviews across saved analyses. "
        "Repeated analyses may count the same physical "
        "components more than once."
    )

    st.divider()

    categories = stats["category_counts"]

    st.subheader("Environmental recovery overview")

    recovery_cols = st.columns(4)

    recovery_cols[0].metric(
        "Potential reuse",
        categories.get("Potential reuse", 0),
    )

    recovery_cols[1].metric(
        "Material recovery",
        categories.get("Material recovery", 0),
    )

    recovery_cols[2].metric(
        "Recycling",
        categories.get("Recycling", 0),
    )

    recovery_cols[3].metric(
        "Safety inspection",
        categories.get("Safety inspection", 0),
    )

    if stats["total_analyses"] > 0:

        left, right = st.columns(2)

        with left:

            with st.container(border=True):

                st.markdown("#### Recovery distribution")

                show_category_chart(
                    stats["category_counts"]
                )

        with right:

            with st.container(border=True):

                st.markdown("#### Component distribution")

                show_component_chart(
                    stats["component_counts"]
                )

    else:

        st.info(
            "Upload a PCB photograph from the Analyze PCB "
            "page to begin generating recovery statistics."
        )

    st.divider()

    st.subheader("Model evaluation")

    metrics_path = (
        OUTPUT_DIR.parent
        / "reports"
        / "training"
        / "final_metrics.json"
    )

    if metrics_path.is_file():

        metrics = json.loads(
            metrics_path.read_text(encoding="utf-8")
        )

        test = metrics["test"]

        cols = st.columns(4)

        cols[0].metric(
            "Test precision",
            f"{test['precision']:.2%}",
        )

        cols[1].metric(
            "Test recall",
            f"{test['recall']:.2%}",
        )

        cols[2].metric(
            "Test mAP@50",
            f"{test['map50']:.2%}",
        )

        cols[3].metric(
            "Test mAP@50–95",
            f"{test['map50_95']:.2%}",
        )

        st.caption(
            "Held-out evaluation on 292 PCB image tiles. "
            "Detailed results are available on the "
            "Model Performance page."
        )

    else:

        st.caption("Training metrics unavailable.")

    st.divider()

    left, right = st.columns([2, 1])

    with left:

        st.subheader("Recent analyses")

        recent = get_recent_analyses(limit=5)

        if recent:

            df = pd.DataFrame(recent)

            df = df[[
                "filename",
                "total_components",
                "safety_flags",
                "manual_review_count",
            ]].rename(columns={
                "filename": "Image",
                "total_components": "Components",
                "safety_flags": "Safety flags",
                "manual_review_count": "Manual review",
            })

            st.dataframe(
                df,
                use_container_width=True,
                hide_index=True,
            )

        else:

            st.info("No saved analyses.")

    with right:

        st.subheader("System status")

        if model_available():

            st.success("Model weights available")

        else:

            st.warning("Model weights missing")

        st.success("SQLite database initialized")

        st.caption("Inference device: CPU")
        st.caption("Report formats: PDF and Markdown")
        st.caption(f"Application version: {APP_VERSION}")

    st.divider()

    st.caption(SAFETY_DISCLAIMER)


# =================================================
# PAGE 2: ANALYZE PCB
# =================================================

def analyze_page():

    page_heading(
        "AI Inspector",
        "Upload a circuit board image and generate "
        "a preliminary environmental recovery plan.",
    )

    if not model_available():

        st.warning(
            "The trained detection model is not installed yet."
        )

        st.code(str(MODEL_PATH))

        st.info(
            "Image upload and preview are available, "
            "but AI detection will be enabled only "
            "after trained weights are installed."
        )

    uploaded_file = st.file_uploader(
        "Upload a PCB photograph",
        type=["jpg", "jpeg", "png"],
        help=f"Maximum file size: {MAX_UPLOAD_MB} MB",
    )

    settings_left, settings_right = st.columns(2)

    with settings_left:

        confidence = st.slider(
            "Detection confidence threshold",
            min_value=0.10,
            max_value=0.90,
            value=float(CONFIDENCE_THRESHOLD),
            step=0.05,
        )

        use_tiling = st.checkbox(
            "Enable tiled inference",
            value=True,
            help=(
                "Recommended for high-resolution "
                "PCB photographs."
            ),
        )

    with settings_right:

        show_labels = st.checkbox(
            "Show component labels",
            value=True,
        )

        show_confidence = st.checkbox(
            "Show confidence scores",
            value=True,
        )

    if uploaded_file is not None:

        try:

            image = load_image(
                uploaded_file.getvalue()
            )

        except ValueError as error:

            st.error(str(error))
            return

        height, width = image.shape[:2]

        preview_left, preview_right = st.columns([2, 1])

        with preview_left:

            st.image(
                image,
                caption="Uploaded PCB photograph",
                use_container_width=True,
            )

        with preview_right:

            st.markdown("#### Image information")

            st.write("Filename:", uploaded_file.name)
            st.write("Width:", width, "px")
            st.write("Height:", height, "px")

            st.write(
                "Size:",
                f"{uploaded_file.size / 1024**2:.2f} MB",
            )

        run_analysis = st.button(
            "Run AI inspection",
            type="primary",
            disabled=not model_available(),
            use_container_width=True,
        )

        if run_analysis:

            analysis_id = uuid.uuid4().hex

            progress = st.progress(0)
            status = st.empty()

            start_time = time.perf_counter()

            try:

                status.info("Running component detection...")

                raw_detections = detect_components(
                    image=image,
                    confidence=confidence,
                    use_tiling=use_tiling,
                    progress_callback=lambda value:
                        progress.progress(float(value)),
                )

                status.info(
                    "Generating recovery recommendations..."
                )

                analyzed = analyze_detections(
                    raw_detections
                )

                summary = generate_summary(analyzed)

                annotated = annotate_image(
                    image,
                    analyzed,
                    show_labels=show_labels,
                    show_confidence=show_confidence,
                )

                original_path = save_image(
                    image,
                    ORIGINAL_DIR / f"{analysis_id}.png",
                )

                annotated_path = save_image(
                    annotated,
                    ANNOTATED_DIR / f"{analysis_id}.png",
                )

                status.info("Generating reports...")

                pdf_path = generate_pdf_report(
                    analysis_id=analysis_id,
                    filename=uploaded_file.name,
                    analyzed_detections=analyzed,
                    summary=summary,
                    annotated_path=annotated_path,
                    confidence_threshold=confidence,
                )

                generate_markdown_report(
                    analysis_id=analysis_id,
                    filename=uploaded_file.name,
                    analyzed_detections=analyzed,
                    summary=summary,
                )

                status.info("Saving analysis...")

                save_analysis(
                    analysis_id=analysis_id,
                    filename=uploaded_file.name,
                    analyzed_detections=analyzed,
                    summary=summary,
                    image_path=original_path,
                    annotated_path=annotated_path,
                    report_path=pdf_path,
                    confidence_threshold=confidence,
                )

                elapsed = time.perf_counter() - start_time

                st.session_state["latest_analysis_id"] = (
                    analysis_id
                )

                progress.progress(1.0)

                status.success(
                    f"Analysis completed in {elapsed:.2f} seconds."
                )

            except Exception as error:

                status.error("Analysis could not be completed.")

                st.error(str(error))

                return

    latest_id = st.session_state.get(
        "latest_analysis_id"
    )

    if latest_id:

        result = get_analysis(latest_id)

        if result:

            st.divider()

            st.caption("Most recent completed analysis")

            display_analysis(result)


# =================================================
# PAGE 3: ANALYSIS HISTORY
# =================================================

def history_page():

    page_heading(
        "Analysis History",
        "Review previously analyzed PCBs and recovery reports.",
    )

    recent = get_recent_analyses(limit=100)

    if not recent:

        st.info("No saved analyses available.")
        return

    query = st.text_input("Search saved analyses", placeholder="Filename or analysis ID")
    if query:
        recent = [item for item in recent if query.lower() in (item["filename"] + " " + item["analysis_id"]).lower()]
    if not recent:
        st.info("No matching analyses.")
        return
    df = pd.DataFrame(recent)

    st.dataframe(
        df[[
            "filename",
            "created_at",
            "total_detections",
            "total_components",
            "safety_flags",
            "manual_review_count",
        ]],
        use_container_width=True,
        hide_index=True,
    )

    options = {
        item["analysis_id"]: (
            f"{item['filename']} | "
            f"{item['created_at'][:19]} UTC | "
            f"{item['analysis_id'][:8]}"
        )
        for item in recent
    }

    selected_id = st.selectbox(
        "Select an analysis",
        options=list(options),
        format_func=lambda value: options[value],
    )

    result = get_analysis(selected_id)

    if result:

        st.divider()

        display_analysis(result)


# =================================================
# PAGE 4: ABOUT PROJECT
# =================================================

def about_page():

    page_heading(
        "About the Project",
        "Methodology, environmental objectives "
        "and technical limitations.",
    )

    st.header(PROJECT_TITLE)

    st.write(
        "This project combines computer vision with "
        "an explainable rule-based recovery engine "
        "to assist preliminary electronic waste assessment."
    )

    st.subheader("Environmental objectives")

    st.markdown("""
    - Improve identification of electronic components.
    - Support preliminary reuse and recycling decisions.
    - Highlight components requiring safety inspection.
    - Encourage authorized electronic waste handling.
    - Generate structured environmental recovery reports.
    """)

    st.subheader("System methodology")

    st.code(
        "PCB Image Upload\n"
        "       |\n"
        "Image Validation and Tiling\n"
        "       |\n"
        "YOLO26n Component Detection\n"
        "       |\n"
        "Bounding Box Merging\n"
        "       |\n"
        "Rule-Based Recovery Classification\n"
        "       |\n"
        "Safety Assessment and Recovery Plan\n"
        "       |\n"
        "PDF / Markdown Report and SQLite Storage",
        language="text",
    )

    st.subheader("Dataset information")

    cols = st.columns(4)

    cols[0].metric("Training images", 2756)
    cols[1].metric("Validation images", 321)
    cols[2].metric("Test images", 292)
    cols[3].metric("Detection classes", 13)

    st.write(
        "The primary dataset was cleaned to remove "
        "identified exact duplicates and potential "
        "cross-split board overlap."
    )

    st.markdown(
        "[Primary PCB component detection dataset]"
        "(https://huggingface.co/datasets/"
        "ParsaVictor/pcb-component-detection)"
    )

    st.subheader("Supported detection classes")

    class_df = pd.DataFrame(
        CLASS_NAMES.items(),
        columns=["Class ID", "Component"],
    )

    st.dataframe(
        class_df,
        hide_index=True,
        use_container_width=True,
    )

    st.subheader("Technology stack")

    stack = pd.DataFrame([
        ["Programming language", "Python"],
        ["Object detection", "Ultralytics YOLO26n"],
        ["Image processing", "OpenCV and Pillow"],
        ["Frontend", "Streamlit"],
        ["Database", "SQLite"],
        ["Visualization", "Plotly"],
        ["Report generation", "ReportLab"],
        ["Testing", "Pytest"],
    ], columns=["Layer", "Technology"])

    st.dataframe(
        stack,
        hide_index=True,
        use_container_width=True,
    )

    st.subheader("Limitations")

    st.markdown("""
    - Predictions depend on image quality and model performance.
    - Rare component classes may have lower detection accuracy.
    - Batteries are not a dedicated detection class.
    - Chemical composition cannot be verified from photographs.
    - Component functionality cannot be established visually.
    - Recovery statistics are count-based, not mass-based.
    - Manual inspection and authorized handling remain necessary.
    """)

    st.warning(SAFETY_DISCLAIMER)


# =================================================
# SIDEBAR AND NAVIGATION
# =================================================

def navigate(page_name):
    st.session_state["rc_navigation"] = page_name


with st.sidebar:
    st.image(str(Path(__file__).parent / "assets" / "logo.svg"), width=56)
    st.markdown("## ReCircuit AI")
    st.caption("Environmental intelligence platform")
    st.divider()
    st.caption("WORKSPACE")
    labels = {"Dashboard": "Overview", "Analyze PCB": "AI Inspector",
              "Analysis History": "Analysis history", "Model Performance": "Model Lab",
              "About Project": "About project"}
    page = st.radio("Navigation", list(labels), format_func=labels.get,
                    key="rc_navigation", label_visibility="collapsed")
    st.divider()
    st.caption("DETECTION ENGINE")
    st.markdown("**YOLO26n**")
    st.caption("13 classes · CPU inference")
    if model_available():
        st.success("Model ready")
    else:
        st.warning("Model weights missing")
    st.divider()
    st.caption(f"Version {APP_VERSION} · EVS research prototype")


# =================================================
# PAGE ROUTER
# =================================================

if page == "Dashboard":

    dashboard_page()

elif page == "Analyze PCB":

    analyze_page()

elif page == "Analysis History":

    history_page()

elif page == "Model Performance":

    performance_page()

elif page == "About Project":

    about_page()