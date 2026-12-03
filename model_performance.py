import json

import pandas as pd
import streamlit as st
import plotly.express as px

from config import BASE_DIR


TRAINING_DIR = BASE_DIR / "reports" / "training"

METRICS_PATH = TRAINING_DIR / "final_metrics.json"

CLASS_METRICS_PATH = (
    TRAINING_DIR / "test_per_class_metrics.csv"
)


def performance_page():

    st.title("Model Performance")

    st.caption(
        "Training results, held-out evaluation "
        "and component-level detection performance."
    )

    st.divider()

    if not METRICS_PATH.is_file():

        st.warning("Training metrics file not found.")
        st.code(str(METRICS_PATH))
        return

    metrics = json.loads(
        METRICS_PATH.read_text(encoding="utf-8")
    )

    test = metrics["test"]
    validation = metrics["validation"]

    st.subheader("Held-out test performance")

    cols = st.columns(4)

    cols[0].metric(
        "Precision",
        f"{test['precision']:.2%}",
    )

    cols[1].metric(
        "Recall",
        f"{test['recall']:.2%}",
    )

    cols[2].metric(
        "mAP@50",
        f"{test['map50']:.2%}",
    )

    cols[3].metric(
        "mAP@50–95",
        f"{test['map50_95']:.2%}",
    )

    st.caption(
        "Class-averaged object detection metrics "
        "evaluated on 292 held-out PCB image tiles."
    )

    st.divider()

    st.subheader("Training overview")

    cols = st.columns(4)

    cols[0].metric(
        "Completed epochs",
        metrics["completed_epochs"],
    )

    cols[1].metric(
        "Best epoch",
        metrics["best_validation_epoch"],
    )

    cols[2].metric(
        "Test images",
        metrics["test_images"],
    )

    cols[3].metric(
        "Test instances",
        f"{metrics['test_instances']:,}",
    )

    tabs = st.tabs([
        "Evaluation comparison",
        "Component performance",
        "Training curves",
        "Confusion matrices",
        "Technical specifications",
    ])

    # ---------------------------------------------
    # Validation versus test
    # ---------------------------------------------

    with tabs[0]:

        rows = []

        metric_names = {
            "precision": "Precision",
            "recall": "Recall",
            "map50": "mAP@50",
            "map50_95": "mAP@50–95",
        }

        for key, label in metric_names.items():

            rows.extend([
                {
                    "Metric": label,
                    "Dataset": "Validation",
                    "Score": validation[key],
                },
                {
                    "Metric": label,
                    "Dataset": "Held-out test",
                    "Score": test[key],
                },
            ])

        df = pd.DataFrame(rows)

        fig = px.bar(
            df,
            x="Metric",
            y="Score",
            color="Dataset",
            barmode="group",
            text_auto=".1%",
            color_discrete_map={
                "Validation": "#64748B",
                "Held-out test": "#10B981",
            },
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            yaxis_tickformat=".0%",
            yaxis_range=[0, 1],
            height=450,
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
        )

        st.info(
            "The held-out test mAP@50 is approximately "
            "4.96 percentage points below the best "
            "validation result."
        )

    # ---------------------------------------------
    # Per-class performance
    # ---------------------------------------------

    with tabs[1]:

        if CLASS_METRICS_PATH.is_file():

            class_df = pd.read_csv(
                CLASS_METRICS_PATH
            )

            selected_metric = st.selectbox(
                "Evaluation metric",
                [
                    "mAP50",
                    "mAP50-95",
                    "Precision",
                    "Recall",
                ],
            )

            sorted_df = class_df.sort_values(
                selected_metric,
                ascending=True,
            )

            fig = px.bar(
                sorted_df,
                x=selected_metric,
                y="Component",
                orientation="h",
                text_auto=".1%",
                color=selected_metric,
                color_continuous_scale=[
                    "#B45309",
                    "#64748B",
                    "#10B981",
                ],
                range_color=[0, 1],
            )

            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                xaxis_tickformat=".0%",
                xaxis_range=[0, 1.05],
                yaxis_title=None,
                coloraxis_showscale=False,
                height=600,
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
            )

            st.dataframe(
                class_df,
                hide_index=True,
                use_container_width=True,
                column_config={
                    name: st.column_config.NumberColumn(
                        name,
                        format="%.4f",
                    )
                    for name in [
                        "Precision",
                        "Recall",
                        "mAP50",
                        "mAP50-95",
                    ]
                },
            )

            st.download_button(
                "Download evaluation metrics",
                data=CLASS_METRICS_PATH.read_bytes(),
                file_name="test_per_class_metrics.csv",
                mime="text/csv",
            )

        else:

            st.warning(
                "Per-class evaluation file unavailable."
            )

        st.subheader("Performance interpretation")

        st.success(
            "Electrolytic capacitors and ICs achieve "
            "the highest test AP@50 scores: "
            "85.57% and 83.57%, respectively."
        )

        st.warning(
            "Inductors, diodes and switches/buttons "
            "have substantially lower detection performance. "
            "Their predictions require careful verification."
        )

    # ---------------------------------------------
    # Training curves
    # ---------------------------------------------

    with tabs[2]:

        for filename, title in [
            ("results.png", "Training and validation curves"),
            ("BoxF1_curve.png", "Validation F1-confidence curve"),
            ("BoxPR_curve.png", "Validation precision-recall curve"),
        ]:

            path = TRAINING_DIR / filename

            if path.is_file():

                st.markdown(f"#### {title}")

                st.image(
                    str(path),
                    use_container_width=True,
                )

        st.caption(
            "Training completed after 50 epochs. "
            "The highest recorded validation mAP@50–95 "
            "occurred at epoch 45."
        )

    # ---------------------------------------------
    # Confusion matrices
    # ---------------------------------------------

    with tabs[3]:

        split = st.radio(
            "Evaluation dataset",
            ["Held-out test", "Validation"],
            horizontal=True,
        )

        directory = (
            TRAINING_DIR / "evaluation" / "held_out_test"
            if split == "Held-out test"
            else TRAINING_DIR
        )

        for filename, title in [
            (
                "confusion_matrix_normalized.png",
                "Normalized confusion matrix",
            ),
            (
                "confusion_matrix.png",
                "Raw confusion matrix",
            ),
        ]:

            path = directory / filename

            if path.is_file():

                st.markdown(f"#### {title}")

                st.image(
                    str(path),
                    use_container_width=True,
                )

            else:

                st.caption(f"{title} unavailable.")

        st.caption(
            "Rows represent predicted classes and columns "
            "represent ground-truth classes. Background "
            "entries represent unmatched predictions or "
            "unmatched ground-truth objects."
        )

    # ---------------------------------------------
    # Technical specifications
    # ---------------------------------------------

    with tabs[4]:

        specifications = {
            "Architecture": "YOLO26n",
            "Training epochs": "50",
            "Best validation epoch": "45",
            "Input resolution": "1024 × 1024",
            "Training images": "2,756",
            "Validation images": "321",
            "Test images": "292",
            "Detection classes": "13",
            "Training hardware": "NVIDIA Tesla T4",
            "Fused model parameters": "2,392,651",
            "Fused model layers": "121",
            "Computational complexity": "5.4 GFLOPs",
            "GPU inference time": "10.7 ms per image",
            "Framework": "Ultralytics 8.4.223",
            "Local inference device": "CPU",
        }

        st.dataframe(
            pd.DataFrame(
                specifications.items(),
                columns=["Specification", "Value"],
            ),
            hide_index=True,
            use_container_width=True,
        )

        st.caption(
            "GPU inference speed was measured during "
            "held-out tile evaluation. Local CPU-based "
            "tiled inference has different performance."
        )

    st.divider()

    st.warning(
        "The model is an experimental decision-support "
        "prototype. Evaluation metrics do not establish "
        "industrial reliability or component safety."
    )