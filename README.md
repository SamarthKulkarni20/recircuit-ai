# ReCircuit AI

**AI-Based PCB Component Detection and Safe Material-Recovery Planner for E-Waste Recycling**

An undergraduate Environmental Studies project combining computer vision and explainable recovery rules to support preliminary e-waste assessment. The application detects visible components in PCB photographs, offers an interactive human-review workflow and generates recovery recommendations for manual verification.

![Python](https://img.shields.io/badge/Python-3.11-3776AB) ![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-FF4B4B) ![YOLO](https://img.shields.io/badge/Detection-YOLO26n-059669) ![SQLite](https://img.shields.io/badge/Storage-SQLite-003B57)

## Features

- PCB image upload, confidence controls and optional tiled inference.
- Interactive numbered bounding boxes, filtering, zoom and component crops.
- Manual class correction, uncertainty marking, original-prediction restoration and sequential review navigation.
- Persistent SQLite review records and audit history.
- Explainable, priority-based recovery recommendations and manual safety assessment.
- Original and reviewed PDF/Markdown reports, plus CSV exports.
- Dashboard, saved analysis history and model performance page.

## Architecture

```mermaid
flowchart TD
    A[PCB photograph] --> B[Image validation and optional tiling]
    B --> C[YOLO26n detection]
    C --> D[Bounding box merging]
    D --> E[Rule-based recovery classification]
    E --> F[Interactive human review]
    F --> G[Updated recovery recommendations and safety flags]
    G --> H[SQLite and review audit]
    G --> I[PDF, Markdown and CSV exports]
```

## Model and dataset

The primary dataset is [ParsaVictor PCB Component Detection](https://huggingface.co/datasets/ParsaVictor/pcb-component-detection). Cleaning excluded 249 training images because of identified exact duplicates or potential cross-split board overlap. The retained dataset contains 3,369 image tiles: 2,756 training, 321 validation and 292 test. This cleaning does not prove complete physical-board independence.

The model was trained for 50 epochs at 1024-pixel input resolution. The best validation checkpoint was epoch 45. The held-out test set contains 292 tiles and 10,250 annotated instances.

| Metric | Best validation | Held-out test |
| --- | ---: | ---: |
| Precision | 49.21% | 51.19% |
| Recall | 48.58% | 46.86% |
| mAP@50 | 45.17% | 40.21% |
| mAP@50–95 | 28.47% | 23.95% |

These are class-averaged object detection metrics, not overall classification accuracy or measures of actual recovery effectiveness. Human corrections do not change the trained model or these metrics. Supplementary [Roboflow 100 PCB dataset](https://universe.roboflow.com/roboflow-100/printed-circuit-board) experiments are deferred and are not included in the reported results.

### Supported detection classes

Resistor, Capacitor, Electrolytic Capacitor, IC, Inductor, Diode, LED, Transistor, Oscillator, Connector, Switch/Button, Other and Marker (non-component marking).

## Local installation (Windows PowerShell)

Use Python 3.11. From the repository root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

Place an authorized copy of the project's trained checkpoint at `models/pcb_yolo.pt`. The checkpoint must use the expected 13-class mapping. Do not substitute arbitrary pretrained weights. The checkpoint and datasets are deliberately excluded from this repository; a fresh clone alone cannot run actual component inference.

The original training artifacts can optionally be placed under `reports/training/` to populate the Model Performance page. Without those files the application may show an unavailable-metrics warning. Runtime folders and the database are initialized locally.

```powershell
python -m pytest tests -v
python -m streamlit run app.py
```

Open <http://localhost:8501>.

## Source layout

```text
app.py                  Streamlit application
config.py               Paths and inference configuration
detection.py            Image loading, tiling and detection
recovery_rules.py        Recovery categories and recommendations
database.py              SQLite persistence
visualization.py         Interactive inspection and review
inspection_render.py     Annotation rendering
review.py                Manual review and audit logic
review_navigation.py     Sequential component navigation
report_generator.py      Recovery report generation
reviewed_reports.py      Reviewed report generation
safety_assessment.py     Manual safety assessment
model_performance.py     Evaluation dashboard
ui/                      Theme components
assets/                  Original UI branding and styles
tests/                   Automated tests
.streamlit/config.toml   Application theme configuration
```

## Limitations and safety

This is an experimental decision-support prototype, not an industrial inspection or certified safety tool. Rare or small components can be missed or confused, and high-confidence predictions can be wrong. Batteries, transformers and heat sinks are not dedicated detection classes. Manual review can correct existing detections but cannot establish electrical safety, functionality or chemical composition; missed components still require independent inspection. Recovery distributions are based on predicted or reviewed counts, not measured material masses, actual recycling rates or monetary value. The manual safety checklist is separate from the saved component review records. Follow authorized e-waste handling procedures and specialist guidance.

## Data and licensing

The primary dataset, derivative checkpoint, third-party board imagery, generated analyses and raw training artifacts are not distributed here. Consult the respective dataset/model terms and obtain any required permissions before sharing them. Ultralytics and other dependencies remain subject to their own licenses. No blanket redistribution license is asserted for third-party materials. Verify the appropriate source-code license before making the repository public.

## Future work

Cross-dataset evaluation, annotation harmonization, improved rare-class detection, independent full-board testing, and more comprehensive human review tools.
