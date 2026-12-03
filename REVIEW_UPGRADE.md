# ReCircuit AI — Reviewed Component Inspector

Apply to the project root after installing the previous ReCircuit UI upgrade. Stop Streamlit first. Back up the Python files and SQLite database before extracting. The application adds a component_reviews table automatically; existing analysis records remain readable. No model retraining or additional packages are required.

## Workflow
1. Open Analyze PCB or Analysis History and load a saved analysis.
2. Numbered boxes are the default. Hover over component centers; select a component to highlight it. Use selected-only mode, detected-region focus, or confidence/category/review filters to reduce clutter.
3. Under Review selected component, accept the current identity, correct its class, request specialist identification, or restore the original AI record. Corrections and uncertainty require a short reason.
4. Saving updates the effective classification, recovery route, safety flags, summary, and dashboard counts in a transaction. The original confidence and original classification remain in the audit history. Restore reinstates original AI values and flags; it does not remove the audit history. Existing safety flags are retained on ordinary reclassification, not automatically cleared.
5. In Reports, generate reviewed PDF and Markdown files after every review revision. Original reports are preserved separately. Reviewed report downloads are session-based and can be regenerated after restarting.
6. CSV downloads cover visible predictions and review events. Filters affect display only; saved counts reflect the full reviewed record.

## Verify
Run `python -m pytest tests -v` and `python -m streamlit run app.py` in the existing virtual environment. The included nine tests were run on synthetic images and temporary SQLite databases. Live Streamlit rendering and model inference were not tested in the build environment. Manual safety checklist remains separate and session-based. No new detections, bounding box editing, false-positive deletion or new trained classes are added. Human identification is preliminary, not a safety clearance. The original held-out model performance metrics are unchanged.
