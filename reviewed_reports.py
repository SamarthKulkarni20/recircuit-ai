"""Create reviewed reports without modifying the original AI report files."""
from pathlib import Path
from tempfile import TemporaryDirectory
from PIL import Image
import numpy as np
from inspection_render import render_inspection
from report_generator import generate_pdf_report, generate_markdown_report


def build_reviewed_reports(result):
    events = result['review_events']
    if not events:
        raise ValueError('No manual reviews exist for this analysis.')
    with TemporaryDirectory() as directory:
        root = Path(directory)
        annotated = None
        path = result.get('image_path')
        if path and Path(path).is_file():
            with Image.open(path) as source:
                image = np.array(source.convert('RGB'))
            annotated = root / 'reviewed.png'
            Image.fromarray(render_inspection(image, result['detections'], 'Numbered boxes')).save(annotated)
        common = dict(analysis_id=result['analysis_id'], filename=result['filename'],
                      analyzed_detections=result['detections'], summary=result['summary'], review_events=events)
        pdf = generate_pdf_report(**common, annotated_path=annotated, output_path=root/'reviewed.pdf',
                                  model_name=result['model_name'], confidence_threshold=result['confidence_threshold'])
        md = generate_markdown_report(**common, output_path=root/'reviewed.md')
        return pdf.read_bytes(), md.read_bytes()
