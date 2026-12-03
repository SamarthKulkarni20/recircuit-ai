"""Run from the PCB project root with its virtual environment active."""
import json
import time
from pathlib import Path
from collections import Counter
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from detection import load_image, load_model, detect_components, annotate_image, save_image
from recovery_rules import analyze_detections, generate_summary

ROOT = Path(__file__).resolve().parent / 'evaluation'
RESULTS = ROOT / 'results'
CONFIGS = [('standard_035', False, .35), ('tiled_035', True, .35), ('tiled_025', True, .25), ('tiled_050', True, .50)]

def main():
    images = sorted(p for p in (ROOT/'images').glob('*') if p.suffix.lower() in {'.jpg','.jpeg','.png'})
    if not images:
        raise SystemExit('No images found in evaluation/images')
    RESULTS.mkdir(parents=True, exist_ok=True)
    charts = RESULTS/'charts'
    charts.mkdir(exist_ok=True)
    rows, components, recovery, errors = [], [], [], []
    load_model()
    # Warm up once, outside measured runs.
    detect_components(load_image(images[0].read_bytes()), confidence=.35, use_tiling=False)
    for i, path in enumerate(images, 1):
        try:
            image = load_image(path.read_bytes())
        except Exception as exc:
            errors.append({'image':path.name,'configuration':'load','error':str(exc)})
            continue
        # Rotate execution order to reduce systematic ordering effects.
        offset = (i-1) % len(CONFIGS)
        for name, tiled, conf in CONFIGS[offset:]+CONFIGS[:offset]:
            print(f'[{i}/{len(images)}] {path.name} | {name}', flush=True)
            try:
                start = time.perf_counter()
                detections = detect_components(image, confidence=conf, use_tiling=tiled)
                elapsed = time.perf_counter()-start
                analyzed = analyze_detections(detections)
                summary = generate_summary(analyzed)
                save_image(annotate_image(image, analyzed, show_labels=False), ROOT/'annotated'/name/(path.stem+'.png'))
                row = dict(image=path.name, configuration=name, tiling=tiled, confidence=conf, width=image.shape[1], height=image.shape[0], inference_seconds=round(elapsed,4))
                row.update({k:summary[k] for k in ['total_detections','total_components','safety_flags','manual_review_count']})
                rows.append(row)
                for label,count in summary['component_counts'].items():
                    components.append(dict(image=path.name,configuration=name,component=label,count=count))
                for label,count in summary['category_counts'].items():
                    recovery.append(dict(image=path.name,configuration=name,category=label,count=count))
                print(f"  {row['total_detections']} detections | {elapsed:.2f}s",flush=True)
            except Exception as exc:
                errors.append(dict(image=path.name,configuration=name,error=str(exc)))
                print(f'  FAILED: {exc}',flush=True)
            finally:
                pd.DataFrame(rows).to_csv(RESULTS/'all_runs.csv',index=False)
                pd.DataFrame(components,columns=['image','configuration','component','count']).to_csv(RESULTS/'component_distribution.csv',index=False)
                pd.DataFrame(recovery,columns=['image','configuration','category','count']).to_csv(RESULTS/'recovery_distribution.csv',index=False)
                (RESULTS/'errors.json').write_text(json.dumps(errors,indent=2),encoding='utf-8')
    if not rows:
        raise SystemExit('No successful runs. Inspect results/errors.json')
    df = pd.DataFrame(rows)
    df[df.configuration.isin(['standard_035','tiled_035'])].to_csv(RESULTS/'inference_comparison.csv',index=False)
    df[df.tiling].to_csv(RESULTS/'confidence_comparison.csv',index=False)
    # Compare only images with all four successful configurations.
    complete = df.groupby('image').configuration.nunique()
    paired = df[df.image.isin(complete[complete==4].index)]
    metrics = ['inference_seconds','total_detections','total_components','safety_flags','manual_review_count']
    grouped = paired.groupby('configuration')[metrics].mean().reindex([c[0] for c in CONFIGS]).dropna(how='all')
    grouped.to_csv(RESULTS/'configuration_means.csv')
    for metric, filename, ylabel in [('inference_seconds','inference_time.png','Mean detection pipeline time (s)'),('total_detections','detection_comparison.png','Mean detections per image')]:
        if not grouped.empty:
            ax = grouped[metric].plot.bar(rot=20,figsize=(8,4))
            ax.set_ylabel(ylabel); ax.set_xlabel('Configuration'); plt.tight_layout(); plt.savefig(charts/filename,dpi=300); plt.close()
    if not paired.empty:
        ax=paired[paired.tiling].groupby('confidence').total_detections.mean().plot(marker='o',figsize=(7,4))
        ax.set_xlabel('Confidence threshold'); ax.set_ylabel('Mean detections per image'); plt.tight_layout(); plt.savefig(charts/'confidence_sensitivity.png',dpi=300); plt.close()
    rec = pd.DataFrame(recovery)
    if not rec.empty:
        counts=rec[(rec.configuration=='tiled_035') & rec.image.isin(paired.image)].groupby('category')['count'].sum().sort_values()
        if not counts.empty:
            ax=counts.plot.barh(figsize=(9,5)); ax.set_xlabel('Predicted instances'); plt.tight_layout(); plt.savefig(charts/'recovery_distribution.png',dpi=300); plt.close()
    report=dict(images_found=len(images),expected_runs=len(images)*4,successful_runs=len(rows),failed_entries=len(errors),complete_paired_images=int((complete==4).sum()),configuration_means=json.loads(grouped.to_json(orient='index')),limitations='Counts are predictions, not accuracy or verified material recovery. Timing includes detection pipeline and tiling, excludes image loading, recovery rules and annotation. One timed run per configuration per image.')
    (RESULTS/'evaluation_summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    main()
