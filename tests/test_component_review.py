from pathlib import Path
import sqlite3
import pytest
from PIL import Image
import numpy as np
from database import save_analysis, get_analysis, get_dashboard_stats, delete_analysis
from recovery_rules import analyze_detections, generate_summary
from review import save_review
from reviewed_reports import build_reviewed_reports
from inspection_render import render_inspection

@pytest.fixture
def record(tmp_path):
    db=tmp_path/'test.db'; image=tmp_path/'test.png'; Image.new('RGB',(100,100),'green').save(image)
    detections=analyze_detections([{'class_name':'Capacitor','confidence':.84,'bbox':[10,10,30,30]}, {'class_name':'IC','confidence':.91,'bbox':[40,40,80,80]}])
    aid=save_analysis('test.png',detections,generate_summary(detections),image_path=image,db_path=db)
    result=get_analysis(aid,db_path=db)
    target=next(d for d in result['detections'] if d['class_name']=='Capacitor')
    return db,aid,target

def test_correct_and_update_counts(record):
    db,aid,d=record
    save_review(aid,d['detection_id'],'correct','Electrolytic Capacitor','Visible can package',db_path=db)
    r=get_analysis(aid,db_path=db); updated=next(x for x in r['detections'] if x['detection_id']==d['detection_id'])
    assert updated['class_name']=='Electrolytic Capacitor' and updated['original_class']=='Capacitor'
    assert updated['confidence']==.84 and updated['_display_id']==d['_display_id']
    assert updated['safety_flag'] and updated['manual_review']
    assert r['summary']['safety_flags']==1 and get_dashboard_stats(db)['safety_flags']==1
    assert r['review_events'][0]['before']['class_name']=='Capacitor'

def test_restore(record):
    db,aid,d=record
    save_review(aid,d['detection_id'],'correct','Electrolytic Capacitor','Can package',db_path=db)
    save_review(aid,d['detection_id'],'restore',db_path=db)
    r=get_analysis(aid,db_path=db)
    assert r['summary']['safety_flags']==0 and len(r['review_events'])==2
    assert next(x for x in r['detections'] if x['detection_id']==d['detection_id'])['class_name']=='Capacitor'

def test_safety_retained_on_recategorization(record):
    db,aid,d=record
    save_review(aid,d['detection_id'],'correct','Electrolytic Capacitor','Can package',db_path=db)
    save_review(aid,d['detection_id'],'correct','Resistor','Second observation',db_path=db)
    r=get_analysis(aid,db_path=db)
    assert r['summary']['safety_flags']==1 and r['summary']['category_counts']['Safety inspection']==1

def test_uncertain(record):
    db,aid,d=record
    save_review(aid,d['detection_id'],'uncertain',note='Cannot identify',db_path=db)
    assert get_analysis(aid,db_path=db)['summary']['manual_review_count']==1

def test_validation(record):
    db,aid,d=record
    with pytest.raises(ValueError): save_review(aid,d['detection_id'],'correct','Battery','Observation',db_path=db)
    with pytest.raises(ValueError): save_review(aid,d['detection_id'],'correct','IC','',db_path=db)
    with pytest.raises(ValueError): save_review('invalid',d['detection_id'],'confirm',db_path=db)
    assert not get_analysis(aid,db_path=db)['review_events']

def test_reviewed_reports_and_render(record):
    db,aid,d=record
    save_review(aid,d['detection_id'],'correct','Electrolytic Capacitor','Can package < & >',db_path=db)
    r=get_analysis(aid,db_path=db)
    pdf,md=build_reviewed_reports(r)
    assert pdf.startswith(b'%PDF') and b'Manual Component Review Audit' in md and b'Electrolytic Capacitor' in md
    image=np.zeros((100,100,3),dtype=np.uint8)
    rendered=render_inspection(image,r['detections'],'Numbered boxes',selected_id=d['_display_id'])
    assert rendered.shape==image.shape and rendered.any() and not image.any()

def test_delete_cascades(record):
    db,aid,d=record
    save_review(aid,d['detection_id'],'confirm',db_path=db)
    delete_analysis(aid,db_path=db)
    with sqlite3.connect(db) as conn: assert conn.execute('SELECT count(*) FROM component_reviews').fetchone()[0]==0

def test_marker_correction_changes_inventory(record):
    db,aid,d=record
    save_review(aid,d['detection_id'],'correct','Marker','Printed legend, not a component',db_path=db)
    r=get_analysis(aid,db_path=db)
    assert r['summary']['total_detections']==2 and r['summary']['total_components']==1
    assert get_dashboard_stats(db)['total_components']==1

def test_original_report_preserved(record):
    db,aid,d=record
    from database import update_report_path
    original=db.parent/'original.pdf'; original.write_bytes(b'original AI snapshot')
    update_report_path(aid,original,db_path=db)
    save_review(aid,d['detection_id'],'correct','Electrolytic Capacitor','Visual check',db_path=db)
    r=get_analysis(aid,db_path=db)
    build_reviewed_reports(r)
    assert original.read_bytes()==b'original AI snapshot'
