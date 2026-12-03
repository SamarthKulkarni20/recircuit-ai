from pathlib import Path
from io import BytesIO
import pandas as pd
import numpy as np
import streamlit as st
import plotly.graph_objects as go
from PIL import Image
from config import CLASS_NAMES
from inspection_render import render_inspection
from review import save_review
from review_navigation import next_unreviewed, neighbor


def interactive_pcb_view(result):
    path = result.get('image_path')
    if not path or not Path(path).is_file():
        st.warning('Original PCB image is unavailable.')
        return
    with Image.open(path) as source:
        image = np.array(source.convert('RGB'))
    h, w = image.shape[:2]
    detections = result['detections']
    prefix = result['analysis_id'] + '_v3'
    revision = len(result.get('review_events', []))
    st.subheader('Component inspection workspace')
    st.caption('Inspect saved detections without running the model again. Reviewed identities are preliminary; AI confidence always refers to the original prediction.')
    with st.expander('Filters and display settings', expanded=True):
        a,b,c = st.columns(3)
        names = sorted({d['class_name'] for d in detections})
        categories = sorted({d['category'] for d in detections})
        classes = a.multiselect('Component types', names, default=names, key=f'{prefix}_classes_{revision}')
        routes = b.multiselect('Recovery routes', categories, default=categories, key=f'{prefix}_routes_{revision}')
        queue = c.selectbox('Review queue', ['All detections','Needs manual review','Safety flags','Not yet reviewed','Reviewed'], key=prefix+'_queue')
        minimum = a.slider('Minimum original AI confidence', 0., 1., 0., .05, key=prefix+'_min')
        mode = b.selectbox('Annotation mode', ['Numbered boxes','Selected component only','Labels and confidence','Labels only','Bounding boxes only','Original image'], key=prefix+'_mode')
        focus = c.checkbox('Focus on detected region', key=prefix+'_focus', help='Display crop around detections, not PCB segmentation. Original coordinates and records are unchanged.')
    filtered = [d for d in detections if d['class_name'] in classes and d['category'] in routes and d['confidence'] >= minimum and
                (queue=='All detections' or queue=='Needs manual review' and d['manual_review'] or queue=='Safety flags' and d['safety_flag'] or queue=='Not yet reviewed' and d['review_status'] in ('unreviewed','restore') or queue=='Reviewed' and d['review_status'] not in ('unreviewed','restore'))]
    filtered.sort(key=lambda d: d['_display_id'])
    lookup = {d['_display_id']:d for d in filtered}
    pending_key = prefix + '_pending_selection'
    cursor_key = prefix + '_cursor'
    feedback = st.session_state.pop(prefix + '_review_feedback', None)
    if feedback:
        st.success(feedback)
    pending = st.session_state.pop(pending_key, None)
    a,b,c = st.columns(3)
    a.metric('Visible detections',len(filtered)); b.metric('Hidden',len(detections)-len(filtered)); c.metric('Manually reviewed',sum(d['review_status'] not in ('unreviewed','restore') for d in detections))
    ids = list(lookup)
    selected = None
    if ids:
        selector_key = f'{prefix}_selected_{revision}_{queue}'
        preferred = pending if pending in lookup else st.session_state.get(cursor_key)
        if preferred not in lookup:
            preferred = next_unreviewed(filtered, 0) or ids[0]
        # Apply navigation before creating the widget, not after it is rendered.
        if pending in lookup or st.session_state.get(selector_key) not in lookup:
            st.session_state[selector_key] = preferred
        selected = st.selectbox('Select a component to inspect', ids,
                                format_func=lambda i: f"#{i} | {lookup[i]['class_name']} | AI {lookup[i]['confidence']:.0%}",
                                key=selector_key)
        st.session_state[cursor_key] = selected
        prev_col, progress_col, next_col = st.columns([1, 2, 1])
        if prev_col.button('Previous', key=prefix+'_prev', disabled=selected == ids[0], use_container_width=True):
            st.session_state[pending_key] = neighbor(ids, selected, -1)
            st.rerun()
        progress_col.caption(f'Component {ids.index(selected)+1} of {len(ids)} visible · ID #{selected}')
        if next_col.button('Next', key=prefix+'_next', disabled=selected == ids[-1], use_container_width=True):
            st.session_state[pending_key] = neighbor(ids, selected, 1)
            st.rerun()
    reviewed_count = sum(d['review_status'] not in ('unreviewed','restore') for d in detections)
    if detections:
        st.progress(reviewed_count / len(detections), text=f'Review progress: {reviewed_count}/{len(detections)} detections reviewed')
    item = lookup.get(selected)
    visible = [item] if mode=='Selected component only' and item else filtered
    rendered = image.copy() if mode=='Original image' else render_inspection(image, visible, 'Labels and confidence' if mode=='Selected component only' else mode, selected_id=selected)
    x0,y0,xend,yend = 0,0,w,h
    if focus and filtered:
        pad = max(30, int(max(w,h)*.04))
        x0=max(0,int(min(d['bbox'][0] for d in filtered))-pad); y0=max(0,int(min(d['bbox'][1] for d in filtered))-pad)
        xend=min(w,int(max(d['bbox'][2] for d in filtered))+pad); yend=min(h,int(max(d['bbox'][3] for d in filtered))+pad)
    rendered = rendered[y0:yend,x0:xend]
    preview=Image.fromarray(rendered); preview.thumbnail((2400,2400))
    sx=preview.width/rendered.shape[1]; sy=preview.height/rendered.shape[0]
    fig=go.Figure(go.Image(z=np.array(preview),hoverinfo='skip'))
    if mode!='Original image':
        centers=[((d['bbox'][0]+d['bbox'][2])/2-x0,(d['bbox'][1]+d['bbox'][3])/2-y0) for d in visible]
        fig.add_trace(go.Scatter(x=[x*sx for x,y in centers],y=[y*sy for x,y in centers],mode='markers',
            marker=dict(size=18,color='rgba(255,255,255,0.20)',line=dict(width=0)),
            text=[f"#{d['_display_id']} · {d['class_name']}<br>Original AI: {d['original_class']} ({d['confidence']:.1%})<br>{d['category']} · {d['review_status']}" for d in visible],
            hovertemplate='%{text}<extra></extra>',showlegend=False))
    fig.update_layout(height=720,dragmode='pan',uirevision=f'{prefix}_{focus}_{revision}',margin=dict(l=0,r=0,t=0,b=0),paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)')
    fig.update_xaxes(visible=False,constrain='domain'); fig.update_yaxes(visible=False,scaleanchor='x')
    st.plotly_chart(fig,use_container_width=True,config={'scrollZoom':True,'displaylogo':False},key=prefix+'_plot')
    st.caption('Hover over component centers for details; scroll to zoom, drag to pan. The numbered view keeps labels compact. Select a component above to highlight it.')
    buffer=BytesIO(); Image.fromarray(rendered).save(buffer,format='PNG')
    st.download_button('Download current image view',buffer.getvalue(),file_name=f'PCB_View_{result["analysis_id"][:8]}.png',mime='image/png',key=prefix+'_image')
    if not item:
        st.info('No detections match the filters. Clear filters to review components.'); return
    st.markdown('#### Review selected component')
    left,right=st.columns([1,2])
    x1,y1,x2,y2=map(int,item['bbox']); pad=max(8,round(max(x2-x1,y2-y1)*.15))
    crop=image[max(0,y1-pad):min(h,y2+pad),max(0,x1-pad):min(w,x2+pad)]
    with left:
        if crop.size: st.image(crop,caption=f"Original crop #{selected}",use_container_width=True)
    with right:
        st.markdown(f"**#{selected} — {item['class_name']}**")
        st.write(f"Original AI prediction: {item['original_class']} ({item['confidence']:.1%})")
        st.write(f"Review status: {item['review_status']} · Recovery route: {item['category']}")
        st.write(item['recommendation'])
        if item['safety_flag']: st.warning(item['precaution'])
    st.caption('Only record an identification you can support. This is not a safety clearance. Do not handle or dismantle a board to verify a prediction. Restore reinstates the original AI classification and flags; the audit history is retained.')
    with st.form(f'{prefix}_review_{selected}_{revision}'):
        action=st.radio('Review decision',['confirm','correct','uncertain','restore'],format_func={'confirm':'Accept current identity','correct':'Correct component type','uncertain':'Needs specialist identification','restore':'Restore original AI record'}.get)
        corrected=st.selectbox('Corrected component type (used only for correction)',list(CLASS_NAMES.values()),index=list(CLASS_NAMES.values()).index(item['class_name']) if item['class_name'] in CLASS_NAMES.values() else 0)
        note=st.text_area('Review reason / observation (required for correction or uncertainty)',max_chars=500)
        submit=st.form_submit_button('Save review & next',type='primary')
    if submit:
        try:
            save_review(result['analysis_id'],item['detection_id'],action,corrected,note)
        except Exception as e: st.error(str(e))
        else:
            target = next_unreviewed(filtered, selected)
            st.session_state[pending_key] = target if target is not None else selected
            st.session_state[prefix + '_review_feedback'] = (
                f'Review saved for #{selected}. Moving to #{target}.' if target is not None
                else f'Review saved for #{selected}. No other unreviewed detections in this filtered view. Check all detections for remaining reviews.')
            st.rerun()
    st.markdown('#### Visible detection register')
    df=pd.DataFrame([{'ID':d['_display_id'],'Current identity':d['class_name'],'Original AI identity':d['original_class'],'Original AI confidence':d['confidence'],'Recovery route':d['category'],'Review':d['review_status']} for d in filtered])
    st.dataframe(df,hide_index=True,use_container_width=True,column_config={'Original AI confidence':st.column_config.ProgressColumn('Original AI confidence',min_value=0,max_value=1,format='%.2f')})
    st.download_button('Export visible detections (CSV)',df.to_csv(index=False).encode('utf-8'),file_name='visible_detections.csv',mime='text/csv',key=prefix+'_csv')
    events=result.get('review_events',[])
    with st.expander(f'Review audit trail ({len(events)} changes)'):
        if events:
            audit=pd.DataFrame([{'ID':e['display_id'],'Action':e['action'],'Before':e['before']['class_name'],'After':e['after']['class_name'],'Note':e['note'],'UTC':e['created_at']} for e in reversed(events)])
            st.dataframe(audit,hide_index=True,use_container_width=True)
            # Protect spreadsheet users from formula injection in user-entered notes.
            audit['Note']=audit['Note'].map(lambda x: "'"+x if x.lstrip().startswith(('=','+','-','@')) else x)
            st.download_button('Export audit trail (CSV)',audit.to_csv(index=False).encode('utf-8'),file_name='review_audit.csv',mime='text/csv',key=prefix+'_audit')
        else: st.caption('No manual review events recorded.')
