from pathlib import Path
from html import escape
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]

def apply_theme():
    st.html('<style>' + (ROOT/'assets'/'styles.css').read_text(encoding='utf-8') + '</style>')

def heading(title, description):
    st.html(f'<div class="rc-heading"><span class="rc-kicker">RECIRCUIT / WORKSPACE</span><h1>{escape(title)}</h1><p>{escape(description)}</p></div>')

def metric(label, value, detail='', color='#34D399'):
    st.html(f'<div class="rc-metric" style="--accent:{color}"><span class="rc-kicker">{escape(str(label))}</span><strong>{escape(str(value))}</strong><small>{escape(str(detail))}</small></div>')

def hero():
    st.html('<div class="rc-hero"><div class="rc-kicker">COMPUTER VISION / CIRCULAR ECONOMY</div><h1>Recover smarter.<br><em>Waste less.</em></h1><p>Component intelligence and preliminary recovery planning for a circular electronics economy.</p><div class="rc-pills"><span>YOLO26n</span><span>13 classes</span><span>1024 px inference</span></div></div>')
