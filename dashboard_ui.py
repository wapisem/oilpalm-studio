"""Local assets and inference progress used by the deployment dashboard."""
import base64
from functools import lru_cache
from html import escape
from pathlib import Path
import streamlit as st

APP = Path(__file__).resolve().parent


@lru_cache(maxsize=32)
def icon(name, colour='#176344'):
    svg = (APP / 'assets/lucide' / f'{name}.svg').read_text(encoding='utf-8').replace('currentColor', colour)
    encoded = base64.b64encode(svg.encode()).decode()
    return f'<img class="lucide-icon" width="20" height="20" src="data:image/svg+xml;base64,{encoded}" alt="" aria-hidden="true">'


@lru_cache(maxsize=1)
def font_css():
    encoded = base64.b64encode((APP / 'assets/InterVariable.woff2').read_bytes()).decode()
    return f"@font-face {{font-family:'Palm Inter';font-style:normal;font-weight:100 900;font-display:swap;src:url(data:font/woff2;base64,{encoded}) format('woff2');}}"


class InferenceProgress:
    STAGES = [('upload', 'Upload'), ('validation', 'Validation'), ('features', 'Preprocess + features'),
              ('inference', 'Model inference'), ('result', 'Result')]

    def __init__(self, model_label):
        self.label = model_label
        self.slot = st.empty()
        self.advance('upload')

    def advance(self, stage):
        current = [key for key, _ in self.STAGES].index(stage)
        items = []
        for index, (_, name) in enumerate(self.STAGES):
            done = index < current or stage == 'result'
            state = 'done' if done else 'active' if index == current else 'pending'
            items.append(f'<span class="inference-stage {state}">{icon("check" if done else "circle")}{name}</span>')
        self.slot.markdown(f'<div class="pipeline-indicator" role="status" aria-live="polite"><span class="eyebrow">{escape(self.label)} / Processing pipeline</span><div class="inference-stages">' + ''.join(items) + '</div></div>', unsafe_allow_html=True)
