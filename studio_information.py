"""Source-grounded dataset information; no agronomic standard or model change."""
from html import escape
import json
import streamlit as st
from ripeness_studio_core import GRADES, COLOURS, pretty_label, guidance

GRADE_NOTES = {
    'unripe': 'The collection labels this category as unripe. A single image does not establish a harvest date.',
    'partially_ripe': 'An intermediate maturity category in the curated collection. Confirm maturity in the field.',
    'ripe': 'The collection labels this category as ripe. A model prediction alone is not harvest authorization.',
    'overripe': 'An advanced-maturity category, kept separate from ripe for quality review.',
    'damaged': 'A pooled category combining decayed, damaged and abnormal bunch labels. Expert label review is recommended.',
    'empty': 'The collection labels this category as empty bunches. Confirm usable fruit through manual inspection.',
}
SOURCE_INFO = [
    ('ScienceDB', 'ScienceDB 10.57760/sciencedb.j00001.00713 v2 crop',
     'https://www.scidb.cn/en/detail?dataSetId=j00001.00713', 'Annotated crops',
     'Crops derived from annotated source images; these are not independent new photographs.'),
    ('Mendeley', 'Mendeley 424y96m6sw v1', 'https://data.mendeley.com/datasets/424y96m6sw/1',
     'Fruit image samples', 'Curated fruit images from the published dataset, with original-source attribution.'),
    ('Zenodo', 'Zenodo 11114885 v1', 'https://zenodo.org/records/11114885',
     'Fruit image samples', 'Curated fruit images from the published dataset. Also supplies the hero photograph.'),
]


def grade_detail(meta, grade):
    scores = meta['classification_report'][grade]
    number = GRADES.index(grade) + 1
    st.html(f'<section class="grade-detail studio-reveal" style="--grade:{COLOURS[grade]}" aria-label="Selected fruit grade details"><span class="eyebrow">GRADE {number:02} / SOURCE TAXONOMY</span><h3>{escape(pretty_label(grade))}</h3><p>{escape(GRADE_NOTES[grade])}</p><div class="guide-kpis"><div><strong>{meta["class_counts"][grade]:,}</strong><span>Curated samples</span></div><div><strong>{scores["recall"]:.1%}</strong><span>Held-out recall</span></div><div><strong>{scores["support"]:.0f}</strong><span>Test samples</span></div></div><p class="guide-action"><strong>Field-confirmation guidance</strong><br>{escape(guidance(grade, 100))}</p></section>')


def dataset_sources(meta):
    cards = []
    for index, (name, source, url, kind, note) in enumerate(SOURCE_INFO, 1):
        count = meta['source_counts'].get(source, 0)
        share = count / meta['dataset_images'] * 100
        cards.append(f'<article class="source-card"><h3>{name}</h3><div class="source-number">{count:,}<span class="source-unit"> samples</span></div><p>{note}</p><a href="{url}" target="_blank" rel="noopener noreferrer">View {name} dataset</a></article>')
    st.html('<div class="source-grid" aria-label="Dataset source contributions">' + ''.join(cards) + '</div>')


def capture_checklist():
    steps = [('Frame the bunch', 'Keep the fruit bunch visible. Avoid using a plantation panorama or unrelated object.'),
             ('Keep the image clear', 'Use even lighting and a steady camera. Avoid blur, deep shadows and strong glare.'),
             ('Show usable detail', 'Avoid heavy occlusion. Review the original image rather than a tiny screenshot.'),
             ('Confirm in the field', 'Treat the result as a research assessment. Ask a trained grader to confirm uncertain cases.')]
    cards = [f'<article class="capture-card"><b>{i:02}</b><h3>{name}</h3><p>{detail}</p></article>' for i, (name, detail) in enumerate(steps, 1)]
    st.html('<div class="capture-grid" aria-label="Fruit photo capture checklist">' + ''.join(cards) + '</div>')


def model_card_bytes(meta):
    card = {'project': 'OilPalm Studio', 'task': 'Six-grade oil-palm fruit classification',
            'version': meta['version'], 'model': meta['model'], 'feature_count': meta['feature_count'],
            'feature_method': meta['feature_method'], 'dataset_samples': meta['dataset_images'],
            'class_counts': meta['class_counts'], 'source_counts': meta['source_counts'],
            'split_counts': meta['split_counts'], 'split_protocol': meta['split_protocol'],
            'evaluation': meta['evaluation'], 'held_out_accuracy': meta['accuracy'],
            'macro_f1': meta['macro_f1'], 'limitations': meta['limitations'],
            'field_validation': 'Not established', 'confidence': 'Uncalibrated model scores',
            'uploads': 'Inference only; not used for automatic retraining'}
    return json.dumps(card, indent=2, ensure_ascii=False).encode('utf-8')
