"""Local, presentation-style fruit workspace; no remote scripts or trackers."""
from html import escape
import base64
from functools import lru_cache
from io import BytesIO
from pathlib import Path
import streamlit as st
import pandas as pd
from PIL import Image
from dashboard_ui import font_css, icon
from ripeness_studio_core import DATASET, MODEL_DIR, COLOURS, GRADES, pretty_label, safe_accent

APP = Path(__file__).resolve().parent
PAGES = ['Overview', 'Single Photo', 'Batch Photos', 'Training Results', 'Prediction History', 'Project Flowchart']


@lru_cache(maxsize=1)
def hero_image_uri():
    """An in-memory web-sized display copy; source/training pixels stay untouched."""
    path = DATASET / 'Ripe/zenodo_train_TrainRipe(19).JPG'
    if not path.exists():
        return ''
    with Image.open(path) as source:
        photo = source.convert('RGB')
        photo.thumbnail((1400, 1400))
        output = BytesIO()
        photo.save(output, format='JPEG', quality=83)
    return 'data:image/jpeg;base64,' + base64.b64encode(output.getvalue()).decode('ascii')


@lru_cache(maxsize=6)
def grade_image_uri(grade):
    """A labelled held-out example for display, never a new prediction or training sample."""
    samples = pd.read_csv(MODEL_DIR / 'test_predictions.csv', usecols=['label', 'relative_path'])
    matches = samples[samples.label == grade]
    if matches.empty:
        return ''
    path = (DATASET / matches.iloc[0].relative_path).resolve()
    if not path.is_relative_to(DATASET.resolve()) or not path.is_file():
        return ''
    with Image.open(path) as source:
        photo = source.convert('RGB')
        photo.thumbnail((600, 600))
        output = BytesIO()
        photo.save(output, format='JPEG', quality=80)
    return 'data:image/jpeg;base64,' + base64.b64encode(output.getvalue()).decode('ascii')


def apply_theme(preset, accent, darkness, motion, custom_uri='', presentation=False):
    accent = safe_accent(accent)
    # Custom accents may be pale; keep button text readable for every selection.
    channels = [int(accent[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    linear = [c / 12.92 if c <= .04045 else ((c + .055) / 1.055) ** 2.4 for c in channels]
    luminance = sum(c * w for c, w in zip(linear, [.2126, .7152, .0722]))
    accent_ink = '#ffffff' if luminance <= .179 else '#162c22'
    if accent_ink == '#162c22' and (luminance + .05) / (.021 + .05) < 4.5:
        accent_ink = '#000000'
    uri = custom_uri if preset == 'Custom photo' else hero_image_uri() if preset == 'Oil-palm photo' else ''
    # Only internally encoded raster data URIs can enter CSS; arbitrary user CSS/URLs cannot.
    if not uri.startswith('data:image/jpeg;base64,'):
        uri = ''
    opacity = max(.78, min(.96, float(darkness) / 100))
    background = f'linear-gradient(rgba(247,245,238,{opacity}),rgba(247,245,238,{opacity})),url("{uri}")' if uri else (
        'linear-gradient(rgba(24,43,35,.045) 1px,transparent 1px),linear-gradient(90deg,rgba(24,43,35,.045) 1px,transparent 1px)' if preset in ('Midnight grid', 'Subtle grid') else 'none')
    size = 'cover' if uri else '70px 70px'
    duration = '.2s' if motion == 'Expressive' else '.12s'
    dynamic = f':root{{--palm-emerald:{accent};--accent-ink:{accent_ink};--control-duration:{duration};}} .stApp{{background-image:{background};background-size:{size};background-attachment:fixed;background-position:center;}}'
    if presentation:
        dynamic += '.section-heading h2{font-size:clamp(2rem,4vw,3rem);} .studio-panel{padding:1.7rem!important;}'
    if motion == 'Off':
        dynamic += '*,*::before,*::after{animation:none!important;transition:none!important;scroll-behavior:auto!important;} .metric-card:hover,.grade-card:hover,.studio-panel:hover,.stButton>button:hover,.stDownloadButton>button:hover,.source-card:hover,.hero-cta:hover,.grade-card:hover .grade-thumbnail{transform:none!important;}'
    st.html('<style>' + font_css() + (APP / 'studio_fieldbook.css').read_text(encoding='utf-8') + dynamic + '</style>')


def hero(ready, overview=True):
    navigation = '<nav class="paddock-nav" aria-label="Overview sections"><a href="#grade-explorer">Grade reference</a><a href="#dataset-origins">Dataset sources</a><a href="#start-grading">Assessment</a></nav>' if overview else ''
    st.html(f'<header class="apex-masthead"><div class="apex-brand"><strong>OilPalm <span>Studio</span></strong><span class="brand-note">Fruit assessment notebook</span></div>{navigation}<span class="system-status {"" if ready else "offline"}">{"Model ready" if ready else "Model unavailable"}</span></header>')
    photo = hero_image_uri()
    if overview:
        image = f'<figure class="specimen-photo"><img src="{photo}" alt="Ripe oil-palm fruit bunch from the Zenodo dataset" width="640" height="420" fetchpriority="high"><figcaption>Ripe bunch · Zenodo 11114885<br>Dataset photograph, not a live prediction</figcaption></figure>' if photo else ''
        st.html(f'<section class="hero hero-editorial"><div class="hero-copy"><h1>A closer look<br>at your harvest.</h1><p>Assess an oil-palm bunch, compare its grade and colour, and keep a record of the result.</p><p class="hero-note">A six-grade research tool. Confirm harvest decisions in the field.</p></div>{image}</section>')
    else:
        st.html('<div class="hero-compact"><h1>Fruit assessment workspace</h1></div>')


def heading(number, title, text):
    st.html(f'<div class="section-heading"><h2>{escape(title)}</h2><p>{escape(text)}</p></div>')


def metric(label, value, note, name='activity'):
    st.html(f'<div class="metric-card"><div class="label">{escape(label)}</div><div class="value">{escape(value)}</div><div class="note">{escape(note)}</div></div>')


def grade_gallery(meta):
    hints = {'unripe': 'Wait & reassess', 'partially_ripe': 'Check maturity', 'ripe': 'Confirm & harvest',
             'overripe': 'Prioritize quality check', 'damaged': 'Separate & inspect', 'empty': 'Confirm usable fruit'}
    cards = []
    for index, grade in enumerate(GRADES):
        uri = grade_image_uri(grade)
        image = f'<img class="grade-thumbnail" src="{uri}" alt="Source-labelled {escape(pretty_label(grade))} example from the held-out collection" width="300" height="220" loading="lazy">' if uri else ''
        cards.append(f'<article class="grade-card">{image}<div class="grade-card-body"><h3>{escape(pretty_label(grade))}</h3><p>{hints[grade]}</p><div class="grade-count"><strong>{meta["class_counts"][grade]:,}</strong><span>curated samples</span></div></div></article>')
    st.html('<div class="grade-grid" aria-label="Six fruit grades and dataset sample counts">' + ''.join(cards) + '</div>')


def result(label, confidence):
    value = max(0, min(100, confidence))
    st.html(f'<section class="prediction-card studio-reveal" style="--grade:{COLOURS[label]}" aria-label="Fruit analysis result"><span class="eyebrow">FRUIT MODEL / ANALYSIS RESULT</span><div class="prediction-label">{escape(pretty_label(label))}</div><div class="prediction-score"><span>Model confidence</span><strong>{value:.1f}%</strong></div><div class="score-track" role="progressbar" aria-label="Uncalibrated model confidence" aria-valuemin="0" aria-valuemax="100" aria-valuenow="{value:.1f}"><div class="score-fill" style="width:{value:.3f}%"></div></div><p class="prediction-caption">Uncalibrated class score. It is not a measure of field accuracy.</p></section>')


def flow_steps(meta):
    splits = meta['split_counts']
    offline = [('Source & curate', '10,000 samples / six grades', 'Mendeley, Zenodo and ScienceDB. Includes 4,821 annotated crops, not 10,000 independent photographs.'),
               ('Group-aware split', f'{splits["train"]:,} train / {splits["validation"]:,} validation / {splits["test"]:,} test', str(meta['split_protocol'])),
               ('Extract image features', 'RGB / 224 × 224', 'EfficientNet-B0, ResNet-18 and DINOv2 each encode the image and its horizontal flip. Average the two views, normalize each feature vector and concatenate the three vectors into 2,176 features for XGBoost. No SVM is used in this classifier.'),
               ('Train & select', 'XGBoost / validation accuracy', meta['evaluation']),
               ('Evaluate & save model', f'{meta["accuracy"]:.2%} held-out accuracy', f'The final XGBoost classifier uses {meta["training_images"]:,} training and validation samples. Evaluate on the {meta["test_images"]:,} historical test samples and save the boosted trees in a native model file.'),
               ('Build colour reference profiles', 'Training-only / maximum 150 per grade', 'A separate branch starts from the frozen training partition. Deterministically choose and hash-verify up to 150 references per grade, measure RGB/HSV histograms, then average each category profile. Save colour_profiles.json with its provenance. Validation, test and user uploads are excluded.'),
               ('Train the fruit-bunch check', 'Separate binary classifier / separate evaluation', 'Use existing grouped fruit examples, including empty bunches, as positives. Use CIFAR-100 objects, non-bunch photos and synthetic documents as negatives. Train logistic regression on frozen ResNet18 features. Choose regularization and the rejection threshold on validation only, then evaluate held-out positives and negatives. Save separate local screening artifacts; leave the six-grade bundle unchanged.')]
    live = [('Upload fruit photo', 'Automatic / one image or a batch', 'An upload automatically starts image checks. Fruit images only; custom backgrounds are display assets. Batch mode processes up to 100 files and excludes unreadable or rejected files.'),
            ('Validate & preprocess', 'EXIF-aware RGB / shared 224 × 224', 'Decode and validate the photo, correct its EXIF orientation and load the saved classifier and colour references. Reuse the training feature order; unreadable files show an error before analysis.'),
            ('Check for a fruit bunch', 'Separate local binary screening model', 'Frozen ImageNet ResNet18 features and a classifier trained on oil-palm bunches versus unrelated objects, documents and non-bunch photos. Rejected images show: No oil-palm fruit bunch detected. They do not reach grading, colour analysis, exports or prediction history. This research check can make mistakes.'),
            ('Predict six grades', meta['version'], 'The XGBoost classifier applies its boosted decision trees to the 2,176 image features and returns the highest-scoring grade. The chart shows XGBoost class scores; probability calibration has not been evaluated.'),
            ('Measure & compare colour', 'RGB / HSV / colour wheel', 'Measure whole-image RGB and HSV. Show hue angle and saturation radius on the colour wheel, with an HSV distribution. Training-only reference profiles supply comparison points. The CSV and PDF exports retain the additional colour measurements. Lighting and background affect colour.'),
            ('Review the result', 'Model confidence + colour evidence', 'Show the predicted grade, uncalibrated class scores, colour wheel and HSV distribution. Rule-based harvest guidance requires field confirmation. Below 60% model confidence: retake the photo and request manual review.'),
            ('Download results', 'Colour CSV / assessment PDF', 'Download colour/result CSV and the assessment PDF; batch mode also offers summaries and individual colour details. Shared prediction history is disabled on this deployment.')]
    return offline, live


def flowchart(meta):
    offline, live = flow_steps(meta)
    columns = st.columns(2, gap='large')
    for col, title, subtitle, steps, key in [(columns[0], 'Build the intelligence', 'OFFLINE / TRAINING', offline, 'studio_training_flow'),
                                             (columns[1], 'Put it to work', 'LIVE / WEBSITE', live, 'studio_live_flow')]:
        with col:
            html = f'<section class="flow-lane"><span class="eyebrow">{subtitle}</span><h3>{title}</h3>'
            for index, (name, brief, detail) in enumerate(steps):
                if index:
                    html += '<div class="pipeline-arrow" aria-hidden="true">↓</div>'
                html += f'<details class="pipeline-step"><summary><span><strong><b class="node-number">{index + 1:02}</b>{escape(name)}</strong><span class="step-brief">{escape(brief)}</span></span>{icon("chevron-down")}</summary><p class="step-detail">{escape(detail)}</p></details>'
            st.html(html + '</section>')
    st.html(f'<div class="pipeline-connection">Saved classifier + training colour references {icon("arrow-right")} Model prediction + colour analysis <span class="flow-divider">/</span> Colour similarity is independent of model confidence.</div>')


def flow_markdown(meta):
    offline, live = flow_steps(meta)
    text = '# OilPalm Studio - current fruit and colour workflow\n\n'
    text += 'The classifier and colour-reference branches share the frozen dataset split. Live model prediction and colour measurement run from the same uploaded RGB image. Colour similarity describes appearance; it does not replace the model prediction.\n\n'
    for title, steps in [('Offline training', offline), ('Live website', live)]:
        text += f'## {title}\n\n'
        for i, (name, brief, detail) in enumerate(steps, 1):
            text += f'{i}. **{name}** - {brief}\n\n   {detail}\n\n'
    return text
