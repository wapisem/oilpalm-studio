"""Fruit-only inference and exports. Appearance never changes model inputs."""
from __future__ import annotations

import base64
import hashlib
import json
import re
import textwrap
from datetime import datetime
from io import BytesIO
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image, UnidentifiedImageError

from fruit_domain import require_fruit_bunch
from ripeness_xgboost import MODEL_DIR, BACKBONE_DIR, BLOCKS, load_xgboost, predict_grades

APP = Path(__file__).resolve().parent
COLOUR_PROFILES = APP / 'models/ripeness_10k/colour_profiles.json'
FUSION_ARTIFACTS = (MODEL_DIR / 'xgboost_model.ubj', MODEL_DIR / 'feature_spec.json',
                    MODEL_DIR / 'training_report.json',
                    *(BACKBONE_DIR / (prefix + '_backbone.pt') for _, prefix in BLOCKS))
DATASET = APP / 'examples'
HISTORY = APP / 'prediction_history.csv'
GRADES = ['unripe', 'partially_ripe', 'ripe', 'overripe', 'damaged', 'empty']
COLOURS = dict(zip(GRADES, ['#a3b88b', '#f8cc74', '#89d5ae', '#ff986b', '#f38ba3', '#b6a6dd']))
FRUIT_HISTORY_COLUMNS = ['Timestamp', 'Source', 'File', 'Ripeness',
                         'Ripeness Confidence (%)', 'Harvest Status', 'Ripeness Model Version']


def pretty_label(label):
    return 'Damaged / Abnormal' if label == 'damaged' else str(label).replace('_', ' ').title()


def load_bundle():
    bundle = load_xgboost()
    bundle['metadata'] = json.loads((MODEL_DIR / 'training_report.json').read_text(encoding='utf-8'))
    return bundle


def decode_photo(raw: bytes) -> Image.Image:
    """Decode oriented RGB pixels without reserializing untrusted EXIF metadata."""
    if not raw:
        raise ValueError('The file is empty. Please upload a readable photo.')
    try:
        with Image.open(BytesIO(raw)) as image:
            if image.width * image.height > 40_000_000:
                raise ValueError('Please resize this photo below 40 megapixels.')
            image.load()
            # exif_transpose rewrites the entire EXIF block after rotation. Some
            # readable camera photos contain malformed GPS rationals, which make
            # that serialization fail. Only orientation is needed for inference.
            try:
                orientation = image.getexif().get(274, 1)
            except (TypeError, ValueError, SyntaxError, OSError, OverflowError):
                orientation = 1
            transforms = {
                2: Image.Transpose.FLIP_LEFT_RIGHT,
                3: Image.Transpose.ROTATE_180,
                4: Image.Transpose.FLIP_TOP_BOTTOM,
                5: Image.Transpose.TRANSPOSE,
                6: Image.Transpose.ROTATE_270,
                7: Image.Transpose.TRANSVERSE,
                8: Image.Transpose.ROTATE_90,
            }
            method = transforms.get(orientation) if isinstance(orientation, int) else None
            photo = (image.transpose(method) if method is not None else image).convert('RGB')
            # Prevent display/export libraries from reprocessing the broken EXIF.
            # The uploaded bytes and source files are left untouched.
            photo.info.clear()
            return photo
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError('This file is not a readable image. Use JPG, PNG or WebP.') from exc


def custom_background(raw: bytes) -> str:
    """Session-only display asset, never written to disk or passed to inference."""
    if len(raw) > 10 * 1024 * 1024:
        raise ValueError('Backgrounds must be 10 MB or smaller.')
    photo = decode_photo(raw)
    photo.thumbnail((1920, 1920))
    output = BytesIO()
    photo.save(output, format='JPEG', quality=85)
    return 'data:image/jpeg;base64,' + base64.b64encode(output.getvalue()).decode('ascii')


def safe_accent(value: str) -> str:
    return value if re.fullmatch(r'#[0-9a-fA-F]{6}', value or '') else '#ff784f'


def predict_photo(image, bundle, stage_callback=None):
    if stage_callback:
        stage_callback('validation')
    # Reject non-bunch inputs before six-class inference, colour work or history.
    # Empty remains a real bunch grade; it must never stand in for unrelated input.
    require_fruit_bunch(image)
    if stage_callback:
        stage_callback('features')
    labels, values = predict_grades([image], bundle, stage_callback)
    probabilities = values[0]
    index = int(np.argmax(probabilities))
    scores = pd.DataFrame({'Class': [pretty_label(x) for x in labels],
                           'Probability': probabilities * 100}).sort_values('Probability', ascending=False)
    if stage_callback:
        stage_callback('result')
    return str(labels[index]), float(probabilities[index] * 100), scores


def harvest_status(label):
    return {'ripe': 'Ready for Harvest', 'overripe': 'Harvest Immediately / Quality Risk',
            'damaged': 'Reject / Inspect Quality', 'empty': 'Reject / Inspect Quality',
            'unripe': 'Not Ready', 'partially_ripe': 'Not Ready'}.get(label, 'Review')


def guidance(label, confidence):
    action = {'ripe': 'Schedule harvest after field confirmation.',
              'overripe': 'Prioritize inspection and harvest; separate fruit for quality checking.',
              'damaged': 'Separate the sample and confirm quality with a trained grader.',
              'empty': 'Inspect the bunch and confirm usable fruit before accepting it.',
              'unripe': 'Delay harvest and reassess the bunch in the field.',
              'partially_ripe': 'Recheck maturity in the field before scheduling harvest.'}.get(label, 'Ask a trained grader to review the sample.')
    if confidence < 60:
        action += ' Low confidence: retake a clear photo and obtain manual review.'
    return action


def make_record(filename, label, confidence, version, source='Single Photo'):
    return {'Timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'Mode': 'Ripeness only', 'Source': source, 'File': str(filename),
            'Ripeness': pretty_label(label), 'Ripeness Confidence (%)': round(confidence, 2),
            'Harvest Status': harvest_status(label), 'Ripeness Model Version': version,
            'Final Decision': harvest_status(label), 'Priority': 'Review' if confidence < 60 else 'Field confirmation',
            'Recommended Action': guidance(label, confidence)}


def input_signature(raw, version, source):
    digest = hashlib.sha256()
    for part in (raw, version.encode(), source.encode()):
        digest.update(len(part).to_bytes(8, 'big'))
        digest.update(part)
    return digest.hexdigest()


def append_history(records, path=HISTORY):
    """Public deployment never writes visitor predictions to shared storage."""
    return None


def fruit_history(path=HISTORY):
    """Never expose a local CSV even if one is accidentally added later."""
    return pd.DataFrame(columns=FRUIT_HISTORY_COLUMNS)


def csv_bytes(frame):
    """Neutralize spreadsheet formulas in user-controlled filenames."""
    clean = frame.copy()
    for name in clean.select_dtypes(include=['object', 'string']).columns:
        clean[name] = clean[name].map(lambda x: "'" + x if isinstance(x, str) and x.lstrip().startswith(('=', '+', '-', '@')) else x)
    return clean.to_csv(index=False).encode('utf-8-sig')


def pdf_report(title, lines, table=None, image=None, extra_figures=None):
    output = BytesIO()
    with PdfPages(output) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(.08, .94, title, fontsize=18, weight='bold')
        y = .89
        for line in lines:
            wrapped = textwrap.fill(str(line), width=85)
            fig.text(.08, y, wrapped, fontsize=10, va='top')
            y -= .026 * (wrapped.count('\n') + 1) + .016
        if image is not None:
            ax = fig.add_axes([.12, .10, .76, max(.12, min(.42, y - .14))])
            ax.imshow(image)
            ax.axis('off')
        fig.text(.08, .045, 'Research model | Uncalibrated scores | Confirm decisions in the field', fontsize=8)
        pdf.savefig(fig)
        plt.close(fig)
        if table is not None and not table.empty:
            for start in range(0, len(table), 22):
                page = table.iloc[start:start + 22].copy().astype(str)
                page = page.map(lambda x: textwrap.fill(x[:100], width=24))
                fig, ax = plt.subplots(figsize=(11.69, 8.27))
                ax.axis('off')
                ax.set_title(f'{title} | Results {start + 1}-{start + len(page)}', pad=22)
                grid = ax.table(cellText=page.values, colLabels=page.columns, loc='center', cellLoc='left')
                grid.auto_set_font_size(False)
                grid.set_fontsize(7)
                grid.scale(1, 2.3)
                pdf.savefig(fig, bbox_inches='tight')
                plt.close(fig)
        # Optional colour graphs become a separate readable page in the report.
        for figure in extra_figures or []:
            pdf.savefig(figure)
            plt.close(figure)
    return output.getvalue()
