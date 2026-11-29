"""Colour graphs for the website and PDF. The saved classifier stays separate.

Read wheel_figure first to learn how hue and saturation become x/y coordinates.
"""
from __future__ import annotations

import base64
from functools import lru_cache
from io import BytesIO

import matplotlib.pyplot as plt
from matplotlib.colors import hsv_to_rgb
import numpy as np
import pandas as pd
from PIL import Image
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from ripeness_studio_core import GRADES, pretty_label, csv_bytes


@lru_cache(maxsize=1)
def wheel_pixels():
    """Draw a mathematical HSV wheel; this is a graph, not a fruit photo."""
    axis = np.linspace(-1, 1, 301)
    x, y = np.meshgrid(axis, axis[::-1])
    saturation = np.sqrt(x * x + y * y)
    hue = (np.arctan2(x, y) / (2 * np.pi)) % 1
    rgb = hsv_to_rgb(np.dstack([hue, np.minimum(saturation, 1), np.ones_like(hue)]))
    return np.dstack([(rgb * 255).astype(np.uint8), (saturation <= 1).astype(np.uint8) * 255])


@lru_cache(maxsize=1)
def wheel_uri():
    output = BytesIO()
    Image.fromarray(wheel_pixels()).save(output, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(output.getvalue()).decode('ascii')


def plot_style(fig, height=350):
    fig.update_layout(template='plotly_white', paper_bgcolor='#ffffff',
                      plot_bgcolor='#ffffff', font_color='#233d2d',
                      height=height, margin=dict(l=25, r=25, t=50, b=35),
                      legend=dict(orientation='h', y=-.18, x=0),
                      font_family='Arial')
    return fig


def reference_rows(profiles):
    classes = {row['category']: row for row in profiles['classes']}
    return [classes[grade] for grade in GRADES]


def wheel_figure(colour, profiles):
    """Hue determines direction; saturation determines distance from the centre."""
    fig = go.Figure()
    fig.add_layout_image(source=wheel_uri(), xref='x', yref='y', x=-1, y=1,
                         sizex=2, sizey=2, sizing='stretch', layer='below')
    for i, row in enumerate(reference_rows(profiles), 1):
        hue = row['hue_degrees']
        hover = f'{pretty_label(row["category"])} reference<br>Hue: {hue:.1f}°' if hue is not None else f'{pretty_label(row["category"])} reference<br>Hue: undefined'
        fig.add_trace(go.Scatter(x=[row['wheel_x']], y=[row['wheel_y']],
            mode='markers+text', text=[str(i)], textposition='middle center',
            textfont=dict(color='#ffffff', size=11), name=f'{i}. {pretty_label(row["category"])}',
            marker=dict(size=21, color='#17212d', line=dict(color='#ffffff', width=1.5)),
            hovertemplate=hover + f'<br>Saturation: {row["saturation_pct"]:.1f}%<extra></extra>'))
    hue = colour['hue_degrees']
    hue_text = f'{hue:.1f}°' if hue is not None else 'undefined'
    fig.add_trace(go.Scatter(x=[colour['wheel_x']], y=[colour['wheel_y']],
        mode='markers', name='Your photo', marker=dict(symbol='star', size=28, color='#ffffff',
        line=dict(color='#111111', width=2)),
        hovertemplate=f'Your photo<br>Hue: {hue_text}<br>Saturation: {colour["saturation_pct"]:.1f}%<extra></extra>'))
    for degrees in range(0, 360, 60):
        angle = np.deg2rad(degrees)
        fig.add_annotation(x=1.14 * np.sin(angle), y=1.14 * np.cos(angle), text=f'{degrees}°', showarrow=False)
    fig.update_xaxes(range=[-1.32, 1.32], title='S × sin(H)', zeroline=True,
                     showgrid=False, tickvals=[-1, -.5, 0, .5, 1], constrain='domain')
    fig.update_yaxes(range=[-1.32, 1.32], title='S × cos(H)', zeroline=True,
                     showgrid=False, tickvals=[-1, -.5, 0, .5, 1], scaleanchor='x', scaleratio=1, constrain='domain')
    plot_style(fig, 570)
    fig.update_layout(title='HSV colour wheel · photo + category references',
                      legend=dict(orientation='h', y=-.22, x=0, font_size=11), margin=dict(l=40, r=20, t=55, b=110))
    return fig


def score_frame(colour):
    return pd.DataFrame([{'Category': pretty_label(row['category']),
                         'Colour similarity (%)': round(row['score'], 2)} for row in colour['scores']])


def score_figure(colour):
    frame = score_frame(colour).sort_values('Colour similarity (%)')
    fig = go.Figure(go.Bar(x=frame['Colour similarity (%)'], y=frame['Category'], orientation='h',
        marker_color='#28764d', text=frame['Colour similarity (%)'], texttemplate='%{x:.1f}%',
        textposition='outside', cliponaxis=False,
        hovertemplate='%{y}<br>Colour similarity: %{x:.2f}%<extra></extra>'))
    fig.update_xaxes(range=[0, 112], title='Independent histogram similarity (%)', ticksuffix='%')
    return plot_style(fig, 350).update_layout(title='Colour score for every category', showlegend=False)


def rgb_figure(colour):
    fig = go.Figure()
    for name, paint in [('red', '#c63339'), ('green', '#23824b'), ('blue', '#2563c2')]:
        fig.add_trace(go.Scatter(x=colour['rgb_bin_centres'], y=np.asarray(colour['rgb_hist'][name]) * 100,
            name=name.title(), line=dict(color=paint, width=2.5), mode='lines',
            hovertemplate=f'{name.title()} intensity: %{{x:.0f}}<br>Pixels: %{{y:.2f}}%<extra></extra>'))
    fig.update_xaxes(range=[0, 255], title='RGB channel intensity (0–255)')
    fig.update_yaxes(title='Pixels in each bin (%)', rangemode='tozero')
    return plot_style(fig).update_layout(title='RGB colour distribution')


def hsv_figure(colour):
    fig = make_subplots(rows=2, cols=1, vertical_spacing=.25)
    fig.add_trace(go.Scatter(x=colour['hue_bin_centres'], y=np.asarray(colour['hsv_hist']['hue']) * 100,
        name='Hue', line_color='#9b6400', mode='lines'), row=1, col=1)
    for name, paint in [('saturation', '#7543b5'), ('value', '#087a7b')]:
        fig.add_trace(go.Scatter(x=colour['sv_bin_centres_pct'], y=np.asarray(colour['hsv_hist'][name]) * 100,
            name=name.title(), line_color=paint, mode='lines'), row=2, col=1)
    fig.update_xaxes(title='Hue (degrees)', range=[0, 360], row=1, col=1)
    fig.update_xaxes(title='Saturation / brightness (%)', range=[0, 100], row=2, col=1)
    fig.update_yaxes(title='Weighted share (%)', row=1, col=1)
    fig.update_yaxes(title='Pixels (%)', row=2, col=1)
    return plot_style(fig, 440).update_layout(title='HSV colour distribution')


def colour_record(colour, filename):
    """Flat CSV columns: learners can inspect these alongside the chart code."""
    result = {'File': filename, 'Mean Red (0-255)': round(colour['rgb_mean'][0], 2),
              'Mean Green (0-255)': round(colour['rgb_mean'][1], 2),
              'Mean Blue (0-255)': round(colour['rgb_mean'][2], 2),
              'Circular Hue (degrees)': colour['hue_degrees'],
              'Mean Saturation (%)': round(colour['saturation_pct'], 2),
              'Mean Value (%)': round(colour['value_pct'], 2)}
    for row in colour['scores']:
        result[f'{pretty_label(row["category"])} Colour Similarity (%)'] = round(row['score'], 2)
    return result


def show_colour_analysis(colour, profiles, filename, key):
    st.markdown('### Your photo in colour.')
    st.caption('Measured RGB/HSV from the complete photo after resizing to 224 × 224. Backgrounds and lighting affect these values; frame the fruit tightly.')
    a, b, c = st.columns(3)
    a.metric('Mean RGB · 0–255', ' / '.join(f'{x:.0f}' for x in colour['rgb_mean']))
    b.metric('Circular hue', f'{colour["hue_degrees"]:.1f}°' if colour['hue_degrees'] is not None else 'Undefined')
    c.metric('Saturation / brightness', f'{colour["saturation_pct"]:.1f}% / {colour["value_pct"]:.1f}%')
    if colour['hue_degrees'] is None:
        st.info('There is no stable hue for this low-chroma photo. Its wheel marker is shown at the centre.')
    left, right = st.columns([1.1, 1], gap='large')
    with left:
        st.plotly_chart(wheel_figure(colour, profiles), width='stretch', key=key + '_wheel')
        st.caption('Standard HSV: red 0°, green 120°, blue 240°. Hue goes clockwise from the top; radius is mean saturation (0–1). The wheel fixes brightness at 100%; the measured brightness is shown above. Double-click a category in the legend to isolate its reference point.')
    with right:
        st.plotly_chart(hsv_figure(colour), width='stretch', key=key + '_hsv')
    with st.expander('How the colour-wheel reference points are calculated'):
        st.caption(profiles['algorithm']['hue_comparison'])
        rows = reference_rows(profiles)
        st.caption(f'References use {sum(row["image_count"] for row in rows):,} images from the training partition only. Validation and test photos are excluded. The numbered points show mean training colours, not universal ripeness thresholds.')
        frame = pd.DataFrame([{'Point': i, 'Category': pretty_label(row['category']), 'Reference photos': row['image_count'],
             'Mean RGB': ' / '.join(f'{x:.0f}' for x in row['rgb_mean']),
             'Hue (degrees)': row['hue_degrees'], 'Saturation (%)': row['saturation_pct'],
             'Brightness (%)': row['value_pct']} for i, row in enumerate(rows, 1)])
        st.dataframe(frame, hide_index=True, width='stretch')
    st.download_button('Download colour analysis CSV', csv_bytes(pd.DataFrame([colour_record(colour, filename)])),
                       'fruit_colour_analysis.csv', 'text/csv', key=key + '_colour_csv')


def colour_report_figure(colour, profiles):
    """Static version of the four graphs for an offline assessment PDF."""
    fig, axes = plt.subplots(2, 2, figsize=(11.69, 8.27), gridspec_kw={'height_ratios': [1.2, 1]})
    wheel, scores, rgb, hsv = axes.flatten()
    wheel.imshow(wheel_pixels(), extent=[-1, 1, -1, 1])
    for i, row in enumerate(reference_rows(profiles), 1):
        wheel.scatter(row['wheel_x'], row['wheel_y'], s=170, c='#17212d', edgecolors='white')
        wheel.text(row['wheel_x'], row['wheel_y'], str(i), color='white', ha='center', va='center', fontsize=8)
    wheel.scatter(colour['wheel_x'], colour['wheel_y'], marker='*', s=280, c='white', edgecolors='black', label='Photo')
    wheel.axhline(0, color='#405464', lw=.7); wheel.axvline(0, color='#405464', lw=.7)
    for d in range(0, 360, 60):
        wheel.text(1.13 * np.sin(np.deg2rad(d)), 1.13 * np.cos(np.deg2rad(d)), f'{d}°', ha='center', va='center', fontsize=8)
    wheel.set(xlim=(-1.3, 1.3), ylim=(-1.3, 1.3), aspect='equal', title='HSV wheel: photo star, training reference numbers')
    wheel.legend(fontsize=8, loc='upper left'); wheel.set_xticks([]); wheel.set_yticks([])
    frame = score_frame(colour).sort_values('Colour similarity (%)')
    bars = scores.barh(frame.Category, frame['Colour similarity (%)'], color='#e88854')
    scores.bar_label(bars, fmt='%.1f%%', fontsize=8, padding=3)
    scores.set(xlim=(0, 115), xlabel='Independent colour similarity (%)', title='RGB/HSV similarity by category')
    for name, paint in [('red', '#db5555'), ('green', '#2d9964'), ('blue', '#4675d0')]:
        rgb.plot(colour['rgb_bin_centres'], np.asarray(colour['rgb_hist'][name]) * 100, color=paint, label=name.title())
    rgb.set(xlim=(0, 255), xlabel='Channel intensity (0-255)', ylabel='Pixels per bin (%)', title='RGB distribution'); rgb.legend(fontsize=8)
    hsv.plot(colour['hue_bin_centres'], np.asarray(colour['hsv_hist']['hue']) * 100, color='#a66a21', label='Hue')
    hsv.set(xlim=(0, 360), xlabel='Hue (degrees)', ylabel='Saturation-weighted share (%)', title='Hue distribution'); hsv.legend(fontsize=8)
    hue_text = f'{colour["hue_degrees"]:.1f}°' if colour['hue_degrees'] is not None else 'undefined'
    fig.suptitle(f'Colour analysis | Mean RGB: {" / ".join(f"{x:.0f}" for x in colour["rgb_mean"])} | H: {hue_text} | S: {colour["saturation_pct"]:.1f}% | V: {colour["value_pct"]:.1f}%', fontsize=12, weight='bold')
    fig.text(.5, .035, 'Reference numbers: ' + ' | '.join(f'{i}. {pretty_label(row["category"])}' for i, row in enumerate(reference_rows(profiles), 1)), ha='center', fontsize=8)
    fig.text(.5, .015, 'Whole-photo colour similarity is not prediction confidence or field accuracy. Lighting and background affect the measurements.', ha='center', fontsize=8)
    fig.tight_layout(rect=[0, .07, 1, .94])
    return fig
