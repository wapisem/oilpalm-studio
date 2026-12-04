"""Active fruit-only dashboard. Historical health research is not loaded here."""
from __future__ import annotations

import hashlib
from html import escape
from io import BytesIO

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard_ui import InferenceProgress
from ripeness_studio_core import (APP, MODEL_DIR, COLOUR_PROFILES, FUSION_ARTIFACTS, DATASET, GRADES, COLOURS, load_bundle,
    decode_photo, custom_background, predict_photo, pretty_label, harvest_status, guidance,
    make_record, input_signature, append_history, fruit_history, csv_bytes, pdf_report)
from studio_ui import (PAGES, apply_theme, hero, heading, metric, grade_gallery, result,
                       flowchart, flow_markdown)
from studio_information import (grade_detail, dataset_sources, capture_checklist, model_card_bytes)
from colour_analysis import analyse_colour, load_profiles
from colour_ui import show_colour_analysis, colour_record, colour_report_figure
from fruit_domain import NotFruitImage, domain_version

st.set_page_config(page_title='OilPalm Studio | Fruit Assessment', page_icon='🌴',
                   layout='wide', initial_sidebar_state='collapsed')

DEFAULTS = {'studio_page': 'Overview', 'studio_background': 'Plain light', 'studio_accent': '#176344',
            'studio_darkness': 90, 'studio_motion': 'Subtle', 'studio_present': False}
for name, value in DEFAULTS.items():
    st.session_state.setdefault(name, value)


@st.cache_resource
def model_bundle(stamp):
    return load_bundle()


@st.cache_data
def evaluation_samples(stamp):
    return pd.read_csv(MODEL_DIR / 'test_predictions.csv')


@st.cache_data
def colour_profiles(stamp):
    """Load saved training references once; rebuild only when their file changes."""
    return load_profiles(COLOUR_PROFILES)


def get_colour(image, signature):
    """A separate cache keeps appearance reruns from repeating colour calculations."""
    if profiles is None:
        return None
    cache = st.session_state.setdefault('studio_colours', {})
    key = (signature, profile_stamp)
    if key not in cache:
        cache[key] = analyse_colour(image, profiles)
        if len(cache) > 150:
            del cache[next(iter(cache))]
    return cache[key]


def go_page(page):
    st.session_state['studio_page'] = page


def chart_style(fig, height=330):
    fig.update_layout(template='plotly_white', paper_bgcolor='#fffefa',
                      plot_bgcolor='#fffefa', font_color='#162c22',
                      font_family='Arial', height=height, margin=dict(l=15, r=15, t=45, b=20))
    return fig


def appearance():
    with st.expander('Customize appearance', expanded=False):
        st.caption('Your visual settings are session-only. Background photos are never added to the dataset or analysed.')
        first, second, third = st.columns([1, 1, 1.2])
        with first:
            presets = ['Plain light', 'Subtle grid', 'Oil-palm photo', 'Custom photo']
            if st.session_state['studio_background'] in ('Aurora', 'Midnight grid'):
                st.session_state['studio_background'] = 'Plain light'
            st.selectbox('Background preset', presets, key='studio_background')
            st.color_picker('Accent colour', key='studio_accent')
        with second:
            st.radio('Control transitions', ['Subtle', 'Expressive', 'Off'], key='studio_motion', horizontal=True,
                     help='Adjust hover transitions. The workspace has no looping animations.')
            st.toggle('Presentation mode', key='studio_present', help='Roomier sections with Previous / Next slide navigation.')
        with third:
            st.slider('Light background overlay', 55, 96, key='studio_darkness', format='%d%%',
                      help='A stronger white overlay keeps text clear over photo backgrounds.')
            if st.session_state['studio_background'] == 'Custom photo':
                st.file_uploader('Upload background image', type=['jpg', 'jpeg', 'png', 'webp'],
                                 key='studio_background_file', max_upload_size=10)
                st.caption('JPG, PNG or WebP · maximum 10 MB · kept in this browser session only')
        if background_error:
            st.warning(background_error)
        if st.session_state['studio_background'] == 'Custom photo' and not background_uri:
            st.info('Upload a photo to activate your custom background. The plain light background is shown until then.')


def get_analysis(raw, source, progress=True):
    # Invalidate pre-check session results when either screening artifact changes.
    version = f'{meta["version"]}:{stamp}:fruit_domain_v1:{domain_version()}'
    signature = input_signature(raw, version, source)
    cache = st.session_state.setdefault('studio_analyses', {})
    image = decode_photo(raw)
    if signature not in cache:
        stage = InferenceProgress('Fruit grading') if progress else None
        try:
            cache[signature] = predict_photo(image, bundle, stage.advance if stage else None)
        except NotFruitImage as exc:
            # Appearance changes should not repeatedly run the same rejected input.
            cache[signature] = str(exc)
        # Bound session memory without discarding upload-history deduplication.
        if len(cache) > 150:
            del cache[next(iter(cache))]
    if isinstance(cache[signature], str):
        raise NotFruitImage(cache[signature])
    return image, cache[signature], signature


def show_rejected_photo(raw, filename, message):
    left, right = st.columns([1, 1.1], gap='large')
    with left:
        st.image(decode_photo(raw), caption=filename, width='stretch')
    with right:
        st.warning(message)
        st.caption('No ripeness grade was assigned. This image was not saved as a fruit assessment.')


def save_once(records, signatures):
    # Downloads remain available, but public visitors share no persistent history.
    return None


def probability_chart(scores, key):
    fig = px.bar(scores.iloc[::-1], x='Probability', y='Class', orientation='h', text='Probability')
    fig.update_traces(marker_color=st.session_state['studio_accent'], texttemplate='%{x:.1f}%', textposition='outside', cliponaxis=False)
    fig.update_xaxes(range=[0, 110], title='Uncalibrated class score (%)', ticksuffix='%')
    fig.update_yaxes(title=None)
    st.plotly_chart(chart_style(fig, 310), width='stretch', key=key)


def show_result(image, analysis, filename, demo=False, colour=None):
    label, confidence, scores = analysis
    left, right = st.columns([1, 1.1], gap='large')
    with left:
        st.image(image, caption=filename, width='stretch')
    with right:
        result(label, confidence)
        action = guidance(label, confidence)
        st.html(f'<div class="recommendation-panel"><span class="eyebrow">RULE-BASED GUIDANCE</span><h3>{escape(harvest_status(label))}</h3><p>{escape(action)}</p></div>')
        probability_chart(scores, 'demo_scores' if demo else 'single_scores')
    if colour is not None:
        show_colour_analysis(colour, profiles, filename, 'demo' if demo else 'single')
    elif colour_error:
        st.warning(colour_error)
    if not demo:
        record = make_record(filename, label, confidence, meta['version'])
        if colour is not None:
            record.update(colour_record(colour, filename))
        frame = pd.DataFrame([record])
        csv_col, pdf_col = st.columns(2)
        with csv_col:
            st.download_button('Download result CSV', csv_bytes(frame), 'fruit_assessment.csv', 'text/csv', width='stretch')
        with pdf_col:
            report = pdf_report('OilPalm Studio - Fruit Assessment',
                                [f'File: {filename}', f'Grade: {pretty_label(label)}',
                                 f'Model score: {confidence:.1f}% (uncalibrated)', f'Status: {harvest_status(label)}',
                                 f'Guidance: {action}', f'Model: {meta["version"]}'], image=image,
                                extra_figures=[colour_report_figure(colour, profiles)] if colour is not None else None)
            st.download_button('Download report PDF', report, 'fruit_assessment.pdf', 'application/pdf', width='stretch')


def overview():
    st.html('<div id="start-grading" class="section-anchor"></div>')
    first, second = st.columns([1, 1.15], gap='large')
    with first:
        st.markdown('## Start an assessment')
        st.write('Upload a clear bunch photo to review its predicted grade, colour and field guidance.')
    with second:
        st.button('Assess a fruit photo', type='primary', on_click=go_page, args=('Single Photo',), width='stretch')
        st.button('Assess a batch', on_click=go_page, args=('Batch Photos',), width='stretch')
    stats = st.columns(3)
    with stats[0]: metric('Curated dataset', f'{meta["dataset_images"]:,}', 'Includes annotated crops, not all independent photos', 'database')
    with stats[1]: metric('Fruit grades', str(len(meta['class_names'])), 'Ripeness + bunch quality', 'scan-line')
    with stats[2]: metric('Held-out accuracy', f'{meta["accuracy"]:.1%}', f'{meta["test_images"]:,} test samples · not field accuracy', 'activity')
    st.html('<div class="benchmark-note">The accuracy above comes from the saved historical test evaluation. Prediction scores are uncalibrated; field performance has not been established.</div>')
    st.html('<div id="grade-explorer" class="section-anchor"></div>')
    heading('02', 'Know the six grades', 'Compare source-labelled fruit examples with the model’s evaluation for each category.')
    selected_grade = st.radio('Explore a fruit grade', GRADES, format_func=pretty_label,
                              horizontal=True, index=2, key='studio_guide_grade')
    samples = evaluation_samples((MODEL_DIR / 'test_predictions.csv').stat().st_mtime_ns)
    sample = samples[samples.label == selected_grade].iloc[0]
    left, right = st.columns([1, 1.15], gap='large')
    with left:
        try:
            photo = decode_photo((DATASET / sample.relative_path).read_bytes())
            st.image(photo, width='stretch', caption=f'Source label: {pretty_label(selected_grade)} · held-out example, not a live prediction')
            st.caption(f'Source: {sample.source}')
        except (ValueError, OSError) as exc:
            st.warning(f'Example photo unavailable: {exc}')
    with right:
        grade_detail(meta, selected_grade)
        st.caption('Recall is the proportion of this source-labelled test grade correctly recovered. It is not prediction confidence or established field performance.')
    grade_gallery(meta)
    st.caption('Gallery images are source-labelled held-out examples. Card counts describe the entire curated collection; displaying examples does not save predictions.')
    st.html('<div id="dataset-origins" class="section-anchor"></div>')
    heading('03', 'Where the photos come from', 'The 10,000-sample collection includes 4,821 annotation crops. These are curated samples, not 10,000 independent photographs.')
    dataset_sources(meta)
    st.download_button('Download research model card', model_card_bytes(meta), 'oilpalm_research_model_card.json', 'application/json')
    heading('04', 'Before you take a photo', 'A clear, evenly lit view helps you review the bunch and the model’s assessment.')
    capture_checklist()
    first, second = st.columns([1, 1.15], gap='large')
    with first:
        with st.container(border=True, key='studio_start'):
            st.markdown('### Read the result carefully')
            st.write('The model assigns one of six dataset grades. Compare the photo with the grade reference and ask a trained grader to confirm uncertain results.')
    with second:
        with st.container(border=True, key='studio_demo'):
            st.markdown('### Try a dataset example')
            st.caption('A real held-out test photo, classified live by the saved model. Demonstrations do not enter your history.')
            enabled = st.toggle('Show a demonstration', key='studio_demo_enabled')
            if enabled:
                grade = st.selectbox('Demonstration grade', GRADES, format_func=pretty_label, index=2, key='studio_demo_grade')
            else:
                st.caption('Turn on a demonstration to compare the source label and the model prediction.')
    if st.session_state.get('studio_demo_enabled'):
        tests = pd.read_csv(MODEL_DIR / 'test_predictions.csv')
        sample = tests[tests['label'] == grade].sample(1, random_state=42).iloc[0]
        path = DATASET / sample['relative_path']
        try:
            image, analysis, signature = get_analysis(path.read_bytes(), 'Demonstration')
            st.caption(f'Source label: {pretty_label(grade)} · {sample["source"]} · held-out test split')
            show_result(image, analysis, path.name, demo=True, colour=get_colour(image, signature))
        except NotFruitImage as exc:
            show_rejected_photo(path.read_bytes(), path.name, str(exc))
        except (ValueError, OSError) as exc:
            st.error(f'Demonstration unavailable: {exc}')


def single_photo():
    heading('03', 'Assess a fruit photo', 'Upload a clear oil-palm bunch photo. Review the predicted grade, colour measurements and field guidance.')
    with st.container(border=True, key='studio_upload'):
        upload = st.file_uploader('Upload fruit photo', type=['jpg', 'jpeg', 'png', 'webp'], key='studio_fruit_upload', max_upload_size=20)
        st.caption('A fruit-bunch check runs before grading. Use a well-lit, unobstructed oil-palm fruit-bunch photo.')
    if upload is None:
        st.info('Your assessment will appear here after you upload a fruit photo.')
        capture_checklist()
        return
    try:
        image, analysis, signature = get_analysis(upload.getvalue(), 'Single Photo')
        label, confidence, _ = analysis
        save_once([make_record(upload.name, label, confidence, meta['version'])], [signature])
        show_result(image, analysis, upload.name, colour=get_colour(image, signature))
        st.caption('Shared history is disabled on this deployment. Download your result to keep a copy.')
    except NotFruitImage as exc:
        show_rejected_photo(upload.getvalue(), upload.name, str(exc))
    except (ValueError, OSError) as exc:
        st.error(f'Photo could not be analysed: {exc}')


def batch_photos():
    heading('04', 'Assess a batch', 'Upload up to 100 fruit photos. Review their grades, filter the results and download a batch summary.')
    with st.container(border=True, key='studio_batch_upload'):
        uploads = st.file_uploader('Upload fruit batch', type=['jpg', 'jpeg', 'png', 'webp'], accept_multiple_files=True,
                                   key='studio_batch_files', max_upload_size=20)
        st.caption('Each photo must pass the fruit-bunch check before grading. Rejected images are excluded from results and history.')
    if not uploads:
        st.info('Add fruit photos to begin batch grading.')
        return
    if len(uploads) > 100:
        st.warning('Please upload at most 100 photos per batch to keep the workspace responsive.')
        return
    rows, records, signatures, errors, details, rejected = [], [], [], [], [], []
    progress = st.progress(0, text='Validating batch images…')
    for i, upload in enumerate(uploads):
        try:
            image, analysis, signature = get_analysis(upload.getvalue(), 'Batch Photos', progress=False)
            label, confidence, _ = analysis
            record = make_record(upload.name, label, confidence, meta['version'], 'Batch Photos')
            records.append(record)
            signatures.append(signature)
            row = {'File': upload.name, 'Grade': pretty_label(label), 'Confidence (%)': round(confidence, 2),
                   'Harvest status': harvest_status(label), 'Review': 'Retake / manual review' if confidence < 60 else 'Field confirmation'}
            colour = get_colour(image, signature)
            if colour is not None:
                row.update(colour_record(colour, upload.name))
            rows.append(row)
            details.append((upload.name, image, analysis, colour))
        except NotFruitImage as exc:
            rejected.append(f'{upload.name}: {exc}')
        except (ValueError, OSError) as exc:
            errors.append(f'{upload.name}: {exc}')
        progress.progress((i + 1) / len(uploads), text=f'Processed {i + 1} of {len(uploads)} photos')
    if errors:
        with st.expander(f'{len(errors)} file(s) could not be analysed'):
            for error in errors: st.warning(error)
    if rejected:
        with st.expander(f'{len(rejected)} image(s) excluded by the fruit-bunch check', expanded=True):
            for message in rejected: st.warning(message)
    if not rows:
        st.info('No photos passed the image checks. Nothing was saved to history.')
        return
    save_once(records, signatures)
    frame = pd.DataFrame(rows)
    a, b, c = st.columns(3)
    with a: metric('Valid photos', str(len(frame)), f'{len(errors)} excluded / {len(uploads)} uploaded', 'database')
    with b: metric('Ripe predictions', str((frame['Grade'] == 'Ripe').sum()), 'Confirm readiness in the field', 'check')
    with c: metric('Manual-review flags', str((frame['Confidence (%)'] < 60).sum()), 'Model confidence below 60%', 'activity')
    left, right = st.columns(2)
    with left:
        counts = frame['Grade'].value_counts().rename_axis('Grade').reset_index(name='Photos')
        fig = px.pie(counts, names='Grade', values='Photos', hole=.7, title='Batch grade composition', color='Grade',
                     color_discrete_map={pretty_label(k): v for k, v in COLOURS.items()})
        fig.update_traces(textinfo='percent', marker_line_width=2, marker_line_color='#ffffff')
        st.plotly_chart(chart_style(fig), width='stretch')
    with right:
        fig = px.histogram(frame, x='Confidence (%)', nbins=12, title='Model-confidence distribution', color_discrete_sequence=[st.session_state['studio_accent']])
        fig.update_xaxes(range=[0, 100])
        fig.update_yaxes(title='Photos')
        st.plotly_chart(chart_style(fig), width='stretch')
    with st.expander('Filter displayed results', expanded=True):
        first, second = st.columns(2)
        with first: selected = st.multiselect('Fruit grades', sorted(frame['Grade'].unique()), default=sorted(frame['Grade'].unique()))
        with second: threshold = st.slider('Minimum confidence (%)', 0, 100, 0)
    filtered = frame[frame['Grade'].isin(selected) & (frame['Confidence (%)'] >= threshold)]
    st.caption(f'Displaying {len(filtered)} of {len(frame)} valid photos. Exports below include these displayed results.')
    st.dataframe(filtered, hide_index=True, width='stretch')
    csv_col, pdf_col = st.columns(2)
    with csv_col: st.download_button('Download batch CSV', csv_bytes(filtered), 'fruit_batch.csv', 'text/csv', width='stretch')
    with pdf_col:
        report = pdf_report('OilPalm Studio - Batch Assessment', [f'Model: {meta["version"]}',
                            f'Valid photos: {len(frame)} | Excluded: {len(errors)} | Exported: {len(filtered)}',
                            'Scores are uncalibrated. Harvest readiness requires field confirmation.',
                            'Colour similarity scores are independent RGB/HSV histogram overlaps.'],
                            filtered[['File', 'Grade', 'Confidence (%)', 'Harvest status', 'Review']])
        st.download_button('Download batch PDF', report, 'fruit_batch.pdf', 'application/pdf', width='stretch')
    if profiles is not None:
        st.markdown('### Inspect a batch photo in colour')
        chosen = st.selectbox('Photo for colour analysis', range(len(details)),
                              format_func=lambda i: f'{i + 1}. {details[i][0]}', key='studio_batch_colour_photo')
        filename, image, analysis, colour = details[chosen]
        st.image(image, caption=filename, width=350)
        show_colour_analysis(colour, profiles, filename, 'batch_detail')
        label, confidence, _ = analysis
        report = pdf_report('OilPalm Studio - Batch Photo Colour Assessment',
                            [f'File: {filename}', f'Grade: {pretty_label(label)}',
                             f'Model confidence: {confidence:.1f}% (uncalibrated)',
                             f'Model: {meta["version"]}'], image=image,
                            extra_figures=[colour_report_figure(colour, profiles)])
        st.download_button('Download selected photo PDF', report, 'batch_photo_colour.pdf', 'application/pdf')
    elif colour_error:
        st.warning(colour_error)


def training_results():
    heading('05', 'Training results', 'Deep feature fusion XGBoost evaluated on the historical project test set.')
    cols = st.columns(3)
    with cols[0]: metric('Held-out accuracy', f'{meta["accuracy"]:.2%}', f'{meta["test_images"]:,} test samples', 'activity')
    with cols[1]: metric('Macro F1', f'{meta["macro_f1"]:.3f}', 'Equal-weight performance across six grades', 'scan-line')
    with cols[2]: metric('Balanced accuracy', f'{meta["balanced_accuracy"]:.2%}', 'Mean recall across grades', 'check')
    st.html('<div class="benchmark-note">The collection contains 4,821 annotated crops. Source overlap and capture conditions limit generalization; external field validation is still needed.</div>')
    left, right = st.columns(2)
    with left:
        splits = pd.DataFrame({'Split': ['Train', 'Validation', 'Test'], 'Samples': [meta['split_counts'][k] for k in ['train', 'validation', 'test']]})
        fig = px.pie(splits, names='Split', values='Samples', hole=.68, title='Group-aware evaluation split', color_discrete_sequence=[st.session_state['studio_accent'], '#89d5ae', '#93bfe3'])
        fig.update_traces(textinfo='value+percent')
        st.plotly_chart(chart_style(fig), width='stretch')
    with right:
        report = pd.read_csv(MODEL_DIR / 'classification_report.csv', index_col=0)
        labels = [x for x in meta['class_names'] if x in report.index]
        if labels:
            data = report.loc[labels, ['precision', 'recall', 'f1-score']].copy()
            data.index = [pretty_label(x) for x in data.index]
            data.index.name = 'Grade'
            melted = data.reset_index().melt(id_vars='Grade', var_name='Measure', value_name='Score')
            fig = px.bar(melted, x='Grade', y='Score', color='Measure', barmode='group', title='Held-out performance by grade', color_discrete_sequence=[st.session_state['studio_accent'], '#89d5ae', '#93bfe3'])
            fig.update_yaxes(range=[0, 1], tickformat='.0%')
            st.plotly_chart(chart_style(fig), width='stretch')
    st.markdown('### Model & evaluation protocol')
    st.write(f'**Model:** {meta["model"]} · **Features:** {meta["feature_count"]:,} · **Version:** {meta["version"]}')
    st.write(meta['split_protocol'])
    st.write(meta['evaluation'])
    st.caption(meta['feature_method'])
    selection = meta['validation']
    st.write(f'**Validation accuracy:** {selection["accuracy"]:.2%} · **Boosting rounds:** {selection["rounds"]} · **Maximum tree depth:** {selection["max_depth"]} · **Learning rate:** {selection["learning_rate"]}')
    st.dataframe(report, width='stretch')
    st.markdown('### Where grades get confused.')
    tests = evaluation_samples((MODEL_DIR / 'test_predictions.csv').stat().st_mtime_ns)
    matrix = pd.crosstab(tests.label, tests.predicted_label).reindex(index=GRADES, columns=GRADES, fill_value=0)
    labels = [pretty_label(x) for x in GRADES]
    fig = go.Figure(go.Heatmap(z=matrix.values, x=labels, y=labels, colorscale=['#f0f5f1', st.session_state['studio_accent']],
                              text=matrix.values, texttemplate='%{text}', colorbar=dict(title='Samples'),
                              hovertemplate='Source label: %{y}<br>Predicted: %{x}<br>Samples: %{z}<extra></extra>'))
    fig.update_xaxes(title='Predicted grade')
    fig.update_yaxes(title='Source-labelled grade', autorange='reversed')
    st.plotly_chart(chart_style(fig, 440), width='stretch', key='studio_confusion_matrix')
    st.caption('Raw counts from the saved held-out test predictions. The diagonal represents correct predictions; off-diagonal cells reveal grade confusion.')
    errors = tests[tests.label != tests.predicted_label]
    chosen = st.selectbox('Inspect errors for source grade', ['All grades'] + GRADES,
                           format_func=lambda value: value if value == 'All grades' else pretty_label(value), key='studio_error_grade')
    if chosen != 'All grades':
        errors = errors[errors.label == chosen]
    display = pd.DataFrame({'File': errors.relative_path, 'Source grade': errors.label.map(pretty_label),
                            'Predicted grade': errors.predicted_label.map(pretty_label),
                            'Model score (%)': (errors.confidence * 100).round(2), 'Dataset source': errors.source})
    st.caption(f'{len(display):,} held-out errors in this view. Scores are uncalibrated; this is an inspection aid, not an explanation of why the model failed.')
    st.dataframe(display, hide_index=True, width='stretch')
    st.download_button('Download displayed error cases', csv_bytes(display), 'held_out_error_cases.csv', 'text/csv')
    with st.expander('Recommended next features and research priorities'):
        st.markdown('- **Manual-review queue:** let an expert confirm or correct uncertain predictions before collecting retraining labels.\n- **Capture metadata:** record plantation, date, device and bunch identity to support independent group splits.\n- **External validation:** evaluate genuinely new field photographs, report per-grade errors and assess score calibration.')
        st.caption('These are proposed next steps, not implemented capabilities or promised accuracy gains.')
    with st.expander('Sources & downloadable evaluation'):
        for source, count in meta['source_counts'].items(): st.write(f'{source}: {count:,} curated samples')
        st.markdown('[Mendeley fruit dataset](https://data.mendeley.com/datasets/424y96m6sw/1) · [Zenodo fruit dataset](https://zenodo.org/records/11114885) · [ScienceDB annotations](https://www.scidb.cn/en/detail?dataSetId=j00001.00713)')
        for filename in ['training_report.json', 'classification_report.csv', 'test_predictions.csv']:
            st.download_button(f'Download {filename}', (MODEL_DIR / filename).read_bytes(), filename, key='export_' + filename)


def history_page():
    heading('06', 'Assessment history', 'Shared prediction history is disabled on this deployment.')
    st.info('Download the CSV or PDF from your assessment page to keep your results. This website does not provide a shared visitor history.')


background_uri, background_error = '', ''
background_upload = st.session_state.get('studio_background_file')
if st.session_state['studio_background'] == 'Custom photo' and background_upload is not None:
    raw_background = background_upload.getvalue()
    digest = hashlib.sha256(raw_background).hexdigest()
    try:
        if st.session_state.get('studio_background_digest') != digest:
            st.session_state['studio_background_uri'] = custom_background(raw_background)
            st.session_state['studio_background_digest'] = digest
        background_uri = st.session_state.get('studio_background_uri', '')
    except ValueError as exc:
        background_error = str(exc)

apply_theme(st.session_state['studio_background'], st.session_state['studio_accent'],
            st.session_state['studio_darkness'], st.session_state['studio_motion'],
            background_uri, st.session_state['studio_present'])
try:
    stamp = tuple(path.stat().st_mtime_ns for path in FUSION_ARTIFACTS)
    with st.spinner('Loading the saved fruit model…'):
        bundle = model_bundle(stamp)
    meta = bundle['metadata']
except (FileNotFoundError, OSError, ValueError) as exc:
    hero(False)
    st.error(f'The fruit model could not be loaded: {exc}')
    st.stop()

hero(True, st.session_state['studio_page'] == 'Overview')
profiles, profile_stamp, colour_error = None, None, ''
try:
    profile_stamp = COLOUR_PROFILES.stat().st_mtime_ns
    profiles = colour_profiles(profile_stamp)
except (OSError, ValueError, KeyError) as exc:
    colour_error = f'Colour references are unavailable. Run build_colour_profiles.py to enable RGB/HSV category comparisons. Details: {exc}'
if st.session_state['studio_present']:
    index = PAGES.index(st.session_state['studio_page'])
    previous, counter, following = st.columns([1, 3, 1])
    # Fixed targets make repeated callback delivery idempotent during tab reruns.
    with previous: st.button('← Previous', on_click=go_page, args=(PAGES[(index - 1) % len(PAGES)],), width='stretch')
    with counter:
        st.html(f'<div class="slide-counter"><span>SLIDE {index + 1:02} / 06</span><strong>{escape(PAGES[index])}</strong></div>')
    with following: st.button('Next →', on_click=go_page, args=(PAGES[(index + 1) % len(PAGES)],), width='stretch')

tabs = st.tabs(PAGES, key='studio_page', on_change='rerun')
current = st.session_state['studio_page']
with tabs[PAGES.index(current)]:
    if current == 'Overview': overview()
    elif current == 'Single Photo': single_photo()
    elif current == 'Batch Photos': batch_photos()
    elif current == 'Training Results': training_results()
    elif current == 'Prediction History': history_page()
    elif current == 'Project Flowchart':
        heading('07', 'How an assessment is made', 'Follow the training process and the live photo assessment. Open a step to read its details.')
        flowchart(meta)
        st.caption('Offline training produces the saved bundle used by live inference. The website does not train on uploaded photos.')
        st.download_button('Download workflow explanation', flow_markdown(meta).encode('utf-8'), 'oilpalm_studio_workflow.md', 'text/markdown')
        with st.expander('Historical baseline diagram: 700 calculated features'):
            chart = APP / 'assets/project_flowchart.png'
            if chart.exists():
                st.image(str(chart), caption='Historical baseline: 700 calculated features. The current workflow above uses 2,176 learned features and XGBoost.', width='stretch')
            for extension, mime in [('png', 'image/png'), ('svg', 'image/svg+xml'), ('pdf', 'application/pdf'), ('mmd', 'text/plain')]:
                path = APP / f'assets/project_flowchart.{extension}'
                if path.exists():
                    st.download_button(f'Download earlier flowchart {extension.upper()}', path.read_bytes(), path.name, mime)

appearance()
st.html('<footer class="studio-footer"><div class="studio-footer-identity"><strong>OilPalm Studio · Project II</strong><span>WAFIUDDIN BIN WAHIB B122320148</span><span>BACHELOR DEGREE PROJECT</span><span>UNIVERSITI TEKNIKAL MALAYSIA MELAKA</span></div><span>Research prototype · Confirm harvest decisions in the field</span></footer>')
