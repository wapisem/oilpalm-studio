"""Offline, CPU-only regression checks for the self-contained deployment copy."""
import hashlib
from contextlib import chdir
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import socket
import sys
import tempfile
from unittest.mock import patch

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from streamlit.proto.Common_pb2 import FileURLs
from streamlit.runtime.uploaded_file_manager import UploadedFile, UploadedFileRec
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parent


def uploaded(name, raw):
    return UploadedFile(UploadedFileRec(file_id=name, name=name, type='image/jpeg', data=raw), FileURLs())


def check(app):
    assert not app.exception, [error.message for error in app.exception]


def html(app):
    return '\n'.join(item.proto.body for item in app.get('html') if not item.proto.body.startswith('<style>'))


def run():
    original_cwd = Path.cwd()
    original_hub = torch.hub.get_dir()
    outbound_attempts = []

    def no_network(*args, **kwargs):
        outbound_attempts.append(repr(args[1:] if len(args) > 1 else args))
        raise AssertionError('Runtime attempted an outbound network connection.')

    result = {'passed': False, 'python': platform.python_version(), 'platform': platform.system(),
              'torch': torch.__version__, 'xgboost': xgb.__version__, 'device': 'cpu'}
    try:
        with tempfile.TemporaryDirectory(prefix='oilpalm-offline-') as directory:
            work = Path(directory)
            torch.hub.set_dir(str(work / 'empty_torch_cache'))
            with chdir(work), patch.object(socket.socket, 'connect', no_network), patch.object(socket, 'create_connection', no_network):
                from ripeness_studio_core import (load_bundle, DATASET, MODEL_DIR, HISTORY,
                    GRADES, predict_photo, decode_photo, append_history, fruit_history,
                    make_record, FUSION_ARTIFACTS)
                from studio_ui import PAGES
                assert DATASET == APP / 'examples'
                assert not HISTORY.exists(), 'A user history CSV must not be included.'
                artifact_paths = [*FUSION_ARTIFACTS, *(APP / 'models/fruit_domain_v1').glob('*')]
                before = {p.relative_to(APP).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in artifact_paths if p.is_file()}
                expected = json.loads((APP / 'artifact_manifest.json').read_text())['model_sha256']
                for name, digest in expected.items():
                    assert hashlib.sha256((APP / name).read_bytes()).hexdigest() == digest, name
                bundle = load_bundle()
                assert isinstance(bundle['classifier'], xgb.XGBClassifier)
                assert bundle['classifier'].n_features_in_ == 2176
                config = json.loads(bundle['classifier'].get_booster().save_config())
                assert config['learner']['gradient_booster']['name'] == 'gbtree'
                assert config['learner']['generic_param']['device'] == 'cpu'
                assert 'XGBoost' in bundle['metadata']['model']
                assert 'reference' not in bundle, 'The active grader must not load an SVM reference set.'
                predictions = pd.read_csv(MODEL_DIR / 'test_predictions.csv')
                count = 0
                for grade in GRADES:
                    for _, row in predictions[predictions.label == grade].sample(3, random_state=42).iterrows():
                        raw = (DATASET / row.relative_path).read_bytes()
                        label, confidence, scores = predict_photo(decode_photo(raw), bundle)
                        assert label == row.predicted_label, (row.relative_path, label, row.predicted_label)
                        assert np.isclose(confidence, row.confidence * 100, atol=1e-3), (confidence, row.confidence)
                        assert np.isclose(scores.Probability.sum(), 100)
                        count += 1
                print(f'{count} saved predictions matched on CPU with an empty Torch cache.', flush=True)
                append_history([make_record('private.jpg', 'ripe', 90, 'test')])
                assert not HISTORY.exists()
                private = work / 'private.csv'
                private.write_text('File,Ripeness\nprivate.jpg,Ripe\n', encoding='utf-8')
                assert fruit_history(private).empty, 'History must remain hidden even if a CSV exists.'

                overview = AppTest.from_file(str(APP / 'app_ripeness_studio.py'), default_timeout=180).run()
                check(overview)
                assert html(overview).count('class="grade-card"') == 6
                for grade in GRADES:
                    overview.radio(key='studio_guide_grade').set_value(grade).run()
                    check(overview)
                    assert not overview.warning
                overview.toggle(key='studio_demo_enabled').set_value(True).run()
                for grade in GRADES:
                    overview.selectbox(key='studio_demo_grade').select(grade).run()
                    check(overview)
                    assert 'Fruit analysis result' in html(overview)
                overview.toggle(key='studio_demo_enabled').set_value(False).run()
                next(b for b in overview.button if b.label == 'Assess a fruit photo').click().run()
                check(overview)
                assert overview.session_state['studio_page'] == 'Single Photo'

                for page in PAGES:
                    app = AppTest.from_file(str(APP / 'app_ripeness_studio.py'), default_timeout=180)
                    app.session_state['studio_page'] = page
                    app.run()
                    check(app)
                    if page == 'Prediction History':
                        assert any('does not provide a shared visitor history' in item.value for item in app.info)
                    if page == 'Project Flowchart':
                        assert html(app).count('class="pipeline-step"') == 14
                    if page == 'Training Results':
                        for grade in ['All grades', *GRADES]:
                            app.selectbox(key='studio_error_grade').select(grade).run()
                            check(app)
                    print(f'Page passed: {page}', flush=True)

                row = predictions[predictions.label == 'ripe'].sample(1, random_state=42).iloc[0]
                raw = (DATASET / row.relative_path).read_bytes()
                single = AppTest.from_file(str(APP / 'app_ripeness_studio.py'), default_timeout=180)
                single.session_state['studio_page'] = 'Single Photo'
                single.session_state['studio_fruit_upload'] = uploaded('sample.jpg', raw)
                single.run()
                check(single)
                assert 'Fruit analysis result' in html(single)
                assert len(single.get('download_button')) == 3
                assert len(single.get('plotly_chart')) == 3
                for item in single.get('plotly_chart'):
                    assert 'RGB colour distribution' not in item.proto.spec
                    assert 'Colour score for every category' not in item.proto.spec
                single.run()
                check(single)
                assert not HISTORY.exists()
                for preset in ['Subtle grid', 'Oil-palm photo', 'Custom photo', 'Plain light']:
                    single.selectbox(key='studio_background').select(preset).run()
                    check(single)
                single.selectbox(key='studio_background').select('Custom photo').run()
                single.session_state['studio_background_file'] = uploaded('background.jpg', raw)
                single.run()
                check(single)
                assert single.session_state['studio_background_uri'].startswith('data:image/jpeg;base64,')
                single.session_state['studio_fruit_upload'] = uploaded('corrupt.jpg', b'bad image')
                single.run()
                check(single)
                assert single.error

                batch = AppTest.from_file(str(APP / 'app_ripeness_studio.py'), default_timeout=180)
                batch.session_state['studio_page'] = 'Batch Photos'
                batch.session_state['studio_batch_files'] = [uploaded('sample.jpg', raw), uploaded('corrupt.jpg', b'bad image')]
                batch.run()
                check(batch)
                assert len(batch.get('download_button')) == 4
                assert batch.warning
                assert not HISTORY.exists()
                after = {p.relative_to(APP).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in artifact_paths if p.is_file()}
                assert before == after
                assert not outbound_attempts
                result.update(passed=True, golden_predictions=count, pages=PAGES,
                    classifier_type=type(bundle['classifier']).__name__,
                    model_version=bundle['metadata']['version'],
                    six_demonstrations=True, single_and_batch_uploads=True, colour_and_pdf_exports=True,
                    invalid_image_handling=True, custom_background=True, protected_artifacts_unchanged=True,
                    shared_history_disabled=True, empty_torch_cache=True, outbound_connections=0,
                    unrelated_working_directory=True, historical_accuracy=bundle['metadata']['accuracy'],
                    model_sha256=after)
    except Exception as exc:
        result.update(passed=False, error=str(exc))
        raise
    finally:
        os.chdir(original_cwd)
        torch.hub.set_dir(original_hub)
        (APP / 'verification_results.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    run()
