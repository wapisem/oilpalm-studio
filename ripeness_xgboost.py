"""Three saved image backbones followed by a native XGBoost classifier."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
from sklearn.preprocessing import normalize
import torch
from torchvision import models, transforms
import xgboost as xgb

APP = Path(__file__).resolve().parent
MODEL_DIR = APP / 'models/ripeness_xgboost_v1'
BACKBONE_DIR = APP / 'models/backbones'
if not BACKBONE_DIR.exists():
    BACKBONE_DIR = APP.parents[1] / '03_Models_and_Training_Results/Ripeness_Transfer_2026-11-07'
BLOCKS = [('efficientnet_b0', 'efficientnet_b0_finetuned_learned'),
          ('resnet18', 'resnet18_finetuned_learned'),
          ('dinov2_vits14', 'dinov2_vits14_frozen')]


def load_backbones():
    torch.set_num_threads(4)
    vendor = APP / 'vendor/dinov2'
    if not vendor.exists():
        vendor = Path(torch.hub.get_dir()) / 'facebookresearch_dinov2_7764ea0f912e53c92e82eb78a2a1631e92725fc8'
    networks = []
    for architecture, prefix in BLOCKS:
        if architecture == 'dinov2_vits14':
            if not vendor.is_dir():
                raise FileNotFoundError(f'Local DINOv2 architecture source is missing: {vendor}')
            if str(vendor) not in sys.path:
                sys.path.insert(0, str(vendor))
            from dinov2.hub.backbones import dinov2_vits14
            network = dinov2_vits14(pretrained=False)
            network.head = torch.nn.Identity()
        elif architecture == 'resnet18':
            network = models.resnet18(weights=None)
            network.fc = torch.nn.Identity()
        else:
            network = models.efficientnet_b0(weights=None)
            network.classifier = torch.nn.Identity()
        network.load_state_dict(torch.load(BACKBONE_DIR / (prefix + '_backbone.pt'),
                                           map_location='cpu', weights_only=True))
        networks.append(network.eval())
    transform = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
        transforms.Normalize([.485, .456, .406], [.229, .224, .225])])
    return dict(networks=networks, transform=transform, device=torch.device('cpu'))


def combine_features(blocks):
    return np.concatenate([normalize(block) for block in blocks], axis=1).astype('float32')


@torch.inference_mode()
def extract_features(images, bundle):
    pixels = torch.stack([bundle['transform'](image.convert('RGB')) for image in images])
    blocks = [((network(pixels) + network(pixels.flip(-1))) / 2).numpy()
              for network in bundle['networks']]
    features = combine_features(blocks)
    if features.shape[1] != 2176 or not np.isfinite(features).all():
        raise ValueError('Invalid three-backbone feature vector.')
    return features


def load_xgboost():
    spec = json.loads((MODEL_DIR / 'feature_spec.json').read_text(encoding='utf-8'))
    if spec['blocks'] != [list(block) for block in BLOCKS] or spec['feature_count'] != 2176:
        raise ValueError('Unsupported XGBoost feature configuration.')
    for name, expected in spec['backbone_sha256'].items():
        if hashlib.sha256((BACKBONE_DIR / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'The XGBoost release requires different backbone weights: {name}')
    classifier = xgb.XGBClassifier()
    try:
        classifier.load_model(MODEL_DIR / 'xgboost_model.ubj')
    except xgb.core.XGBoostError as exc:
        raise ValueError('The saved XGBoost classifier could not be loaded.') from exc
    classifier.set_params(device='cpu', n_jobs=4)
    if classifier.n_features_in_ != spec['feature_count'] or classifier.n_classes_ != len(spec['classes']):
        raise ValueError('The classifier and feature specification disagree.')
    return dict(**load_backbones(), classifier=classifier, classes=spec['classes'])


def predict_grades(images, bundle, stage_callback=None):
    features = extract_features(images, bundle)
    if stage_callback:
        stage_callback('inference')
    try:
        scores = bundle['classifier'].predict_proba(features)
    except xgb.core.XGBoostError as exc:
        raise ValueError('The XGBoost classifier could not process these image features.') from exc
    if scores.shape != (len(images), len(bundle['classes'])):
        raise ValueError('The XGBoost classifier returned an unexpected class count.')
    if not np.isfinite(scores).all() or not np.allclose(scores.sum(axis=1), 1, atol=1e-5):
        raise ValueError('The XGBoost classifier returned invalid scores.')
    return np.asarray(bundle['classes']), scores
