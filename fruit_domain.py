"""Separate oil-palm fruit-bunch input check, before six-class grading.

The binary classifier uses frozen ResNet18 ImageNet features. Its score is a
screening score, not a calibrated probability or a guarantee of object presence.
All runtime weights are local; uploads are never used for training.
"""
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
from PIL import Image
import torch
from torchvision import models

DOMAIN_DIR = Path(__file__).resolve().parent / 'models/fruit_domain_v1'
REJECTION_MESSAGE = ('No oil-palm fruit bunch detected. '
                     'Please upload a clear fruit-bunch photo.')


class NotFruitImage(ValueError):
    """Readable image rejected by the separate fruit-bunch screening model."""


class DomainCheckUnavailable(ValueError):
    """Never silently grade when the required input check cannot run."""


def load_feature_backbone(state_path=None):
    torch.set_num_threads(4)
    weights = models.ResNet18_Weights.IMAGENET1K_V1
    network = models.resnet18(weights=weights if state_path is None else None)
    network.fc = torch.nn.Identity()
    if state_path is not None:
        network.load_state_dict(torch.load(state_path, map_location='cpu', weights_only=True))
    network.eval()
    return network, weights.transforms()


def image_embeddings(images, network, transform):
    # Same whole-image letterbox at training and deployment: do not crop out a
    # small document/object in a wide photo. ImageNet normalization stays fixed.
    from PIL import ImageOps
    prepared = [ImageOps.pad(image.convert('RGB'), (256, 256),
                            method=Image.Resampling.BILINEAR, color=(128, 128, 128))
                for image in images]
    batch = torch.stack([transform(image) for image in prepared])
    with torch.inference_mode():
        return network(batch).numpy().astype(np.float32)


@lru_cache(maxsize=2)
def _load_guard(directory, stamp):
    root = Path(directory)
    saved = joblib.load(root / 'model.pkl')
    if saved.get('version') != 'fruit_domain_v1':
        raise ValueError('Unsupported fruit input-check model version.')
    network, transform = load_feature_backbone(root / 'backbone.pt')
    return saved, network, transform


def domain_version():
    """Include both files in cache keys, so older grading results cannot bypass a new check."""
    try:
        return tuple((DOMAIN_DIR / name).stat().st_mtime_ns
                     for name in ('model.pkl', 'backbone.pt'))
    except OSError as exc:
        raise DomainCheckUnavailable('Fruit-bunch checking is unavailable. Please restore '
                                     'the local fruit_domain_v1 model files before analysing photos.') from exc


def require_fruit_bunch(image):
    try:
        saved, network, transform = _load_guard(str(DOMAIN_DIR), domain_version())
        features = image_embeddings([image], network, transform)
        positive = int(np.flatnonzero(saved['classifier'].classes_ == 1)[0])
        score = float(saved['classifier'].predict_proba(features)[0, positive])
    except DomainCheckUnavailable:
        raise
    except (OSError, ValueError, RuntimeError, KeyError, IndexError) as exc:
        raise DomainCheckUnavailable('Fruit-bunch checking could not run. Please check '
                                     'the local input-check model files and try again.') from exc
    if not np.isfinite(score):
        raise DomainCheckUnavailable('Fruit-bunch checking returned an invalid score. Please try again.')
    if score < saved['threshold']:
        raise NotFruitImage(REJECTION_MESSAGE)
    return score
