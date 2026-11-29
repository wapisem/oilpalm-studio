"""Portable inference with the unchanged evaluated fusion SVM and backbones."""
import os
from pathlib import Path
import sys

import joblib
import numpy as np
from sklearn.preprocessing import normalize
import torch
from torchvision import models, transforms

APP = Path(__file__).resolve().parent
FUSION_DIR = APP / 'models/ripeness_fusion_v1'
BACKBONE_DIR = APP / 'models/backbones'
BLOCKS = [('efficientnet_b0', 'efficientnet_b0_finetuned_learned'),
          ('resnet18', 'resnet18_finetuned_learned'), ('dinov2_vits14', 'dinov2_vits14_frozen')]


def load_fusion():
    torch.set_num_threads(max(1, int(os.environ.get('OILPALM_THREADS', '2'))))
    saved = joblib.load(FUSION_DIR / 'fusion_model.joblib')
    if list(saved['blocks']) != BLOCKS:
        raise ValueError('The saved model requires an unexpected backbone configuration.')
    # Import the bundled, pinned architecture instead of a machine-specific hub cache.
    vendor = str(APP / 'vendor/dinov2')
    if vendor not in sys.path:
        sys.path.insert(0, vendor)
    from dinov2.hub.backbones import dinov2_vits14
    networks = []
    for architecture, prefix in saved['blocks']:
        if architecture == 'dinov2_vits14':
            network = dinov2_vits14(pretrained=False)
            network.head = torch.nn.Identity()
        elif architecture == 'resnet18':
            network = models.resnet18(weights=None)
            network.fc = torch.nn.Identity()
        elif architecture == 'efficientnet_b0':
            network = models.efficientnet_b0(weights=None)
            network.classifier = torch.nn.Identity()
        else:
            raise ValueError(f'Unsupported architecture: {architecture}')
        network.load_state_dict(torch.load(BACKBONE_DIR / (prefix + '_backbone.pt'),
                                          map_location='cpu', weights_only=True))
        networks.append(network.eval())
    transform = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
        transforms.Normalize([.485, .456, .406], [.229, .224, .225])])
    return dict(**saved, networks=networks, transform=transform, device=torch.device('cpu'))


@torch.inference_mode()
def predict_grades(images, bundle, stage_callback=None):
    pixels = torch.stack([bundle['transform'](image.convert('RGB')) for image in images])
    blocks = [((network(pixels) + network(pixels.flip(-1))) / 2).numpy()
              for network in bundle['networks']]
    setting = bundle['selection']
    features = np.concatenate([normalize(block) * np.sqrt(weight)
                               for block, weight in zip(blocks, setting['weights'])], axis=1).astype('float32')
    if stage_callback:
        stage_callback('inference')
    similarity = np.clip(features @ bundle['reference'].T, -1, 1)
    kernel = np.exp(-2 * setting['gamma'] * (1 - similarity))
    model = bundle['model']
    scores = model.decision_function(kernel)
    scores = np.exp(scores - scores.max(axis=1, keepdims=True))
    scores /= scores.sum(axis=1, keepdims=True)
    labels = np.asarray(bundle['classes'])[model.classes_.astype(int)]
    return labels, scores
