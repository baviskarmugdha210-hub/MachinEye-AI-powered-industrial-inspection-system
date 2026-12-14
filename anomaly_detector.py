"""Patch-memory anomaly scoring (ResNet18 features). Works for any component model."""
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.models import resnet18, ResNet18_Weights

import config

IMAGE_SIZE = 512
FEATURE_GRID = 32
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


class FeatureExtractor(torch.nn.Module):

    def __init__(self):
        super().__init__()
        model = resnet18(weights=ResNet18_Weights.DEFAULT)
        self.stem = torch.nn.Sequential(
            model.conv1, model.bn1, model.relu, model.maxpool, model.layer1,
        )
        self.layer2 = model.layer2
        self.layer3 = model.layer3
        self.eval()

    def forward(self, x):
        x = self.stem(x)
        f2 = self.layer2(x)
        f3 = self.layer3(f2)
        f3 = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        features = torch.cat([f2, f3], dim=1)
        features = F.adaptive_avg_pool2d(features, (FEATURE_GRID, FEATURE_GRID))
        features = F.normalize(features, p=2, dim=1)
        return features.permute(0, 2, 3, 1).reshape(x.shape[0], -1, 384)


def to_tensor(image):
    image = image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
    tensor = torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).float() / 255.0
    return ((tensor - MEAN) / STD).unsqueeze(0)


def load_anomaly_model(component):
    path = config.anomaly_model_path(component)
    if path is None:
        raise FileNotFoundError(f"No anomaly model installed for {component}.")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    memory_bank = F.normalize(checkpoint["memory_bank"].cpu(), p=2, dim=1)
    return FeatureExtractor(), memory_bank


def score_image(image, extractor, memory_bank):
    """Return (image score, 32x32 patch score map). Higher means less normal."""
    with torch.inference_mode():
        features = extractor(to_tensor(image))[0]
        scores = []
        for start in range(0, len(features), 128):
            similarity = features[start:start + 128] @ memory_bank.T
            scores.append(1 - similarity.max(dim=1).values)
        scores = torch.cat(scores).numpy()

    top = max(1, int(len(scores) * 0.01))
    image_score = float(np.sort(scores)[-top:].mean())
    return image_score, scores.reshape(FEATURE_GRID, FEATURE_GRID)
