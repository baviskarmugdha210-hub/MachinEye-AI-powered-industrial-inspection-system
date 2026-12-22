
# Import NumPy for numerical operations and PyTorch for deep learning.
import numpy as np
import torch
import torch.nn.functional as F

# Import PIL for image loading and preprocessing.
from PIL import Image

# Import pretrained ResNet18 architecture and ImageNet weights.
from torchvision.models import resnet18, ResNet18_Weights

# Import application configuration for locating anomaly detection models.
import config


# Define image dimensions and feature extraction parameters.
IMAGE_SIZE = 512
FEATURE_GRID = 32

# Define ImageNet normalization values used during model preprocessing.
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


# Define a ResNet18-based feature extractor for anomaly detection.
class FeatureExtractor(torch.nn.Module):

    def __init__(self):
        super().__init__()

        # Load ResNet18 with pretrained ImageNet weights.
        model = resnet18(weights=ResNet18_Weights.DEFAULT)

        # Extract the initial convolutional layers and first residual block.
        self.stem = torch.nn.Sequential(
            model.conv1, model.bn1, model.relu, model.maxpool, model.layer1,
        )

        # Retain the second and third residual blocks for deeper feature extraction.
        self.layer2 = model.layer2
        self.layer3 = model.layer3

        # Set the feature extractor to evaluation mode.
        self.eval()

    # Extract and combine visual features from multiple ResNet18 layers.
    def forward(self, x):

        # Extract initial image features through the stem layers.
        x = self.stem(x)

        # Extract intermediate and deeper image features.
        f2 = self.layer2(x)
        f3 = self.layer3(f2)

        # Resize deeper features to match the spatial dimensions of intermediate features.
        f3 = F.interpolate(
            f3,
            size=f2.shape[-2:],
            mode="bilinear",
            align_corners=False
        )

        # Combine features from both layers along the channel dimension.
        features = torch.cat([f2, f3], dim=1)

        # Reduce the feature map to a fixed 32x32 spatial grid.
        features = F.adaptive_avg_pool2d(
            features, (FEATURE_GRID, FEATURE_GRID)
        )

        # Normalize feature vectors to enable cosine similarity comparison.
        features = F.normalize(features, p=2, dim=1)

        # Rearrange features into a sequence of 384-dimensional patch vectors.
        return features.permute(0, 2, 3, 1).reshape(x.shape[0], -1, 384)


# Convert an input image into a normalized PyTorch tensor.
def to_tensor(image):

    # Convert the image to RGB and resize it to the required dimensions.
    image = image.convert("RGB").resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        Image.Resampling.BILINEAR
    )

    # Convert the image into a NumPy array and then a PyTorch tensor.
    tensor = torch.from_numpy(
        np.asarray(image).copy()
    ).permute(2, 0, 1).float() / 255.0

    # Normalize image channels and add a batch dimension.
    return ((tensor - MEAN) / STD).unsqueeze(0)


# Load the trained anomaly detection model for the specified component.
def load_anomaly_model(component):

    # Retrieve the available anomaly model path from the configuration.
    path = config.anomaly_model_path(component)

    # Raise an error if no compatible anomaly model is installed.
    if path is None:
        raise FileNotFoundError(
            f"No anomaly model installed for {component}."
        )

    # Load the trained model checkpoint using CPU mapping.
    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=False
    )

    # Retrieve and normalize the stored feature memory bank.
    memory_bank = F.normalize(
        checkpoint["memory_bank"].cpu(),
        p=2,
        dim=1
    )

    # Return the feature extractor and normalized memory bank.
    return FeatureExtractor(), memory_bank


# Calculate the overall anomaly score and spatial anomaly map for an image.
def score_image(image, extractor, memory_bank):
    """Return the image anomaly score and 32x32 patch anomaly map.
    Higher scores indicate greater deviation from normal patterns.
    """

    # Disable gradient calculations because this function only performs inference.
    with torch.inference_mode():

        # Extract normalized feature vectors from the input image.
        features = extractor(to_tensor(image))[0]

        # Initialize a list to store anomaly scores for individual patches.
        scores = []

        # Process feature vectors in batches of 128 to manage memory usage.
        for start in range(0, len(features), 128):

            # Calculate cosine similarity between image patches and memory bank features.
            similarity = features[start:start + 128] @ memory_bank.T

            # Convert maximum similarity into anomaly scores.
            # Lower similarity indicates a greater difference from normal patterns.
            scores.append(
                1 - similarity.max(dim=1).values
            )

        # Combine anomaly scores from all processed batches.
        scores = torch.cat(scores).numpy()

    # Select the top 1% highest anomaly scores.
    top = max(1, int(len(scores) * 0.01))

    # Calculate the average of the highest scores as the overall image anomaly score.
    image_score = float(np.sort(scores)[-top:].mean())

    # Reshape patch scores into a 32x32 spatial anomaly map.
    return image_score, scores.reshape(FEATURE_GRID, FEATURE_GRID)
