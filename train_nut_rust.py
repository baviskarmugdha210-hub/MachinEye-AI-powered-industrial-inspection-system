# Import libraries for model copying, randomization, and file handling.
import copy
import random
from pathlib import Path

# Import NumPy and PyTorch for numerical operations and deep learning.
import numpy as np
import torch
import torch.nn as nn

# Import image processing and machine learning evaluation utilities.
from PIL import Image
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix

# Import PyTorch dataset, data loading, and subset utilities.
from torch.utils.data import Dataset, DataLoader, Subset

# Import pretrained models and image transformations from Torchvision.
from torchvision import models, transforms


# Set a fixed random seed to make experiments reproducible.
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# Define the dataset directory and model output directory.
ROOT = Path("dataset/metal_nut/metal_nut")
OUT = Path("models/nut_rust_classifier")

# Create the output directory if it does not already exist.
OUT.mkdir(parents=True, exist_ok=True)


# Define the classification categories, their image directories, and numeric labels.
CLASSES = [
    ("Normal", ROOT / "train/good", 0),
    ("Discoloration", ROOT / "test/color", 1),
]


# Collect image file paths and their corresponding class labels.
paths, labels = [], []

for name, folder, label in CLASSES:

    # Retrieve supported image files from the current class directory.
    files = sorted(p for p in folder.iterdir()
                   if p.suffix.lower() in {".jpg", ".jpeg", ".png"})

    # Store image paths and assign the corresponding class label.
    paths.extend(files)
    labels.extend([label] * len(files))

    # Display the number of images found in each category.
    print(f"{name}: {len(files)} images")


# Verify the expected dataset size before starting model training.
if len(paths) != 242 or labels.count(1) != 22:
    raise RuntimeError("Unexpected dataset size. Training stopped.")


# Define a custom PyTorch dataset for loading and preprocessing nut images.
class NutDataset(Dataset):

    def __init__(self, paths, labels, training=False):
        # Store image paths and their corresponding labels.
        self.paths = paths
        self.labels = labels

        # Define image preprocessing and optional training augmentations.
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),  # Resize images to the model input dimensions.

            # Randomly flip images horizontally during training.
            transforms.RandomHorizontalFlip() if training else transforms.Lambda(lambda x: x),

            # Apply small random rotations to increase training image variation.
            transforms.RandomRotation(12) if training else transforms.Lambda(lambda x: x),

            # Randomly adjust image appearance to improve model robustness.
            transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.10)
                if training else transforms.Lambda(lambda x: x),

            transforms.ToTensor(),  # Convert images into PyTorch tensors.

            # Normalize images using ImageNet mean and standard deviation.
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225]),
        ])

    # Return the total number of images in the dataset.
    def __len__(self):
        return len(self.paths)

    # Load, preprocess, and return an image with its class label.
    def __getitem__(self, index):
        image = Image.open(self.paths[index]).convert("RGB")
        return self.transform(image), self.labels[index]


# Configure the model to run on the CPU.
device = torch.device("cpu")
print("Device:", device)


# Define a function to initialize the pretrained ResNet18 classifier.
def create_model():

    # Load ResNet18 with pretrained ImageNet weights.
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

    # Freeze pretrained layers to retain their learned image features.
    for param in model.parameters():
        param.requires_grad = False

    # Replace the final classification layer with a two-class output layer.
    model.fc = nn.Linear(model.fc.in_features, 2)

    # Move the model to the selected computing device.
    return model.to(device)


# Perform five-fold stratified cross-validation to evaluate model performance.
# Each discoloration image is included in the validation set exactly once.
dataset = NutDataset(paths, labels, training=True)
splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
fold_results = []


# Iterate through the five training and validation splits.
for fold, (train_idx, val_idx) in enumerate(
        splitter.split(np.zeros(len(labels)), labels), 1):

    print(f"\nFold {fold}/5")

    # Create separate datasets for training and validation.
    train_ds = NutDataset(paths, labels, training=True)
    val_ds = NutDataset(paths, labels, training=False)

    # Create data loaders for efficient batch-based image processing.
    train_loader = DataLoader(Subset(train_ds, train_idx),
                              batch_size=16, shuffle=True)
    val_loader = DataLoader(Subset(val_ds, val_idx),
                            batch_size=16, shuffle=False)

    # Initialize a fresh ResNet18 model for the current fold.
    model = create_model()

    # Configure Adam optimizer to update only the final classification layer.
    optimizer = torch.optim.Adam(model.fc.parameters(), lr=0.0005)

    # Apply class weighting to give greater importance to discoloration images.
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor([1.0, 5.0], device=device)
    )

    # Initialize variables to track the best validation performance.
    best_loss = float("inf")
    best_state = None

    # Train the model for eight epochs.
    for epoch in range(1, 9):
        model.train()  # Enable training mode.

        # Process each training batch and update model weights.
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)

            optimizer.zero_grad()  # Clear gradients from the previous iteration.
            loss = criterion(model(x), y)  # Calculate classification loss.
            loss.backward()  # Compute gradients through backpropagation.
            optimizer.step()  # Update trainable model parameters.

        # Switch to evaluation mode for validation.
        model.eval()
        total_loss, count = 0.0, 0

        # Evaluate the model without calculating gradients.
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)

                # Generate predictions and calculate validation loss.
                logits = model(x)
                total_loss += criterion(logits, y).item() * len(y)
                count += len(y)

        # Calculate the average validation loss for the current epoch.
        val_loss = total_loss / count
        print(f"Epoch {epoch}: validation loss={val_loss:.4f}")

        # Save the model weights whenever validation loss improves.
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())

    # Restore the best-performing model weights from the current fold.
    model.load_state_dict(best_state)
    model.eval()

    # Initialize lists to store validation predictions and actual labels.
    predictions, actual = [], []

    # Generate predictions for the validation dataset.
    with torch.no_grad():
        for x, y in val_loader:

            # Convert model outputs into class probabilities.
            probabilities = torch.softmax(model(x.to(device)), dim=1)

            # Store predicted classes and actual labels.
            predictions.extend(probabilities.argmax(1).cpu().tolist())
            actual.extend(y.tolist())

    # Add current fold predictions to the overall evaluation results.
    fold_results.extend(zip(actual, predictions))

    # Display the confusion matrix for the current fold.
    print("Fold confusion matrix:")
    print(confusion_matrix(actual, predictions, labels=[0, 1]))


# Combine predictions from all five folds for overall model evaluation.
print("\n CROSS-VALIDATION RESULTS")
actual = [a for a, p in fold_results]
predicted = [p for a, p in fold_results]

# Display the overall confusion matrix.
print(confusion_matrix(actual, predicted, labels=[0, 1]))

# Generate precision, recall, F1-score, and support for both classes.
print(classification_report(
    actual, predicted,
    labels=[0, 1],
    target_names=["Normal", "Discoloration"],
    zero_division=0
))


# Train the final model using all available images after cross-validation.
print("\nTraining final model on all 242 images...")

# Prepare the complete dataset and create its data loader.
full_ds = NutDataset(paths, labels, training=True)
loader = DataLoader(full_ds, batch_size=16, shuffle=True)

# Initialize a fresh ResNet18 model for final training.
model = create_model()

# Configure the optimizer and weighted classification loss.
optimizer = torch.optim.Adam(model.fc.parameters(), lr=0.0005)
criterion = nn.CrossEntropyLoss(
    weight=torch.tensor([1.0, 5.0], device=device)
)


# Train the final model for eight epochs using the complete dataset.
for epoch in range(1, 9):
    model.train()
    running_loss = 0.0

    # Process training batches and update model parameters.
    for x, y in loader:
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()

        # Accumulate batch loss for epoch-level reporting.
        running_loss += loss.item() * len(y)

    # Display the average training loss for the current epoch.
    print(f"Final epoch {epoch}/8: loss={running_loss/len(full_ds):.4f}")


# Save the trained model along with its architecture and preprocessing details.
torch.save({
    "state_dict": model.state_dict(),  # Trained model parameters.
    "classes": ["Normal", "Discoloration"],  # Classification labels.
    "architecture": "resnet18",  # Model architecture.
    "input_size": 224,  # Expected input image dimensions.
    "mean": [0.485, 0.456, 0.406],  # Image normalization mean.
    "std": [0.229, 0.224, 0.225],  # Image normalization standard deviation.
}, OUT / "nut_rust_resnet18.pt")


# Display the saved model location and confirm evaluation completion.
print("\nSaved:", OUT / "nut_rust_resnet18.pt")
print("Cross-validation evaluation completed.")
