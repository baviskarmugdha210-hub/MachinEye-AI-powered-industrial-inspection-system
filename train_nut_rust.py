import copy
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import models, transforms

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

ROOT = Path("dataset/metal_nut/metal_nut")
OUT = Path("models/nut_rust_classifier")
OUT.mkdir(parents=True, exist_ok=True)

CLASSES = [
    ("Normal", ROOT / "train/good", 0),
    ("Discoloration", ROOT / "test/color", 1),
]

paths, labels = [], []
for name, folder, label in CLASSES:
    files = sorted(p for p in folder.iterdir()
                   if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    paths.extend(files)
    labels.extend([label] * len(files))
    print(f"{name}: {len(files)} images")

if len(paths) != 242 or labels.count(1) != 22:
    raise RuntimeError("Unexpected dataset size. Training stopped.")

class NutDataset(Dataset):
    def __init__(self, paths, labels, training=False):
        self.paths = paths
        self.labels = labels
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip() if training else transforms.Lambda(lambda x: x),
            transforms.RandomRotation(12) if training else transforms.Lambda(lambda x: x),
            transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.10)
                if training else transforms.Lambda(lambda x: x),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        image = Image.open(self.paths[index]).convert("RGB")
        return self.transform(image), self.labels[index]

device = torch.device("cpu")
print("Device:", device)

def create_model():
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    for param in model.parameters():
        param.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, 2)
    return model.to(device)

# Five-fold stratified evaluation. Each discoloration image is held out once.
dataset = NutDataset(paths, labels, training=True)
splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
fold_results = []

for fold, (train_idx, val_idx) in enumerate(
        splitter.split(np.zeros(len(labels)), labels), 1):
    print(f"\nFold {fold}/5")

    train_ds = NutDataset(paths, labels, training=True)
    val_ds = NutDataset(paths, labels, training=False)

    train_loader = DataLoader(Subset(train_ds, train_idx),
                              batch_size=16, shuffle=True)
    val_loader = DataLoader(Subset(val_ds, val_idx),
                            batch_size=16, shuffle=False)

    model = create_model()
    optimizer = torch.optim.Adam(model.fc.parameters(), lr=0.0005)
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor([1.0, 5.0], device=device)
    )

    best_loss = float("inf")
    best_state = None

    for epoch in range(1, 9):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()

        model.eval()
        total_loss, count = 0.0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                total_loss += criterion(logits, y).item() * len(y)
                count += len(y)

        val_loss = total_loss / count
        print(f"Epoch {epoch}: validation loss={val_loss:.4f}")

        if val_loss < best_loss:
            best_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()

    predictions, actual = [], []
    with torch.no_grad():
        for x, y in val_loader:
            probabilities = torch.softmax(model(x.to(device)), dim=1)
            predictions.extend(probabilities.argmax(1).cpu().tolist())
            actual.extend(y.tolist())

    fold_results.extend(zip(actual, predictions))
    print("Fold confusion matrix:")
    print(confusion_matrix(actual, predictions, labels=[0, 1]))

print("\n========== CROSS-VALIDATION RESULTS ==========")
actual = [a for a, p in fold_results]
predicted = [p for a, p in fold_results]
print(confusion_matrix(actual, predicted, labels=[0, 1]))
print(classification_report(
    actual, predicted,
    labels=[0, 1],
    target_names=["Normal", "Discoloration"],
    zero_division=0
))

# Train final model on all available images after evaluation.
print("\nTraining final model on all 242 images...")
full_ds = NutDataset(paths, labels, training=True)
loader = DataLoader(full_ds, batch_size=16, shuffle=True)

model = create_model()
optimizer = torch.optim.Adam(model.fc.parameters(), lr=0.0005)
criterion = nn.CrossEntropyLoss(
    weight=torch.tensor([1.0, 5.0], device=device)
)

for epoch in range(1, 9):
    model.train()
    running_loss = 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * len(y)
    print(f"Final epoch {epoch}/8: loss={running_loss/len(full_ds):.4f}")

torch.save({
    "state_dict": model.state_dict(),
    "classes": ["Normal", "Discoloration"],
    "architecture": "resnet18",
    "input_size": 224,
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
}, OUT / "nut_rust_resnet18.pt")

print("\nSaved:", OUT / "nut_rust_resnet18.pt")
print("Cross-validation evaluation completed.")
