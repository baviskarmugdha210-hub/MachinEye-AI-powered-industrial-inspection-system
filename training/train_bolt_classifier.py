from pathlib import Path
import copy
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.models import resnet18, ResNet18_Weights

ROOT = Path("dataset/bolt_classifier")
OUTPUT = Path("models/bolt_classifier.pt")
CLASSES = ["good", "lacking", "over-coupling", "paint", "scratch"]
EPOCHS = 20
BATCH_SIZE = 16
SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(8),
    transforms.ColorJitter(brightness=0.15, contrast=0.15),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])

eval_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])

train_ds = datasets.ImageFolder(ROOT / "train", transform=train_tf)
val_ds = datasets.ImageFolder(ROOT / "val", transform=eval_tf)

if train_ds.classes != CLASSES or val_ds.classes != CLASSES:
    raise SystemExit("Class folder mismatch. Training stopped.")

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

counts = np.bincount(train_ds.targets, minlength=len(CLASSES))
weights = len(train_ds) / (len(CLASSES) * counts)
class_weights = torch.tensor(weights, dtype=torch.float32, device=device)

model = resnet18(weights=ResNet18_Weights.DEFAULT)
model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
model = model.to(device)

criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.0001, weight_decay=0.0001)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="max", patience=3, factor=0.5
)

best_accuracy = -1
best_state = None

print("Device:", device)
print("Training images:", len(train_ds))
print("Validation images:", len(val_ds))
print("Class counts:", dict(zip(CLASSES, counts.tolist())))

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = criterion(model(images), labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(labels)

    model.eval()
    correct = total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            predictions = model(images).argmax(1)
            correct += (predictions == labels).sum().item()
            total += len(labels)

    accuracy = correct / total
    scheduler.step(accuracy)

    print(f"Epoch {epoch+1:02d}/{EPOCHS} | "
          f"Loss: {total_loss/len(train_ds):.4f} | "
          f"Val accuracy: {accuracy:.3f}")

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_state = copy.deepcopy(model.state_dict())

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
torch.save({
    "state_dict": best_state,
    "classes": CLASSES,
    "image_size": 224,
    "validation_accuracy": best_accuracy,
}, OUTPUT)

print("\nBest validation accuracy:", round(best_accuracy, 4))
print("Saved:", OUTPUT)

