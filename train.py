import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models
from tqdm import tqdm
import os
from utils import get_dataloaders

# ---------------- CONFIG ----------------
DATA_DIR = "dataset_final"
BATCH_SIZE = 16
EPOCHS = 20
LR = 1e-4
#LR = 1e-5

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

os.makedirs("models", exist_ok=True)

# ---------------- DATA ----------------
train_loader, val_loader, _, train_ds = get_dataloaders(DATA_DIR, BATCH_SIZE)

class_counts = torch.bincount(torch.tensor(train_ds.targets))
class_weights = 1. / class_counts.float()
class_weights = class_weights.to(DEVICE)

# ---------------- MODEL ----------------
model = models.resnet18(weights="IMAGENET1K_V1")

# freeze all layers
for param in model.parameters():
    param.requires_grad = False

# replace classifier
model.fc = nn.Linear(model.fc.in_features, 3)
"""num_ftrs = model.fc.in_features
model.fc = nn.Sequential(
    nn.Dropout(0.5),              # Drop 50% of neurons randomly
    nn.Linear(num_ftrs, 3)
)"""

# unfreeze last block
for param in model.layer4.parameters():
    param.requires_grad = True

# unfreeze classifier
for param in model.fc.parameters():
    param.requires_grad = True

model = model.to(DEVICE)


criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LR)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode='max',
    factor=0.3,
    patience=2,
    verbose=True
)

train_acc_list = []
val_acc_list = []
train_loss_list = []

# ---------------- TRAIN LOOP ----------------
best_val_acc = 0.0

for epoch in range(EPOCHS):
    model.train()
    train_correct = 0
    train_total = 0
    train_loss = 0

    for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        train_loss += loss.item()
        preds = outputs.argmax(1)
        train_correct += (preds == labels).sum().item()
        train_total += labels.size(0)

    train_acc = (train_correct / train_total)*100

    # -------- VALIDATION --------
    model.eval()
    val_correct = 0
    val_total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            preds = outputs.argmax(1)
            val_correct += (preds == labels).sum().item()
            val_total += labels.size(0)

    val_acc = (val_correct / val_total)*100
    scheduler.step(val_acc)

    print(f"\nEpoch {epoch+1}")
    print(f"Train Acc: {train_acc:.4f}")
    print(f"Val Acc  : {val_acc:.4f}")

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), "models/best_model.pth")
        print("✅ Best model saved")

    avg_train_loss = train_loss / len(train_loader)

    train_acc_list.append(train_acc)
    val_acc_list.append(val_acc)
    train_loss_list.append(avg_train_loss)

print("\nTraining complete.")
import numpy as np

np.save("train_acc.npy", train_acc_list)
np.save("val_acc.npy", val_acc_list)
np.save("train_loss.npy", train_loss_list)
print("Metrics saved.")
