import torch
import torch.nn as nn
from torchvision import models
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import seaborn as sns
import matplotlib.pyplot as plt

from utils import get_dataloaders

# ---------------- CONFIG ----------------
DATA_DIR = "dataset_final"
BATCH_SIZE = 16
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

classes = ["benign", "benign_without_callback", "malignant"]

# ---------------- DATA ----------------
_, _, test_loader, _ = get_dataloaders(DATA_DIR, BATCH_SIZE)

# ---------------- MODEL (SAME AS train.py) ----------------
model = models.resnet18(weights="IMAGENET1K_V1")

for param in model.parameters():
    param.requires_grad = False

model.fc = nn.Linear(model.fc.in_features, 3)

for param in model.layer4.parameters():
    param.requires_grad = True

for param in model.fc.parameters():
    param.requires_grad = True

model = model.to(DEVICE)

# ---------------- LOAD BEST MODEL ----------------
model.load_state_dict(torch.load("models/best_model.pth", map_location=DEVICE))
model.eval()

# ---------------- EVALUATION ----------------
y_true = []
y_pred = []

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        outputs = model(images)
        preds = outputs.argmax(1)

        y_true.extend(labels.cpu().numpy())
        y_pred.extend(preds.cpu().numpy())

# ---------------- METRICS ----------------
acc = accuracy_score(y_true, y_pred)
print(f"\n✅ Test Accuracy: {acc*100:.2f}%\n")

print("📊 Classification Report:\n")
print(classification_report(
    y_true,
    y_pred,
    target_names=classes,
    digits=4
))

# ---------------- CONFUSION MATRIX ----------------
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(6,5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=classes,
    yticklabels=classes
)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix (Test Set)")
plt.tight_layout()
plt.show()

