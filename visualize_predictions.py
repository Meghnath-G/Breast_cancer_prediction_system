import torch
import torch.nn as nn
from torchvision import models
import matplotlib.pyplot as plt
import random
from utils import get_dataloaders

# ---------------- CONFIG ----------------
DATA_DIR = "dataset_final"
BATCH_SIZE = 16
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

classes = ["benign", "benign_without_callback", "malignant"]

# ---------------- DATA ----------------
_, _, test_loader, test_ds = get_dataloaders(DATA_DIR, BATCH_SIZE)

# ---------------- MODEL ----------------
model = models.resnet18(weights="IMAGENET1K_V1")

for param in model.parameters():
    param.requires_grad = False

model.fc = nn.Linear(model.fc.in_features, 3)

for param in model.layer4.parameters():
    param.requires_grad = True

for param in model.fc.parameters():
    param.requires_grad = True

model = model.to(DEVICE)

model.load_state_dict(torch.load("models/best_model.pth", map_location=DEVICE))
model.eval()

# ---------------- RANDOM SAMPLE VISUALIZATION ----------------
def show_predictions(num_images=6):
    indices = random.sample(range(len(test_ds)), num_images)

    plt.figure(figsize=(12, 6))

    for i, idx in enumerate(indices):
        image, label = test_ds[idx]
        input_img = image.unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            output = model(input_img)
            pred = output.argmax(1).item()

        # Convert tensor to image
        img = image.permute(1, 2, 0).cpu().numpy()
        img = (img - img.min()) / (img.max() - img.min())

        plt.subplot(2, num_images // 2, i + 1)
        plt.imshow(img)
        plt.axis("off")
        plt.title(
            f"Actual: {classes[label]}\nPred: {classes[pred]}",
            color="green" if label == pred else "red"
        )

    plt.suptitle("Model Predictions on Test Images", fontsize=14)
    plt.tight_layout()
    plt.show()

# ---------------- RUN ----------------
show_predictions(num_images=6)
