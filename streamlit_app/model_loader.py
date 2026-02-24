import torch
import torch.nn as nn
from torchvision import models

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CLASSES = ["benign", "benign_without_callback", "malignant"]

def load_model(model_path="../models/best_model.pth"):
    model = models.resnet18(weights="IMAGENET1K_V1")

    # Freeze backbone
    for param in model.parameters():
        param.requires_grad = False

    # Classifier
    model.fc = nn.Linear(model.fc.in_features, 3)

    # Unfreeze last block + classifier
    for param in model.layer4.parameters():
        param.requires_grad = True
    for param in model.fc.parameters():
        param.requires_grad = True

    model.load_state_dict(
        torch.load(model_path, map_location=DEVICE)
    )
    model.to(DEVICE)
    model.eval()

    return model
