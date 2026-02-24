import torch
import torch.nn as nn
from torchvision import models
from hybrid_cbam import CBAM

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def load_feature_extractor(model_path):
    # Load ResNet18 architecture
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 3)

    # Load trained weights
    model.load_state_dict(
        torch.load(model_path, map_location=DEVICE)
    )

    # Backbone (until layer4)
    backbone = nn.Sequential(
        model.conv1,
        model.bn1,
        model.relu,
        model.maxpool,
        model.layer1,
        model.layer2,
        model.layer3,
        model.layer4
    )

    # CBAM after last convolution block
    cbam = CBAM(in_channels=512)

    # Global Average Pooling
    gap = nn.AdaptiveAvgPool2d((1, 1))

    # Final feature extractor
    feature_extractor = nn.Sequential(
        backbone,
        cbam,
        gap
    )

    # Freeze everything
    for param in feature_extractor.parameters():
        param.requires_grad = False

    feature_extractor = feature_extractor.to(DEVICE)
    feature_extractor.eval()

    return feature_extractor
