import torch
from feature_extractor import load_feature_extractor

model = load_feature_extractor("../models/best_model.pth")

dummy = torch.randn(1, 3, 224, 224).to(next(model.parameters()).device)

with torch.no_grad():
    features = model(dummy)

print(features.shape)
