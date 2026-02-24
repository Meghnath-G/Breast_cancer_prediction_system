import torch
import numpy as np
from tqdm import tqdm
import sys
import os

sys.path.append(os.path.abspath(".."))

from feature_extractor import load_feature_extractor
from utils import get_dataloaders

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

DATA_DIR = "../dataset_final"
BATCH_SIZE = 16
MODEL_PATH = "../models/best_model.pth"

SAVE_DIR = "../models"
FEATURE_FILE = f"{SAVE_DIR}/svm_features.npy"
LABEL_FILE   = f"{SAVE_DIR}/svm_labels.npy"


def extract_features():
    # Load feature extractor (ResNet18 + CBAM)
    model = load_feature_extractor(MODEL_PATH)

    # Use validation + test for SVM (recommended)
    _, val_loader, test_loader, _ = get_dataloaders(DATA_DIR, BATCH_SIZE)

    features_list = []
    labels_list = []

    model.eval()
    with torch.no_grad():
        for loader in [val_loader, test_loader]:
            for images, labels in tqdm(loader, desc="Extracting features"):
                images = images.to(DEVICE)

                feats = model(images)          # [B, 512, 1, 1]
                feats = feats.view(feats.size(0), -1)  # [B, 512]

                features_list.append(feats.cpu().numpy())
                labels_list.append(labels.numpy())

    features = np.concatenate(features_list, axis=0)
    labels   = np.concatenate(labels_list, axis=0)

    np.save(FEATURE_FILE, features)
    np.save(LABEL_FILE, labels)

    print("✅ Features saved:", FEATURE_FILE)
    print("✅ Labels saved  :", LABEL_FILE)
    print("Feature shape:", features.shape)
    print("Label shape  :", labels.shape)


if __name__ == "__main__":
    extract_features()
