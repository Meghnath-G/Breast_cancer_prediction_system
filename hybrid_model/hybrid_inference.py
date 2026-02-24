import sys
import os

BASE_DIR = os.path.abspath("..")
sys.path.append(BASE_DIR)
sys.path.append(os.path.join(BASE_DIR, "streamlit_app"))

import torch
import joblib
import numpy as np
from PIL import Image

from feature_extractor import load_feature_extractor
from preprocess import preprocess_image

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MODEL_PATH = "../models/best_model.pth"
SVM_PATH   = "../models/svm_model.pkl"

CLASSES = ["benign", "benign_without_callback", "malignant"]


class HybridPredictor:
    def __init__(self):
        self.feature_extractor = load_feature_extractor(MODEL_PATH)
        self.svm = joblib.load(SVM_PATH)

    def predict(self, image: Image.Image):
        # Preprocess image
        input_tensor = preprocess_image(image).to(DEVICE)

        # Extract deep features
        with torch.no_grad():
            features = self.feature_extractor(input_tensor)
            features = features.view(features.size(0), -1).cpu().numpy()

        # SVM prediction
        probs = self.svm.predict_proba(features)[0]
        pred_idx = np.argmax(probs)

        return {
            "class": CLASSES[pred_idx],
            "confidence": probs[pred_idx] * 100,
            "all_probs": probs
        }
