import sys
import os
import streamlit as st
import torch
import joblib
import numpy as np
from PIL import Image
import cv2

# ---------------- PATH SETUP ----------------
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(BASE_DIR)
sys.path.append(os.path.join(BASE_DIR, "hybrid_model"))

from preprocess import preprocess_image
from gradcam import GradCAM
from feature_extractor import load_feature_extractor

# ---------------- CONFIG ----------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CLASSES = ["benign", "benign_without_callback", "malignant"]

CNN_MODEL_PATH = "../models/best_model.pth"
SVM_MODEL_PATH = "../models/svm_model.pkl"

# ---------------- PAGE ----------------
st.set_page_config(
    page_title="Breast Cancer Prediction (Hybrid)",
    layout="centered"
)

st.title("🧠 Breast Cancer Prediction — Hybrid Model")
st.write("CNN + CBAM + SVM with Grad-CAM visualization")

# ---------------- LOAD MODELS ----------------
@st.cache_resource
def load_models():
    feature_extractor = load_feature_extractor(CNN_MODEL_PATH)
    svm = joblib.load(SVM_MODEL_PATH)
    cnn_for_gradcam = torch.load(
        os.path.join(BASE_DIR, "models", "best_model.pth"),
        map_location=DEVICE
    )
    return feature_extractor, svm

feature_extractor, svm = load_models()

# Load CNN again for Grad-CAM (baseline CNN)
from streamlit_app.model_loader import load_model
cnn_model = load_model("../models/best_model.pth")

target_layer = cnn_model.layer4[-1]
gradcam = GradCAM(cnn_model, target_layer)

# ---------------- IMAGE UPLOAD ----------------
uploaded_file = st.file_uploader(
    "Upload Mammogram Image",
    type=["jpg", "png", "jpeg"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file)

    st.subheader("Uploaded Image")
    st.image(image, use_column_width=True)

    # ---------------- PREPROCESS ----------------
    input_tensor = preprocess_image(image).to(DEVICE)

    # ---------------- HYBRID PREDICTION ----------------
    with torch.no_grad():
        features = feature_extractor(input_tensor)
        features = features.view(features.size(0), -1).cpu().numpy()

    probs = svm.predict_proba(features)[0]
    pred_idx = probs.argmax()

    pred_class = CLASSES[pred_idx]
    confidence = probs[pred_idx] * 100

    st.subheader("Hybrid Prediction Result")
    st.markdown(
        f"""
        **Predicted Class:** `{pred_class}`  
        **Confidence:** `{confidence:.2f}%`
        """
    )

    # ---------------- GRAD-CAM ----------------
    st.subheader("Grad-CAM Visualization (CNN Focus)")

    cam = gradcam.generate(input_tensor, pred_idx)

    img_np = np.array(image.resize((224, 224)))
    if img_np.ndim == 2:
        img_np = cv2.cvtColor(img_np, cv2.COLOR_GRAY2RGB)

    heatmap = cv2.applyColorMap(
        np.uint8(255 * cam),
        cv2.COLORMAP_JET
    )

    overlay = cv2.addWeighted(
        img_np, 0.6,
        heatmap, 0.4,
        0
    )

    st.image(
        overlay,
        caption="Grad-CAM Heatmap (CNN Focus Regions)",
        use_column_width=True
    )

# ---------------- FOOTER ----------------
st.markdown("---")
st.caption("Hybrid Model: ResNet18 + CBAM + SVM | Research & Academic Use")
