import streamlit as st
import torch
import numpy as np
from PIL import Image
import cv2

from model_loader import load_model, CLASSES
from preprocess import preprocess_image
from gradcam import GradCAM

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Breast Cancer Prediction System",
    layout="centered"
)

st.title("🩺 Breast Cancer Prediction using CNN")
st.write("Upload a mammogram image to predict the class and visualize Grad-CAM.")

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def get_model():
    return load_model()

model = get_model()
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Grad-CAM setup
target_layer = model.layer4[-1]
gradcam = GradCAM(model, target_layer)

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

    # ---------------- PREDICTION ----------------
    with torch.no_grad():
        outputs = model(input_tensor)
        probs = torch.softmax(outputs, dim=1)
        pred_idx = torch.argmax(probs, dim=1).item()

    pred_class = CLASSES[pred_idx]
    confidence = probs[0][pred_idx].item() * 100

    st.subheader("Prediction Result")
    st.markdown(
        f"""
        **Predicted Class:** `{pred_class}`  
        **Confidence:** `{confidence:.2f}%`
        """
    )

    # ---------------- GRAD-CAM ----------------
    st.subheader("Grad-CAM Visualization")

    cam = gradcam.generate(input_tensor, pred_idx)

    # Convert original image for overlay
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
        caption="Grad-CAM Heatmap (Model Focus Areas)",
        use_column_width=True
    )

# ---------------- FOOTER ----------------
st.markdown("---")
st.caption("Developed for academic & research purposes using PyTorch and Streamlit.")
