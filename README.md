# Breast Cancer Prediction System

A deep learning-based system for breast cancer classification using medical imaging data.

##Dataset link

CBIS-DDSM breast cancer dataset
Link : https://www.kaggle.com/datasets/awsaf49/cbis-ddsm-breast-cancer-image-dataset

## Project Structure

- **train.py** - Main training script for the deep learning model
- **evaluate.py** - Model evaluation script
- **plot_metrics.py** - Visualization of training metrics
- **visualize_predictions.py** - Prediction visualization tools
- **hybrid_model/** - Hybrid CNN-SVM model implementation
  - Feature extraction and SVM training
  - CBAM attention mechanism integration
- **streamlit_app/** - Interactive web application for model inference
- **streamlit_hybrid/** - Streamlit app for hybrid model
- **metadata/** - Dataset metadata and case descriptions
- **eda_images/** - Exploratory data analysis visualizations

## Features

- Deep learning model with CBAM attention mechanism
- Hybrid CNN-SVM approach for improved classification
- Grad-CAM visualization for model interpretability
- Interactive Streamlit web interfaces
- Comprehensive evaluation metrics and visualization

## Setup

1. Clone the repository
2. Install dependencies: `pip install -r requirements.txt`
3. Prepare your dataset in the `dataset_final/` directory
4. Run training: `python train.py`

## Model Architecture

The system implements:
- Custom CNN architecture with CBAM attention blocks
- Hybrid model combining CNN feature extraction with SVM classification
- Transfer learning capabilities

## Applications

- Binary classification: Benign vs Malignant
- Three-class classification: Benign, Benign without callback, Malignant
- Real-time prediction through web interface

## License

This project is for educational and research purposes.

