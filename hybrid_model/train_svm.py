import numpy as np
import joblib
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score

# ---------------- PATHS ----------------
FEATURE_FILE = "../models/svm_features.npy"
LABEL_FILE   = "../models/svm_labels.npy"
SAVE_MODEL   = "../models/svm_model.pkl"

# ---------------- LOAD DATA ----------------
X = np.load(FEATURE_FILE)
y = np.load(LABEL_FILE)

print("Features shape:", X.shape)
print("Labels shape  :", y.shape)

# ---------------- SVM PIPELINE ----------------
svm_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(
        kernel="rbf",
        C=10,
        gamma="scale",
        probability=True,
        class_weight="balanced",
        random_state=42
    ))
])

# ---------------- TRAIN ----------------
svm_pipeline.fit(X, y)

# ---------------- EVALUATE (ON SAME DATA FOR NOW) ----------------
y_pred = svm_pipeline.predict(X)

print("\nAccuracy:", accuracy_score(y, y_pred))
print("\nClassification Report:\n")
print(classification_report(y, y_pred))

# ---------------- SAVE MODEL ----------------
joblib.dump(svm_pipeline, SAVE_MODEL)
print(f"\n✅ SVM model saved at: {SAVE_MODEL}")
