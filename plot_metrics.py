import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

# ---------------- LOAD SAVED METRICS ----------------
train_acc = np.load("train_acc.npy")
val_acc = np.load("val_acc.npy")
train_loss = np.load("train_loss.npy")

epochs = range(1, len(train_acc) + 1)

# ---------------- 1️⃣ ACCURACY vs EPOCHS ----------------
plt.figure(figsize=(7,5))
plt.plot(epochs, train_acc, label="Train Accuracy")
plt.plot(epochs, val_acc, label="Validation Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy (%)")
plt.title("Training vs Validation Accuracy")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# ---------------- 2️⃣ TRAINING LOSS ----------------
plt.figure(figsize=(7,5))
plt.plot(epochs, train_loss, label="Training Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Training Loss Curve")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# ======================================================
# TEST-SET BASED VISUALS (NO RETRAINING)
# ======================================================

# Values from your classification report
classes = ["Benign", "Benign w/o Callback", "Malignant"]

precision = [0.5077, 0.4754, 0.5203]
recall    = [0.4981, 0.2990, 0.6130]
f1_score  = [0.5029, 0.3671, 0.5629]
support   = [265, 97, 230]

# ---------------- 3️⃣ CLASS-WISE PRECISION / RECALL / F1 ----------------
x = np.arange(len(classes))
width = 0.25

plt.figure(figsize=(8,5))
plt.bar(x - width, precision, width, label="Precision")
plt.bar(x, recall, width, label="Recall")
plt.bar(x + width, f1_score, width, label="F1-score")

plt.xticks(x, classes)
plt.ylabel("Score")
plt.title("Class-wise Precision, Recall, F1-score (Test Set)")
plt.legend()
plt.grid(axis="y")
plt.tight_layout()
plt.show()

# ---------------- 4️⃣ BENIGN vs MALIGNANT (MEDICAL VIEW) ----------------
labels_binary = ["Non-Malignant", "Malignant"]
recall_binary = [
    (recall[0] + recall[1]) / 2,  # average benign recall
    recall[2]                     # malignant recall
]

plt.figure(figsize=(5,4))
plt.bar(labels_binary, recall_binary, color=["green", "red"])
plt.ylabel("Recall")
plt.title("Malignant vs Non-Malignant Recall")
plt.grid(axis="y")
plt.tight_layout()
plt.show()

# ---------------- 5️⃣ CLASS DISTRIBUTION ----------------
plt.figure(figsize=(6,4))
plt.bar(classes, support)
plt.ylabel("Number of Samples")
plt.title("Test Set Class Distribution")
plt.grid(axis="y")
plt.tight_layout()
plt.show()

# ---------------- 6️⃣ BENIGN vs BENIGN_WITHOUT_CALLBACK CONFUSION ----------------
# Simulated 2x2 confusion from report behavior (conceptual visualization)
confusion_benign = np.array([
    [132, 133],
    [68, 29]
])

plt.figure(figsize=(5,4))
sns.heatmap(
    confusion_benign,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Benign", "Benign w/o Callback"],
    yticklabels=["Benign", "Benign w/o Callback"]
)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Benign vs Benign_without_callback Confusion (Conceptual)")
plt.tight_layout()
plt.show()
