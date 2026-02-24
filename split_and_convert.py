import os
import pandas as pd
import cv2
from tqdm import tqdm
from sklearn.model_selection import train_test_split

BASE = os.getcwd()
DATASET = os.path.join(BASE, "dataset")
CSV_DIR = os.path.join(BASE, "metadata")
OUT = os.path.join(BASE, "dataset_final")

classes = ["benign", "benign_without_callback", "malignant"]

# create folders
for split in ["train", "val", "test"]:
    for c in classes:
        os.makedirs(os.path.join(OUT, split, c), exist_ok=True)

# load csvs
train_df = pd.concat([
    pd.read_csv(os.path.join(CSV_DIR, "calc_case_description_train_set.csv")),
    pd.read_csv(os.path.join(CSV_DIR, "mass_case_description_train_set.csv"))
])

test_df = pd.concat([
    pd.read_csv(os.path.join(CSV_DIR, "calc_case_description_test_set.csv")),
    pd.read_csv(os.path.join(CSV_DIR, "mass_case_description_test_set.csv"))
])

# class mapping
def map_class(row):
    p = str(row["pathology"]).upper()

    if p == "MALIGNANT":
        return "malignant"
    if p == "BENIGN":
        return "benign"
    if p == "BENIGN_WITHOUT_CALLBACK":
        return "benign_without_callback"
    return None

train_df["class"] = train_df.apply(map_class, axis=1)
test_df["class"] = test_df.apply(map_class, axis=1)

train_df = train_df.dropna(subset=["class"])
test_df = test_df.dropna(subset=["class"])

train_df, val_df = train_test_split(
    train_df,
    test_size=0.15,
    stratify=train_df["class"],
    random_state=42
)

# resolve JPG image
def resolve_jpg(csv_path):
    uid = csv_path.split("/")[-2]
    folder = os.path.join(DATASET, uid)

    if not os.path.exists(folder):
        return None

    for f in os.listdir(folder):
        if f.lower().endswith(".jpg"):
            return os.path.join(folder, f)
    return None

def process(df, split):
    print(f"\nProcessing {split}")
    written = 0

    for idx, row in tqdm(df.iterrows(), total=len(df)):
        img_path = resolve_jpg(row["image file path"])
        if img_path is None:
            continue

        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue

        img = cv2.resize(img, (224, 224))
        label = row["class"]

        out_name = f"{split}_{idx}.jpg"
        out_path = os.path.join(OUT, split, label, out_name)

        cv2.imwrite(out_path, img)
        written += 1

    print(f"{split} images written:", written)

process(train_df, "train")
process(val_df, "val")
process(test_df, "test")

print("\n✅ JPG DATASET PREPARATION COMPLETE")
