import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical # pyright: ignore[reportMissingImports]

# ===== SETTINGS =====
DATASET_PATH = "data/raw"
IMG_SIZE = 64

images = []
labels = []
label_map = {}

current_label = 0

print("[INFO] Reading images...")

# Step 1: Read folders (A, B, C...)
for folder in sorted(os.listdir(DATASET_PATH)):
    folder_path = os.path.join(DATASET_PATH, folder)

    if not os.path.isdir(folder_path):
        continue

    label_map[current_label] = folder
    print(f"[INFO] Processing class: {folder}")

    # Step 2: Read images inside each folder
    for img_name in os.listdir(folder_path):
        img_path = os.path.join(folder_path, img_name)

        try:
            img = cv2.imread(img_path)
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            img = img / 255.0

            images.append(img)
            labels.append(current_label)
        except:
            pass

    current_label += 1

# Convert to numpy arrays
images = np.array(images)
labels = np.array(labels)

print("[INFO] Images shape:", images.shape)
print("[INFO] Labels shape:", labels.shape)

# Step 3: One-hot encode labels
labels = to_categorical(labels)

# Step 4: Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    images, labels, test_size=0.2, random_state=42
)

print("[INFO] Training data:", X_train.shape)
print("[INFO] Testing data:", X_test.shape)

# ===== SAVE PROCESSED DATA =====
os.makedirs("data/processed", exist_ok=True)

np.save("data/processed/label_map.npy", label_map)
np.save("data/processed/images.npy", np.array(images))
np.save("data/processed/labels.npy", np.array(labels))

print("✅ Preprocessing complete")
print("✅ Saved:")
print(" - data/processed/label_map.npy")
print(" - data/processed/images.npy")
print(" - data/processed/labels.npy")

