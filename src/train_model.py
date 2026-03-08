"""
train_model.py  —  Sign Language Recognition
=============================================
Extracts MediaPipe hand landmarks from every image in data/raw/<LABEL>/
and trains a dense neural network.

Why landmarks instead of raw images?
  • Position/lighting invariant  →  generalises to live webcam perfectly
  • 63 numbers per sample (21 landmarks × xyz)  →  trains in minutes
  • Easily reaches 97-99 % accuracy on A-Z

Run:
    python train_model.py

Outputs:
    models/sign_language_model.h5
    data/processed/label_map.npy
    data/processed/landmarks.npy
    data/processed/labels.npy
"""

import os, sys, time
import numpy as np
import cv2
import mediapipe as mp
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from keras import layers, models, callbacks

# ── Config ────────────────────────────────────────────────────────────────────
DATA_DIR        = "data/raw"          # data/raw/A/, data/raw/B/, …
PROCESSED_DIR   = "data/processed"
MODEL_PATH      = "models/sign_language_model.h5"
IMG_EXTS        = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
EPOCHS          = 50
BATCH_SIZE      = 64
LEARNING_RATE   = 1e-3

os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs("models",       exist_ok=True)

# ── MediaPipe setup ───────────────────────────────────────────────────────────
mp_hands = mp.solutions.hands
hands    = mp_hands.Hands(
    static_image_mode=True,        # True for offline images
    max_num_hands=1,
    min_detection_confidence=0.5,
)

# ── Feature extractor ─────────────────────────────────────────────────────────
def extract_landmarks(img_bgr):
    """
    Returns normalised 63-dim landmark vector or None if no hand found.
    Normalisation: subtract wrist, divide by wrist→middle-MCP distance.
    """
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    result  = hands.process(img_rgb)
    if not result.multi_hand_landmarks:
        return None
    lm      = result.multi_hand_landmarks[0].landmark
    base_x, base_y, base_z = lm[0].x, lm[0].y, lm[0].z
    coords  = []
    for p in lm:
        coords.extend([p.x - base_x, p.y - base_y, p.z - base_z])
    arr  = np.array(coords, dtype=np.float32)
    dist = np.linalg.norm(arr[9*3:9*3+3])   # landmark 9 = middle-finger MCP
    if dist > 0:
        arr /= dist
    return arr

# ── Step 1: Extract landmarks from all images ─────────────────────────────────
landmark_cache = os.path.join(PROCESSED_DIR, "landmarks.npy")
labels_cache   = os.path.join(PROCESSED_DIR, "labels.npy")

if os.path.exists(landmark_cache) and os.path.exists(labels_cache):
    print("✅  Cached landmarks found — loading …")
    X_raw = np.load(landmark_cache)
    y_raw = np.load(labels_cache, allow_pickle=True)
else:
    classes = sorted([
        d for d in os.listdir(DATA_DIR)
        if os.path.isdir(os.path.join(DATA_DIR, d))
    ])
    print(f"📂  Found {len(classes)} classes: {classes}\n")

    X_raw, y_raw = [], []
    total_skipped = 0

    for cls in classes:
        cls_dir = os.path.join(DATA_DIR, cls)
        files   = [f for f in os.listdir(cls_dir)
                   if os.path.splitext(f)[1].lower() in IMG_EXTS]
        ok = 0
        for fname in files:
            img = cv2.imread(os.path.join(cls_dir, fname))
            if img is None:
                continue
            feat = extract_landmarks(img)
            if feat is None:
                total_skipped += 1
                continue
            X_raw.append(feat)
            y_raw.append(cls)
            ok += 1
        print(f"  {cls}: {ok}/{len(files)} images extracted")

    print(f"\n⚠️   Skipped {total_skipped} images (no hand detected)")
    X_raw = np.array(X_raw, dtype=np.float32)
    y_raw = np.array(y_raw)
    np.save(landmark_cache, X_raw)
    np.save(labels_cache,   y_raw)
    print(f"💾  Saved landmarks to {PROCESSED_DIR}/\n")

# ── Step 2: Encode labels ─────────────────────────────────────────────────────
le        = LabelEncoder()
y_enc     = le.fit_transform(y_raw)
label_map = {cls: idx for idx, cls in enumerate(le.classes_)}
np.save(os.path.join(PROCESSED_DIR, "label_map.npy"), label_map)
print(f"🏷️   Classes ({len(le.classes_)}): {list(le.classes_)}")
print(f"📊  Total samples: {len(X_raw)}\n")

# ── Step 3: Train / val split ─────────────────────────────────────────────────
X_train, X_val, y_train, y_val = train_test_split(
    X_raw, y_enc, test_size=0.15, random_state=42, stratify=y_enc
)
print(f"🔀  Train: {len(X_train)}  |  Val: {len(X_val)}\n")

# ── Step 4: Build model ───────────────────────────────────────────────────────
NUM_CLASSES = len(le.classes_)

model = models.Sequential([
    layers.Input(shape=(63,)),

    layers.Dense(512, activation="relu"),
    layers.BatchNormalization(),
    layers.Dropout(0.4),

    layers.Dense(256, activation="relu"),
    layers.BatchNormalization(),
    layers.Dropout(0.3),

    layers.Dense(128, activation="relu"),
    layers.BatchNormalization(),
    layers.Dropout(0.2),

    layers.Dense(64, activation="relu"),
    layers.Dropout(0.1),

    layers.Dense(NUM_CLASSES, activation="softmax"),
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(LEARNING_RATE),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
model.summary()

# ── Step 5: Train ─────────────────────────────────────────────────────────────
cb_list = [
    callbacks.EarlyStopping(
        monitor="val_accuracy", patience=8,
        restore_best_weights=True, verbose=1
    ),
    callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.5,
        patience=4, min_lr=1e-6, verbose=1
    ),
    callbacks.ModelCheckpoint(
        MODEL_PATH, monitor="val_accuracy",
        save_best_only=True, verbose=1
    ),
]

print("\n🚀  Training started …\n")
t0 = time.time()
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=cb_list,
    verbose=1,
)
elapsed = time.time() - t0

# ── Step 6: Final eval ────────────────────────────────────────────────────────
_, val_acc = model.evaluate(X_val, y_val, verbose=0)
print(f"\n✅  Training done in {elapsed:.0f}s")
print(f"🎯  Final Val Accuracy: {val_acc*100:.2f}%")
print(f"💾  Model saved → {MODEL_PATH}")
