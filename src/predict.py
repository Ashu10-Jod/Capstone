import cv2
import numpy as np
import tensorflow as tf

model = tf.keras.models.load_model("models/sign_language_model.h5")

label_map = np.load(
    "data/processed/label_map.npy",
    allow_pickle=True
).item()

rev_label_map = {k: v for k, v in label_map.items()}

IMG_SIZE = 64
cap = cv2.VideoCapture(0)

print("[INFO] Starting real-time prediction...")
print("[INFO] Press ESC to exit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)

    img = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img, verbose=0)
    class_index = int(np.argmax(prediction))

    label = rev_label_map.get(class_index, "Unknown")
    confidence = float(np.max(prediction)) * 100

    cv2.putText(
        frame,
        f"Prediction: {label} ({confidence:.2f}%)",
        (10, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("Sign Language Recognition", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
