import cv2
import os

# ===== SETTINGS =====
LABEL = "A"          # Change this to A, B, C, D, E
DATASET_PATH = "data/raw"
TOTAL_IMAGES = 500   # Images per class
IMG_SIZE = 300       # Image size

# Create folder if not exists
save_path = os.path.join(DATASET_PATH, LABEL)
os.makedirs(save_path, exist_ok=True)

cap = cv2.VideoCapture(0)
count = 0

print(f"[INFO] Collecting images for label: {LABEL}")
print("[INFO] Press 's' to save image")
print("[INFO] Press 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    resized = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))

    cv2.putText(
        resized,
        f"Label: {LABEL} | Count: {count}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.imshow("Dataset Collection", resized)

    key = cv2.waitKey(1)

    if key == ord('s'):
        img_name = f"{LABEL}_{count}.jpg"
        cv2.imwrite(os.path.join(save_path, img_name), resized)
        count += 1
        print(f"[SAVED] {img_name}")

    if key == ord('q') or count >= TOTAL_IMAGES:
        break

cap.release()
cv2.destroyAllWindows()
print("[DONE] Dataset collection completed")
