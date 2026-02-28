import cv2
import os
import mediapipe as mp

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=True,
    min_detection_confidence=0.5
)

input_path = "data/raw"
output_path = "data/processed"

os.makedirs(output_path, exist_ok=True)

for label in os.listdir(input_path):
    label_input = os.path.join(input_path, label)
    label_output = os.path.join(output_path, label)

    os.makedirs(label_output, exist_ok=True)

    for img_name in os.listdir(label_input)[:20]:
        img_path = os.path.join(label_input, img_name)
        image = cv2.imread(img_path)

        if image is None:
            continue

        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # detect hand
        results = hands.process(image_rgb)

        if results.multi_hand_landmarks:
            h, w, _ = image.shape
            hand = results.multi_hand_landmarks[0]

            x_min = min([lm.x for lm in hand.landmark])
            y_min = min([lm.y for lm in hand.landmark])
            x_max = max([lm.x for lm in hand.landmark])
            y_max = max([lm.y for lm in hand.landmark])

            x_min = int(x_min * w)
            y_min = int(y_min * h)
            x_max = int(x_max * w)
            y_max = int(y_max * h)

            padding = 20
            x_min = max(0, x_min - padding)
            y_min = max(0, y_min - padding)
            x_max = min(w, x_max + padding)
            y_max = min(h, y_max + padding)

            cropped = image[y_min:y_max, x_min:x_max]

            if cropped is not None and cropped.size > 0:
                cropped = cv2.resize(cropped, (64, 64))
                save_path = os.path.join(label_output, img_name)
                cv2.imwrite(save_path, cropped)

print("Hand cropping completed.")