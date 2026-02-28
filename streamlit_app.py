import streamlit as st
import numpy as np
import cv2
import mediapipe as mp
from tensorflow.keras.models import load_model

# -------------------------
# PAGE CONFIG
# -------------------------
st.set_page_config(
    page_title="Sign Language AI",
    page_icon="🖐",
    layout="centered"
)

# -------------------------
# CUSTOM CSS
# -------------------------
st.markdown("""
    <style>
    .main {
        background-color: #0e1117;
        color: white;
    }
    .stButton>button {
        background-color: #00c6ff;
        color: black;
        border-radius: 10px;
        height: 3em;
        width: 100%;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)

st.title("🖐 Sign Language Recognition AI")
st.markdown("Real-time Hand Sign Detection using Deep Learning")

# -------------------------
# LOAD MODEL
# -------------------------
model = load_model("models/sign_language_model.h5")
label_map = np.load("data/processed/label_map.npy", allow_pickle=True).item()
rev_label_map = {v: k for k, v in label_map.items()}

# -------------------------
# MEDIAPIPE SETUP
# -------------------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.6
)

run = st.checkbox("Start Camera")
frame_window = st.image([])

camera = cv2.VideoCapture(0)

while run:
    ret, frame = camera.read()
    if not ret:
        st.error("Camera not accessible")
        break

    frame = cv2.flip(frame, 1)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(frame_rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:

            h, w, _ = frame.shape
            x_list = []
            y_list = []

            for lm in hand_landmarks.landmark:
                x_list.append(int(lm.x * w))
                y_list.append(int(lm.y * h))

            xmin, xmax = min(x_list), max(x_list)
            ymin, ymax = min(y_list), max(y_list)

            xmin = max(0, xmin - 20)
            ymin = max(0, ymin - 20)
            xmax = min(w, xmax + 20)
            ymax = min(h, ymax + 20)

            cropped = frame[ymin:ymax, xmin:xmax]

            if cropped.size != 0:
                img = cv2.resize(cropped, (64, 64))
                img = img / 255.0
                img = np.reshape(img, (1, 64, 64, 3))

                prediction = model.predict(img, verbose=0)
                class_index = np.argmax(prediction)
                confidence = np.max(prediction)

                if confidence > 0.60:
                    label = rev_label_map[class_index]
                else:
                    label = "Adjust Hand"

                cv2.putText(frame,
                            f"{label} ({round(confidence*100,1)}%)",
                            (xmin, ymin - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.9,
                            (0, 255, 0),
                            2)

                st.progress(float(confidence))

    frame_window.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

camera.release()

st.markdown("---")
st.markdown("Built with ❤️ using TensorFlow, MediaPipe & Streamlit")