"""
Sign Language Recognition — Pure OpenCV App
============================================
Run: python app.py

Controls:
  ENTER      → Add current letter to word
  SPACE      → Save word to sentence
  BACKSPACE  → Delete last letter
  S          → Speak sentence
  C          → Clear word
  H          → Save to history
  Q / ESC    → Quit
"""

import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
import threading
import pyttsx3
import time

# ── Load model ────────────────────────────────────────────────────────────────
print("Loading model...")
model    = tf.keras.models.load_model("models/sign_language_model.h5")
lmap     = np.load("data/processed/label_map.npy", allow_pickle=True).item()
rev_lmap = {v: k for k, v in lmap.items()}
model.predict(np.zeros((1,63), dtype=np.float32), verbose=0)
print("Model loaded! Starting camera...")

# ── MediaPipe ─────────────────────────────────────────────────────────────────
mp_h  = mp.solutions.hands
mp_d  = mp.solutions.drawing_utils
hands = mp_h.Hands(static_image_mode=False, max_num_hands=1,
                   min_detection_confidence=0.5, min_tracking_confidence=0.4)

# ── TTS ───────────────────────────────────────────────────────────────────────
def speak(text):
    def _go():
        try:
            e = pyttsx3.init()
            e.setProperty("rate", 150)
            e.say(text)
            e.runAndWait()
        except: pass
    threading.Thread(target=_go, daemon=True).start()

# ── Feature extractor ─────────────────────────────────────────────────────────
def extract_landmarks(hl):
    lm = hl.landmark
    bx,by,bz = lm[0].x,lm[0].y,lm[0].z
    coords = []
    for p in lm:
        coords.extend([p.x-bx, p.y-by, p.z-bz])
    arr  = np.array(coords, dtype=np.float32)
    dist = np.linalg.norm(arr[27:30])
    if dist > 0: arr /= dist
    return arr

# ── Draw right panel ──────────────────────────────────────────────────────────
def draw_panel(panel, letter, conf, word, sentence, history, msg):
    H, W = panel.shape[:2]
    panel[:] = (15, 15, 25)

    def txt(text, x, y, scale=0.6, color=(255,255,255), thick=1):
        cv2.putText(panel, str(text), (x,y),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)

    def section_title(text, y):
        cv2.rectangle(panel, (0, y-22), (W, y+5), (30,30,50), -1)
        txt(text, 12, y, 0.6, (0,210,255), 2)

    def divider(y):
        cv2.line(panel,(0,y),(W,y),(50,50,70),1)

    # ── TITLE ─────────────────────────────────────────────────────────────────
    cv2.rectangle(panel,(0,0),(W,45),(20,20,40),-1)
    txt("Sign Language Recognition", 10, 30, 0.65, (0,220,255), 2)
    divider(45)

    # ── DETECTED SIGN ─────────────────────────────────────────────────────────
    section_title("  Detected Sign", 70)
    col = (0,230,80) if conf > 0.80 else (0,165,255) if conf > 0 else (100,100,100)
    cv2.putText(panel, letter if letter else "-", (W//2-40, 145),
                cv2.FONT_HERSHEY_SIMPLEX, 4.0, col, 8, cv2.LINE_AA)
    txt(f"Confidence: {conf*100:.1f}%", 12, 168, 0.55, (180,180,180))
    bw = int(conf*(W-24))
    cv2.rectangle(panel,(12,175),(W-12,192),(40,40,60),-1)
    cv2.rectangle(panel,(12,175),(12+bw,192),col,-1)
    divider(200)

    # ── CURRENT WORD ──────────────────────────────────────────────────────────
    section_title("  Current Word", 225)
    cv2.rectangle(panel,(12,233),(W-12,263),(25,25,45),-1)
    cv2.rectangle(panel,(12,233),(W-12,263),(0,180,200),1)
    txt(word if word else "...", 18, 256, 0.8, (0,220,255), 2)
    divider(270)

    # ── SENTENCE ──────────────────────────────────────────────────────────────
    section_title("  Sentence", 295)
    cv2.rectangle(panel,(12,303),(W-12,348),(25,25,45),-1)
    cv2.rectangle(panel,(12,303),(W-12,348),(80,80,120),1)
    words = sentence.split()
    line1 = " ".join(words[:5])
    line2 = " ".join(words[5:10]) if len(words)>5 else ""
    txt(line1 if line1 else "...", 18, 322, 0.58, (220,220,220))
    if line2: txt(line2, 18, 342, 0.58, (220,220,220))
    divider(355)

    # ── CONTROLS ──────────────────────────────────────────────────────────────
    section_title("  Controls", 380)

    controls = [
        ("ENTER",     "Add letter to word",     (0,220,100)),
        ("SPACE",     "Save word to sentence",  (0,220,100)),
        ("BACKSPACE", "Delete last letter",      (255,180,0)),
        ("S",         "Speak the sentence",      (100,180,255)),
        ("C",         "Clear current word",      (255,180,0)),
        ("H",         "Save sentence to history",(100,180,255)),
        ("Q / ESC",   "Quit the app",            (200,80,80)),
    ]

    for i, (key, desc, kcol) in enumerate(controls):
        y  = 405 + i * 30
        bx1, by1, bx2, by2 = 12, y-16, 105, y+6
        # Key badge
        cv2.rectangle(panel,(bx1,by1),(bx2,by2),(35,35,55),-1)
        cv2.rectangle(panel,(bx1,by1),(bx2,by2),kcol,1)
        kw = len(key)*7
        kx = bx1 + (bx2-bx1-kw)//2
        txt(key, kx, y, 0.46, kcol, 1)
        # Description
        txt(desc, 112, y, 0.48, (210,210,210), 1)

    divider(620)

    # ── HISTORY ───────────────────────────────────────────────────────────────
    section_title("  History", 645)
    if history:
        for i, h in enumerate(reversed(history[-3:])):
            y = 665 + i*24
            short = h[:32]+"..." if len(h)>32 else h
            txt(f"{i+1}. {short}", 14, y, 0.45, (160,160,200))
    else:
        txt("No history yet", 14, 665, 0.48, (100,100,120))

    # ── MESSAGE BAR ───────────────────────────────────────────────────────────
    if msg:
        cv2.rectangle(panel,(0,H-38),(W,H),(0,100,50),-1)
        cv2.line(panel,(0,H-38),(W,H-38),(0,180,90),1)
        txt(f"  {msg}", 8, H-14, 0.58, (255,255,255), 1)


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    word     = []
    sentence = []
    history  = []
    msg      = ""
    msg_time = 0

    letter  = ""
    conf    = 0.0
    frame_n = 0

    PANEL_W = 420
    cv2.namedWindow("Sign Language Recognition", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Sign Language Recognition", 640+PANEL_W, 720)

    while True:
        ret, frame = cap.read()
        if not ret: continue

        frame_n += 1
        frame    = cv2.flip(frame, 1)
        h, w, _  = frame.shape

        results = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        if results.multi_hand_landmarks:
            hl = results.multi_hand_landmarks[0]

            mp_d.draw_landmarks(frame, hl, mp_h.HAND_CONNECTIONS,
                mp_d.DrawingSpec(color=(0,255,80),    thickness=2, circle_radius=4),
                mp_d.DrawingSpec(color=(255,255,255), thickness=2))

            xs=[p.x for p in hl.landmark]; ys=[p.y for p in hl.landmark]
            x1=max(int(min(xs)*w)-25,0); x2=min(int(max(xs)*w)+25,w)
            y1=max(int(min(ys)*h)-25,0); y2=min(int(max(ys)*h)+25,h)

            if frame_n % 4 == 0:
                feat  = np.expand_dims(extract_landmarks(hl), 0)
                probs = model.predict(feat, verbose=0)[0]
                idx   = int(np.argmax(probs))
                conf  = float(probs[idx])
                letter= rev_lmap.get(idx,"?")

            col=(0,230,80) if conf>0.80 else (0,165,255)
            cv2.rectangle(frame,(x1,y1),(x2,y2),col,2)
            cv2.putText(frame,letter,(x1,max(y1-15,35)),
                        cv2.FONT_HERSHEY_SIMPLEX,2.5,col,4,cv2.LINE_AA)
            bw=int(conf*(w-20))
            cv2.rectangle(frame,(10,h-35),(w-10,h-8),(40,40,40),-1)
            cv2.rectangle(frame,(10,h-35),(10+bw,h-8),col,-1)
            cv2.putText(frame,f"{letter}  {conf*100:.0f}%",(15,h-13),
                        cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),1,cv2.LINE_AA)
        else:
            letter=""; conf=0.0
            cv2.putText(frame,"Show your hand...",(10,45),
                        cv2.FONT_HERSHEY_SIMPLEX,1.0,(0,0,200),2,cv2.LINE_AA)

        # Word on camera top
        word_str = "".join(word)
        cv2.rectangle(frame,(0,0),(w,42),(0,0,0,120),-1)
        cv2.putText(frame,f"Word: {word_str}",(10,30),
                    cv2.FONT_HERSHEY_SIMPLEX,0.9,(0,220,255),2,cv2.LINE_AA)

        # Build right panel (same height as frame = 480, but we extend to 720)
        panel = np.zeros((720, PANEL_W, 3), dtype=np.uint8)
        sent_str = " ".join(sentence)
        if time.time()-msg_time > 2.5: msg=""
        draw_panel(panel, letter, conf, word_str, sent_str, history, msg)

        # Pad camera frame to 720 height
        cam_padded = np.zeros((720, w, 3), dtype=np.uint8)
        cam_padded[:h, :w] = frame
        # Info bar below camera
        cam_padded[h:h+50, :] = (15,15,25)
        cv2.putText(cam_padded, f"Sentence: {sent_str[:55]}", (10, h+30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200,200,200), 1, cv2.LINE_AA)

        combined = np.hstack([cam_padded, panel])
        cv2.imshow("Sign Language Recognition", combined)

        key = cv2.waitKey(1) & 0xFF

        if key in [27, ord('q')]:
            break
        elif key == 13:              # ENTER
            if letter:
                word.append(letter)
                msg=f"Added: '{letter}'  →  Word: {''.join(word)}"
                msg_time=time.time()
        elif key == 32:              # SPACE
            if word:
                w_str="".join(word)
                sentence.append(w_str)
                msg=f"Word '{w_str}' saved to sentence!"
                msg_time=time.time()
                word=[]
        elif key == 8:               # BACKSPACE
            if word:
                removed=word.pop()
                msg=f"Removed: '{removed}'"
                msg_time=time.time()
        elif key == ord('s'):        # SPEAK
            full=" ".join(sentence)
            if full:
                speak(full)
                msg="Speaking sentence..."
                msg_time=time.time()
            else:
                msg="Nothing to speak yet!"
                msg_time=time.time()
        elif key == ord('c'):        # CLEAR
            word=[]
            msg="Word cleared!"
            msg_time=time.time()
        elif key == ord('h'):        # HISTORY
            full=" ".join(sentence)
            if full:
                history.append(full)
                sentence=[]; word=[]
                msg="Saved to history!"
                msg_time=time.time()
            else:
                msg="Nothing to save!"
                msg_time=time.time()

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()