"""
Sign Language Recognition — Streamlit App
"""

import streamlit as st
import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
import threading, os, pyttsx3, time

st.set_page_config(page_title="Sign Language Translator", layout="wide")

os.makedirs("data/stream", exist_ok=True)
FRAME_PATH  = "data/stream/frame.jpg"
FRAME_TMP   = "data/stream/frame.tmp.jpg"
LETTER_PATH = "data/stream/pred.txt"

def write_letter(letter, conf):
    try:
        with open(LETTER_PATH, "w") as f:
            f.write(f"{letter},{conf:.4f}")
    except: pass

def read_letter():
    try:
        parts = open(LETTER_PATH).read().strip().split(",")
        return parts[0], float(parts[1])
    except: return "", 0.0

for k, v in {"word":[],"sentence":[],"history":[]}.items():
    if k not in st.session_state:
        st.session_state[k] = v

@st.cache_resource
def load_assets():
    mdl  = tf.keras.models.load_model("models/sign_language_model.h5")
    lmap = np.load("data/processed/label_map.npy", allow_pickle=True).item()
    rev  = {v: k for k, v in lmap.items()}
    mdl.predict(np.zeros((1,63), dtype=np.float32), verbose=0)
    return mdl, rev

model, rev_label_map = load_assets()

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

def speak(text):
    def _go():
        try:
            e = pyttsx3.init()
            e.setProperty("rate", 150)
            e.say(text); e.runAndWait()
        except: pass
    threading.Thread(target=_go, daemon=True).start()

# ── Global thread-safe state ──────────────────────────────────────────────────
_lock      = threading.Lock()
_landmarks = [None]
_letter    = [""]
_conf      = [0.0]

# ── Use Event to make sure threads start only ONCE across all reruns ──────────
_started = threading.Event()

def camera_loop():
    mp_h  = mp.solutions.hands
    mp_d  = mp.solutions.drawing_utils
    hands = mp_h.Hands(static_image_mode=False, max_num_hands=1,
                       min_detection_confidence=0.5, min_tracking_confidence=0.4)
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    while True:
        ret, frame = cap.read()
        if not ret: continue

        frame   = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        results = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        if results.multi_hand_landmarks:
            hl = results.multi_hand_landmarks[0]
            with _lock:
                _landmarks[0] = extract_landmarks(hl)

            mp_d.draw_landmarks(frame, hl, mp_h.HAND_CONNECTIONS,
                mp_d.DrawingSpec(color=(0,255,80),    thickness=2, circle_radius=4),
                mp_d.DrawingSpec(color=(255,255,255), thickness=2))

            xs=[p.x for p in hl.landmark]; ys=[p.y for p in hl.landmark]
            x1=max(int(min(xs)*w)-25,0); x2=min(int(max(xs)*w)+25,w)
            y1=max(int(min(ys)*h)-25,0); y2=min(int(max(ys)*h)+25,h)

            with _lock:
                lt, cf = _letter[0], _conf[0]

            col=(0,230,80) if cf>0.80 else (0,165,255)
            cv2.rectangle(frame,(x1,y1),(x2,y2),col,2)
            if lt:
                cv2.putText(frame,lt,(x1,max(y1-15,30)),
                            cv2.FONT_HERSHEY_SIMPLEX,2.5,col,4,cv2.LINE_AA)
            bw=int(cf*(w-20))
            cv2.rectangle(frame,(10,h-35),(w-10,h-8),(40,40,40),-1)
            cv2.rectangle(frame,(10,h-35),(10+bw,h-8),col,-1)
            cv2.putText(frame,f"{lt}  {cf*100:.0f}%",(15,h-13),
                        cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),1,cv2.LINE_AA)
        else:
            with _lock:
                _landmarks[0]=None; _letter[0]=""; _conf[0]=0.0
            write_letter("",0.0)
            cv2.putText(frame,"Show your hand...",(10,45),
                        cv2.FONT_HERSHEY_SIMPLEX,1.0,(0,0,200),2,cv2.LINE_AA)

        word_str="".join(st.session_state.get("word",[]))
        if word_str:
            cv2.putText(frame,f"Word: {word_str}",(10,35),
                        cv2.FONT_HERSHEY_SIMPLEX,0.9,(0,220,255),2,cv2.LINE_AA)

        cv2.imwrite(FRAME_TMP, frame, [cv2.IMWRITE_JPEG_QUALITY,85])
        os.replace(FRAME_TMP, FRAME_PATH)

def predict_loop():
    while True:
        with _lock:
            feat = _landmarks[0]
        if feat is not None:
            probs = model.predict(np.expand_dims(feat,0), verbose=0)[0]
            idx   = int(np.argmax(probs))
            cf    = float(probs[idx])
            lt    = rev_label_map.get(idx,"?")
            with _lock:
                _letter[0]=lt; _conf[0]=cf
            write_letter(lt, cf)
        else:
            time.sleep(0.01)

# ── Start threads only once using threading.Event ─────────────────────────────
if not _started.is_set():
    _started.set()
    threading.Thread(target=camera_loop,  daemon=True).start()
    threading.Thread(target=predict_loop, daemon=True).start()

# ── Fragments ─────────────────────────────────────────────────────────────────
@st.fragment(run_every=0.033)
def camera_fragment():
    if os.path.exists(FRAME_PATH):
        frame = cv2.imread(FRAME_PATH)
        if frame is not None:
            st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                     channels="RGB", use_container_width=True)
        else:
            st.info("📷 Camera starting...")
    else:
        st.info("📷 Camera starting...")

@st.fragment(run_every=0.15)
def prediction_fragment():
    letter, conf_val = read_letter()
    p1,p2 = st.columns([1,2])
    with p1:
        st.markdown(
            f"<div style='font-size:88px;font-weight:900;text-align:center;"
            f"color:#00e676;line-height:1.1'>{letter if letter else '—'}</div>",
            unsafe_allow_html=True)
    with p2:
        st.metric("Confidence", f"{conf_val*100:.1f}%")
        st.progress(min(conf_val,1.0))

# ── UI ────────────────────────────────────────────────────────────────────────
st.title("🖐 Sign Language Recognition")
col_cam, col_panel = st.columns([3,2])

with col_cam:
    st.subheader("📷 Live Camera  (mirrored)")
    camera_fragment()

with col_panel:
    st.subheader("🔍 Detected Sign")
    prediction_fragment()
    st.divider()

    st.subheader("🔤 Word Builder")
    word_str="".join(st.session_state.word)
    st.markdown(
        f"<div style='font-size:38px;font-weight:800;letter-spacing:8px;"
        f"color:#00bcd4;text-align:center;padding:12px;"
        f"border:2px solid #00bcd4;border-radius:10px;min-height:65px'>"
        f"{word_str if word_str else '…'}</div>", unsafe_allow_html=True)
    st.caption("Sign dikhao → **Add Letter** dabao → word banta jaayega ✅")

    if st.button("⏎  Add Letter", use_container_width=True, type="primary"):
        ltr,_ = read_letter()
        if ltr: st.session_state.word.append(ltr); st.rerun()
        else: st.warning("Pehle haath dikhaao!")

    c1,c2,c3 = st.columns(3)
    with c1:
        if st.button("⌫ Back", use_container_width=True):
            if st.session_state.word: st.session_state.word.pop(); st.rerun()
    with c2:
        if st.button("␣ Space", use_container_width=True):
            w="".join(st.session_state.word).strip()
            if w: st.session_state.sentence.append(w); st.session_state.word=[]; st.rerun()
    with c3:
        if st.button("🗑 Clear", use_container_width=True):
            st.session_state.word=[]; st.rerun()

    if st.button("✔ Save Word → Sentence", use_container_width=True):
        w="".join(st.session_state.word).strip()
        if w: st.session_state.sentence.append(w); st.session_state.word=[]; st.rerun()
        else: st.warning("Word empty hai!")

    st.divider()
    st.subheader("📝 Sentence")
    sentence_str=" ".join(st.session_state.sentence)
    st.markdown(
        f"<div style='font-size:22px;color:#fff;padding:12px;"
        f"background:#1a1a2e;border-radius:10px;min-height:55px'>"
        f"{sentence_str if sentence_str else '…'}</div>", unsafe_allow_html=True)

    sc1,sc2=st.columns(2)
    with sc1:
        if st.button("⌫ Remove Word", use_container_width=True):
            if st.session_state.sentence: st.session_state.sentence.pop(); st.rerun()
    with sc2:
        if st.button("🗑 Clear All", use_container_width=True):
            st.session_state.sentence=[]; st.session_state.word=[]; st.rerun()

    st.divider()
    st.subheader("🔊 Speech")
    sp1,sp2=st.columns(2)
    with sp1:
        if st.button("▶ Speak Sentence", use_container_width=True):
            if sentence_str.strip(): speak(sentence_str.strip()); st.success("Speaking!")
            else: st.warning("Sentence empty hai!")
    with sp2:
        if st.button("▶ Speak Letter", use_container_width=True):
            ltr,_=read_letter()
            if ltr: speak(ltr)
            else: st.warning("Koi letter nahi!")

    st.divider()
    if st.button("💾 Save to History", use_container_width=True):
        txt=sentence_str.strip()
        if txt:
            st.session_state.history.append({"time":time.strftime("%H:%M:%S"),"text":txt})
            st.session_state.sentence=[]; st.session_state.word=[]; st.rerun()
        else: st.warning("Kuch nahi hai save karne ke liye!")

st.divider()
st.subheader("📜 History Log")
if st.session_state.history:
    for i,e in enumerate(reversed(st.session_state.history),1):
        st.markdown(f"**{i}.** `{e['time']}` — {e['text']}")
    if st.button("🗑 Clear History"):
        st.session_state.history=[]; st.rerun()
else:
    st.info("Abhi koi history nahi. Sentence banao aur save karo!")