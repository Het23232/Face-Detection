import streamlit as st
from deepface import DeepFace
from PIL import Image, ImageOps
import numpy as np
import pandas as pd
from datetime import datetime
import hashlib
import os
import tempfile
import threading
import time
import av
import cv2
from streamlit_webrtc import webrtc_streamer, RTCConfiguration

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="EmotionAI | Dashboard",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.set_option("client.showErrorDetails", False)

# ==========================================
# DETECTION SETTINGS
# ==========================================

DETECTOR = "yunet"        # fast, and finds turned heads better than "opencv"
MIN_CONFIDENCE = 50       # top emotion must score at least this much (%)
MIN_GAP = 15              # and must beat the second emotion by this much
MIN_FACE_SIZE = 48        # smallest usable face, in pixels
MAX_SIDE = 640            # large pictures are shrunk to this before detection
VIDEO_DETECTOR = "yunet"  # used for video and live camera
LIVE_INTERVAL = 0.5       # seconds between live detections

# ==========================================
# CUSTOM DARK UI DESIGN
# ==========================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #0B0D17;
    color: #FFFFFF;
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stSidebar"] {
    background: #111426;
    border-right: 1px solid #242943;
}

.main-title {
    font-size: 35px;
    font-weight: 800;
    color: #FFFFFF;
    margin-bottom: 5px;
}

.subtitle {
    color: #9299B5;
    font-size: 14px;
    margin-bottom: 25px;
}

.gradient-text {
    background: linear-gradient(90deg, #A78BFA, #38BDF8);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.metric-card {
    background: linear-gradient(135deg, #191D34, #13182A);
    border: 1px solid #303858;
    border-radius: 16px;
    padding: 22px;
    margin-bottom: 12px;
}

.metric-label {
    color: #9299B5;
    font-size: 13px;
}

.metric-value {
    color: #FFFFFF;
    font-size: 28px;
    font-weight: 800;
    margin-top: 8px;
}

.result-card {
    background: #05060C;
    border: 1px solid #6551A5;
    border-radius: 20px;
    padding: 30px;
    text-align: center;
    margin: 15px 0;
}

.result-emoji {
    font-size: 65px;
}

.result-emotion {
    font-size: 32px;
    font-weight: 800;
    color: #C4B5FD;
    margin-top: 10px;
}

.section-title {
    color: #FFFFFF;
    font-size: 21px;
    font-weight: 700;
    margin: 20px 0 15px 0;
}

div.stButton > button {
    background: linear-gradient(90deg, #7C3AED, #2563EB);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px 25px;
    font-weight: 700;
    width: 100%;
    transition: all 0.3s ease;
    animation: pulse 2s infinite;
}

div.stButton > button:hover {
    transform: translateY(-3px);
    box-shadow: 0 0 22px #7C3AED80;
    border: none;
}

@keyframes pulse {
    0% { box-shadow: 0 0 0 0 #7C3AED30; }
    70% { box-shadow: 0 0 0 8px #7C3AED00; }
    100% { box-shadow: 0 0 0 0 #7C3AED00; }
}

div[data-testid="stFileUploader"] {
    background: #171B30;
    border: 1px dashed #6654A8;
    border-radius: 15px;
    padding: 15px;
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    border-color: #303858;
}

hr {
    border-color: #303858;
}

.brand {
    font-size: 26px;
    font-weight: 800;
}

.brand-sub, .app-footer {
    color: #9299B5;
    font-size: 12px;
    margin-bottom: 18px;
}

.app-footer {
    text-align: center;
}

.stRadio label p {
    color: #FFFFFF;
    font-size: 15px;
}

div[role="radiogroup"] label {
    width: 100%;
    padding: 10px 12px;
    border-radius: 10px;
}

div[role="radiogroup"] label:has(input:checked) {
    background: #252B52;
}

footer {
    color: #9299B5;
    font-size: 12px;
    text-align: center;
    margin-bottom: 18px;
}

div[role="radiogroup"] {
    justify-content: center;
    background: #111426;
    border: 1px solid #303858;
    border-radius: 14px;
    padding: 10px;
}

.stRadio label p {
    color: #FFFFFF;
}

.main-title, .subtitle {
    text-align: center;
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# SESSION STATE
# ==========================================

if "history" not in st.session_state:
    st.session_state.history = []

if "current_result" not in st.session_state:
    st.session_state.current_result = None


# ==========================================
# EMOTION DATA
# ==========================================

EMOJIS = {
    "happy": "😊",
    "sad": "😢",
    "angry": "😡",
    "surprise": "😮",
    "neutral": "😐",
    "fear": "😨",
    "disgust": "🤢",
    "uncertain": "🤔"
}

# Bright colours that stand out on a dark background
COLORS = {
    "happy": "#4ADE80",
    "sad": "#60A5FA",
    "angry": "#F87171",
    "surprise": "#FACC15",
    "neutral": "#E5E7EB",
    "fear": "#C084FC",
    "disgust": "#2DD4BF",
    "uncertain": "#FB923C"
}


def bgr(hex_color):
    """OpenCV wants colours as (blue, green, red)."""
    return tuple(int(hex_color[i:i + 2], 16) for i in (5, 3, 1))


# ==========================================
# DEEPFACE DETECTION FUNCTION
# ==========================================

def detect_emotion(image, detector=DETECTOR):
    """Return a result dictionary, or None if there is no usable face."""

    # Smaller pictures are analyzed much faster
    image = image.convert("RGB")
    original_width = image.width
    image.thumbnail((MAX_SIDE, MAX_SIDE))
    scale = original_width / image.width

    # DeepFace expects numpy images in BGR order, not RGB
    img_array = np.ascontiguousarray(
        np.array(image.convert("RGB"))[:, :, ::-1]
    )

    try:
        faces = DeepFace.analyze(
            img_array,
            actions=["emotion"],
            detector_backend=detector,
            enforce_detection=True
        )
    except ValueError as e:
        if "could not be detected" in str(e).lower():
            return None
        raise  # a different problem, so show the real error

    if isinstance(faces, dict):
        faces = [faces]

    faces = [
        f for f in faces
        if min(f["region"]["w"], f["region"]["h"]) >= MIN_FACE_SIZE
    ]

    if not faces:
        return None

    # If there are several people, use the largest face
    face = max(faces, key=lambda f: f["region"]["w"] * f["region"]["h"])

    scores = {k: float(v) for k, v in face["emotion"].items()}
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)

    (top, top_score), (second, second_score) = ranked[0], ranked[1]

    # Final decision
    sure = (
        top_score >= MIN_CONFIDENCE
        and top_score - second_score >= MIN_GAP
    )

    return {
        "emotion": top if sure else "uncertain",
        "confidence": top_score,
        "top_two": (top, second),
        "scores": scores,
        "face_count": len(faces),
        "region": {
            k: int(face["region"][k] * scale) for k in ("x", "y", "w", "h")
        }
    }


# ==========================================
# LOAD MODELS ONCE
# ==========================================

@st.cache_resource(show_spinner="Loading AI models (first time only)...")
def load_models():
    blank = np.zeros((224, 224, 3), dtype=np.uint8)

    for backend in {DETECTOR, VIDEO_DETECTOR}:
        DeepFace.analyze(
            blank,
            actions=["emotion"],
            detector_backend=backend,
            enforce_detection=False
        )

    return True


try:
    load_models()
except Exception as e:
    print("Model loading failed:", e)


# ==========================================
# ANALYZE AND SAVE
# ==========================================

def analyze_and_save(image, image_id, source):

    # Remove the old answer BEFORE starting a new detection
    st.session_state.current_result = None

    try:
        with st.spinner("AI is analyzing the face..."):
            result = detect_emotion(image)
    except Exception as e:
        st.error("Analysis could not run.")
        print("Error:", e)  # shown only in the terminal
        return

    if result is None:
        st.error(
            "❌ No face detected. Use a clear, well-lit, "
            "front-facing photo."
        )
        return

    result["source"] = source
    result["image_id"] = image_id
    st.session_state.current_result = result

    st.session_state.history.insert(0, {
        "Time": datetime.now().strftime("%d-%m-%Y %I:%M:%S %p"),
        "Emotion": result["emotion"].capitalize(),
        "Confidence": round(result["confidence"], 2),
        "Source": source
    })

    st.success("Analysis completed!")


def result_belongs_to(image_id, source):

    result = st.session_state.current_result

    return (
        result is not None
        and result["image_id"] == image_id
        and result["source"] == source
    )


# ==========================================
# DISPLAY DETECTION RESULT
# ==========================================

def show_result():

    result = st.session_state.current_result

    if result is None:
        return

    emotion = result["emotion"]

    if result["face_count"] > 1:
        st.info(
            f"{result['face_count']} faces found. "
            "Showing the result for the largest face."
        )

    if emotion == "uncertain":
        first, second = result["top_two"]
        st.warning(
            "The expression is not clear enough to decide. "
            f"It could be {first} or {second}. Try another photo."
        )

    st.markdown(f"""
    <div class="result-card" style="border:2px solid {COLORS[emotion]};">
        <div class="result-emoji">{EMOJIS.get(emotion, '🙂')}</div>
        <div class="result-emotion" style="color:{COLORS[emotion]};">{emotion.upper()}</div>
        <p style="color:#B8B9D0;">
            Highest emotion score: <b>{result['confidence']:.2f}%</b>
        </p>
    </div>
    """, unsafe_allow_html=True)

    with st.container(border=True):

        st.markdown("**All Emotion Scores**")

        for mood, score in sorted(
            result["scores"].items(),
            key=lambda x: x[1],
            reverse=True
        ):
            st.progress(
                min(int(score), 100),
                text=f"{EMOJIS.get(mood, '🙂')} {mood.title()}  {score:.2f}%"
            )


def show_waiting():

    with st.container(border=True):
        st.markdown("**Result**")
        st.caption("Your detection result will appear here.")


# ==========================================
# VIDEO FILE ANALYSIS
# ==========================================

def analyze_video(path, every_seconds, progress):
    """Check one frame every few seconds. Frames with no face stay empty."""

    cap = cv2.VideoCapture(path)

    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        step = max(1, int(round(fps * every_seconds)))
        rows = []
        index = 0

        while cap.grab():

            if index % step == 0:

                ok, frame = cap.retrieve()

                if ok:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    result = detect_emotion(
                        Image.fromarray(rgb), VIDEO_DETECTOR
                    )

                    rows.append({
                        "Second": round(index / fps, 1),
                        "Emotion": result["emotion"] if result else "no face",
                        "Confidence": (
                            round(result["confidence"], 2) if result else None
                        ),
                        **(result["scores"] if result else {})
                    })

                if total > 0:
                    progress.progress(min(index / total, 1.0))

            index += 1

    finally:
        cap.release()

    progress.progress(1.0)

    return pd.DataFrame(rows)


def show_video_result(df):

    found = df[df["Emotion"] != "no face"]

    if found.empty:
        st.error("❌ No face detected anywhere in this video.")
        return

    main_emotion = found["Emotion"].mode()[0]

    st.markdown(f"""
    <div class="result-card" style="border:2px solid {COLORS[main_emotion]};">
        <div class="result-emoji">{EMOJIS.get(main_emotion, '🙂')}</div>
        <div class="result-emotion" style="color:{COLORS[main_emotion]};">{main_emotion.upper()}</div>
        <p style="color:#A5A8C3;">
            Most frequent result in {len(found)} of {len(df)} checked frames
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("#### Emotion Scores Over Time")

    # Frames with no face are left as gaps
    st.line_chart(
        df.set_index("Second").drop(columns=["Emotion", "Confidence"])
    )

    st.dataframe(
        df[["Second", "Emotion", "Confidence"]],
        use_container_width=True,
        hide_index=True
    )


# ==========================================
# LIVE CAMERA
# ==========================================

def make_live_callback(live):
    """The camera runs in its own thread, so results are shared via `live`."""

    def analyze(img):
        try:
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            result = detect_emotion(Image.fromarray(rgb), VIDEO_DETECTOR)
            error = None
        except Exception as e:
            result, error = None, str(e)

        with live["lock"]:
            live["result"] = result   # None clears the old answer
            live["error"] = error
            live["time"] = time.time()
            live["busy"] = False

    def callback(frame):

        img = frame.to_ndarray(format="bgr24")

        with live["lock"]:
            start = (
                not live["busy"]
                and time.time() - live["time"] >= LIVE_INTERVAL
            )
            if start:
                live["busy"] = True
            result = live["result"]
            error = live["error"]
            checked = live["time"] > 0

        # Analyze in the background so the video does not freeze
        if start:
            threading.Thread(
                target=analyze, args=(img.copy(),), daemon=True
            ).start()

        color = (255, 255, 255)

        if result:
            color = bgr(COLORS[result["emotion"]])
            r = result["region"]
            cv2.rectangle(
                img, (r["x"], r["y"]),
                (r["x"] + r["w"], r["y"] + r["h"]), color, 3
            )
            text = f"{result['emotion'].upper()} {result['confidence']:.0f}%"
        elif error:
            text = "Analysis error"
        elif checked:
            text = "No face detected"
        else:
            text = "Starting..."

        (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)
        cv2.rectangle(img, (10, 10), (w + 34, h + 36), (15, 8, 8), -1)
        cv2.putText(
            img, text, (22, h + 22),
            cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2, cv2.LINE_AA
        )

        return av.VideoFrame.from_ndarray(img, format="bgr24")

    return callback


# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

with st.sidebar:

    st.markdown(
        '<div class="brand">🧠 <span class="gradient-text">EmotionAI</span></div>'
        '<div class="brand-sub">Facial expression analytics</div>',
        unsafe_allow_html=True
    )

    page = st.radio(
        "Menu",
        [
            "🏠 Dashboard",
            "📷 Image Detection",
            "🎬 Video Detection",
            "📡 Live Camera",
            "🎥 Webcam Detection",
            "📊 Analytics",
            "🕒 Detection History"
        ],
        label_visibility="collapsed"
    )


# ==========================================
# PAGE 1: DASHBOARD
# ==========================================

if page == "🏠 Dashboard":

    st.markdown(
        '<div class="main-title">AI <span class="gradient-text">'
        'Emotion Dashboard</span></div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Analyze facial expressions with artificial intelligence.'
        '</div>',
        unsafe_allow_html=True
    )

    history = pd.DataFrame(
        st.session_state.history,
        columns=["Time", "Emotion", "Confidence", "Source"]
    )

    total = len(history)
    latest = history["Emotion"].iloc[0] if total else "No data"
    common = history["Emotion"].mode().iloc[0] if total else "No data"
    average = f"{history['Confidence'].mean():.1f}%" if total else "No data"

    cards = [
        ("TOTAL DETECTIONS", total),
        ("LAST SUCCESSFUL EMOTION", latest),
        ("MOST COMMON EMOTION", common),
        ("AVERAGE TOP SCORE", average)
    ]

    for column, (label, value) in zip(st.columns(4), cards):
        column.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """, unsafe_allow_html=True)

    if total:

        left, right = st.columns(2)

        with left:
            with st.container(border=True):
                st.markdown("**Emotion Distribution**")
                st.bar_chart(
                    history["Emotion"].value_counts(),
                    color="#8B5CF6",
                    height=280
                )

        with right:
            with st.container(border=True):
                st.markdown("**Score Trend (oldest to newest)**")
                st.line_chart(
                    history["Confidence"].iloc[::-1].reset_index(drop=True),
                    color="#38BDF8",
                    height=280
                )

        with st.container(border=True):
            st.markdown("**Recent Detections**")
            st.dataframe(
                history.head(5),
                use_container_width=True,
                hide_index=True
            )

    else:

        st.info(
            "Choose Image, Video, Live Camera or Webcam "
            "from the menu above to start analyzing facial expressions."
        )

    st.caption(
        "Emotion predictions estimate visible facial expressions, "
        "not a person's actual internal mood."
    )


# ==========================================
# PAGE 2: IMAGE DETECTION
# ==========================================

elif page == "📷 Image Detection":

    st.markdown(
        '<div class="main-title">Image <span class="gradient-text">'
        'Emotion Detection</span></div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Upload a photograph to analyze facial expressions.'
        '</div>',
        unsafe_allow_html=True
    )

    left, right = st.columns(2, gap="large")

    with left:
        uploaded_file = st.file_uploader(
            "Upload your image",
            type=["jpg", "jpeg", "png"]
        )

    image_id = None

    if uploaded_file:

        image_id = hashlib.md5(uploaded_file.getvalue()).hexdigest()

        # exif_transpose fixes sideways phone photos
        image = ImageOps.exif_transpose(
            Image.open(uploaded_file)
        ).convert("RGB")

        with left:

            st.image(
                image,
                caption="Uploaded Image",
                use_container_width=True
            )

            if st.button("✨ Detect Emotion", key="image_detect"):
                analyze_and_save(image, image_id, "Image Upload")

    with right:

        # Show a result only if it was made from THIS image
        if result_belongs_to(image_id, "Image Upload"):
            show_result()
        else:
            show_waiting()


# ==========================================
# VIDEO DETECTION PAGE
# ==========================================

elif page == "🎬 Video Detection":

    st.markdown(
        '<div class="main-title">Video <span class="gradient-text">'
        'Emotion Detection</span></div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Upload a video to see how the '
        'expression changes over time.</div>',
        unsafe_allow_html=True
    )

    video_file = st.file_uploader(
        "Upload your video", type=["mp4", "mov", "avi", "mkv"]
    )

    if video_file:

        data = video_file.getvalue()
        video_id = hashlib.md5(data).hexdigest()

        left, right = st.columns(2, gap="large")

        with left:
            with st.container(border=True):
                st.video(data)
                every = st.slider(
                    "Check one frame every (seconds)", 0.5, 5.0, 2.0, 0.5
                )
                clicked = st.button("🎬 Analyze Video", key="video_detect")

        with right:

            if clicked:

                st.session_state.pop("video_result", None)
                suffix = os.path.splitext(video_file.name)[1]

                with tempfile.NamedTemporaryFile(
                    delete=False, suffix=suffix
                ) as tmp:
                    tmp.write(data)

                try:
                    df = analyze_video(tmp.name, every, st.progress(0.0))
                except Exception as e:
                    df = None
                    st.error("Video analysis could not run.")
                    print("Error:", e)  # shown only in the terminal
                finally:
                    os.remove(tmp.name)

                if df is not None and df.empty:
                    st.error("Could not read any frames from this video.")

                elif df is not None:
                    st.session_state.video_result = (video_id, df)

                    found = df[df["Emotion"] != "no face"]

                    if not found.empty:
                        top = found["Emotion"].mode()[0]
                        st.session_state.history.insert(0, {
                            "Time": datetime.now().strftime(
                                "%d-%m-%Y %I:%M:%S %p"
                            ),
                            "Emotion": top.capitalize(),
                            "Confidence": round(found.loc[
                                found["Emotion"] == top, "Confidence"
                            ].mean(), 2),
                            "Source": "Video"
                        })

            saved = st.session_state.get("video_result")

            if saved and saved[0] == video_id:
                show_video_result(saved[1])
            elif not clicked:
                st.info("Click Analyze Video to see the result here.")


# ==========================================
# LIVE CAMERA PAGE
# ==========================================

elif page == "📡 Live Camera":

    st.markdown(
        '<div class="main-title">Live <span class="gradient-text">'
        'Camera Detection</span></div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Press START and allow camera access.</div>',
        unsafe_allow_html=True
    )

    if "live" not in st.session_state:
        st.session_state.live = {
            "lock": threading.Lock(), "result": None,
            "error": None, "time": 0.0, "busy": False
        }

    live = st.session_state.live

    left, right = st.columns([1.4, 1], gap="large")

    with left:
        ctx = webrtc_streamer(
            key="live-emotion",
            video_frame_callback=make_live_callback(live),
            media_stream_constraints={
                "video": {"width": 640, "height": 480},
                "audio": False
            },
            rtc_configuration=RTCConfiguration({
                "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
            })
        )

    with right:

        if st.button("💾 Save Current Reading", key="live_save"):

            with live["lock"]:
                result = live["result"]
                error = live["error"]

            if not ctx.state.playing:
                st.warning("Start the camera first.")
            elif error:
                st.error("Analysis could not run.")
            elif result is None:
                st.error("❌ No face detected. Nothing was saved.")
            else:
                st.session_state.history.insert(0, {
                    "Time": datetime.now().strftime("%d-%m-%Y %I:%M:%S %p"),
                    "Emotion": result["emotion"].capitalize(),
                    "Confidence": round(result["confidence"], 2),
                    "Source": "Live Camera"
                })
                st.success(f"Saved: {result['emotion'].capitalize()}")

        st.info("The current emotion is shown on the video itself.")


# ==========================================
# PAGE 3: WEBCAM DETECTION
# ==========================================

elif page == "🎥 Webcam Detection":

    st.markdown(
        '<div class="main-title">Webcam <span class="gradient-text">'
        'Emotion Detection</span></div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Capture a photograph using your camera and analyze it.'
        '</div>',
        unsafe_allow_html=True
    )

    st.info(
        "Allow camera access when your browser asks for permission."
    )

    left, right = st.columns(2, gap="large")
    image_id = None

    with left:

        camera_image = st.camera_input("Capture your photograph")

        if camera_image:

            image_id = hashlib.md5(camera_image.getvalue()).hexdigest()
            image = Image.open(camera_image).convert("RGB")

            if st.button("🚀 Analyze Webcam Image", key="webcam_detect"):
                analyze_and_save(image, image_id, "Webcam")

    with right:

        # Show a result only if it was made from THIS photo
        if result_belongs_to(image_id, "Webcam"):
            show_result()
        else:
            show_waiting()


# ==========================================
# PAGE 4: ANALYTICS
# ==========================================

elif page == "📊 Analytics":

    st.markdown(
        '<div class="main-title">Emotion <span class="gradient-text">'
        'Analytics</span></div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'View your emotion detection statistics.'
        '</div>',
        unsafe_allow_html=True
    )

    if st.session_state.history:

        df = pd.DataFrame(st.session_state.history)

        st.markdown("### Emotion Distribution")

        st.bar_chart(df["Emotion"].value_counts(), color="#8B5CF6")

        st.markdown("### Detection Confidence")

        st.line_chart(
            df.iloc[::-1].set_index("Time")["Confidence"],
            color="#38BDF8"
        )

        st.markdown("### Detection Sources")

        st.bar_chart(df["Source"].value_counts(), color="#A78BFA")

    else:

        st.warning(
            "No analytics available. Perform some detections first."
        )


# ==========================================
# PAGE 5: HISTORY
# ==========================================

elif page == "🕒 Detection History":

    st.markdown(
        '<div class="main-title">Detection <span class="gradient-text">'
        'History</span></div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Review your previous emotion detection results.'
        '</div>',
        unsafe_allow_html=True
    )

    if st.session_state.history:

        df = pd.DataFrame(st.session_state.history)

        st.dataframe(df, use_container_width=True, hide_index=True)

        csv = df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "⬇️ Download History CSV",
            data=csv,
            file_name="emotion_history.csv",
            mime="text/csv"
        )

        if st.button("🗑️ Clear History"):

            st.session_state.history = []
            st.session_state.current_result = None

            st.rerun()

    else:

        st.info("No detection history available yet.")


# ==========================================
# FOOTER
# ==========================================

st.markdown(
    '<div class="app-footer">Powered by Streamlit + DeepFace</div>',
    unsafe_allow_html=True
)
