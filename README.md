# 🧠 EmotionAI

A facial expression detection dashboard built with Python, Streamlit and DeepFace. It detects expressions from images, videos, webcam photos and a live camera feed.

## Features

- **Image Detection:** upload a JPG or PNG photo
- **Video Detection:** upload an MP4, MOV, AVI or MKV file and see emotions over time
- **Live Camera:** real-time detection with a colour-coded face box
- **Webcam Detection:** capture a photo and analyze it
- **Dashboard and Analytics:** statistics and charts of your detections
- **History:** review results, download them as CSV, or clear them
- **Clear decisions:** shows "No face detected" or "Uncertain" instead of guessing

## Emotions

Happy, Sad, Angry, Surprise, Neutral, Fear and Disgust.

## Tech Stack

| Tool | Purpose |
|---|---|
| Python | Programming language |
| Streamlit | Web interface |
| DeepFace | Emotion analysis |
| YuNet | Face detection |
| OpenCV | Video and image processing |
| streamlit-webrtc, PyAV | Live camera |
| Pandas, NumPy, Pillow | Data and image handling |

## Installation

1. Clone the repository:

   ```bash
   git clone https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
   cd YOUR-REPOSITORY
   ```

2. Create and activate a virtual environment (Windows):

   ```bash
   python -m venv venv
   venv\Scripts\activate
   ```

   On macOS or Linux, use `source venv/bin/activate`.

3. Install the packages:

   ```bash
   python -m pip install streamlit deepface tf-keras streamlit-webrtc av opencv-python pandas numpy pillow
   ```

## Usage

```bash
python -m streamlit run app.py
```

Open the address shown in the terminal (usually `http://localhost:8501`) and choose a page from the sidebar. The first run needs internet to download the AI models.

## How It Decides

1. The face detector looks for a face. If none is found, the app shows "No face detected".
2. If there are several faces, the largest one is used.
3. DeepFace scores the seven emotions.
4. The result is "Uncertain" if the top score is below 50%, or less than 15 points ahead of the second.

## Settings

Change these at the top of `app.py`:

| Setting | Default | Meaning |
|---|---|---|
| `DETECTOR` | `yunet` | Face detector for photos |
| `VIDEO_DETECTOR` | `yunet` | Face detector for video and live camera |
| `MIN_CONFIDENCE` | `50` | Minimum top score (%) |
| `MIN_GAP` | `15` | Minimum lead over the second emotion |
| `MIN_FACE_SIZE` | `48` | Smallest face in pixels, after resizing |
| `MAX_SIDE` | `640` | Images are shrunk to this size before detection |
| `LIVE_INTERVAL` | `0.5` | Seconds between live detections |

## Limitations

- Predictions estimate visible facial expressions, not a person's actual feelings.
- Results are less reliable with side views, poor lighting or covered faces.
- History is kept only for the current browser session.
- The live camera needs HTTPS when hosted online, and some networks also need a TURN server.

## Privacy

Ask for permission before recording or analyzing other people's faces.

## Author

**Your Name**
[Class / Institute Name]
Guided by: [Faculty Name]
