"""
MoodLens inference API for deployment.

Endpoints:
- GET /health
- POST /predict (multipart/form-data with key: image)
"""

import os
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
from flask import Flask, jsonify, request

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
tf.get_logger().setLevel("ERROR")

EMOTIONS = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]

app = Flask(__name__)


def resolve_model_path():
    """Resolve model path from env or known defaults."""
    env_path = os.getenv("MODEL_PATH")
    candidates = []
    if env_path:
        env_candidate = Path(env_path)
        candidates.append(env_candidate)
        candidates.append(Path("models") / env_candidate.name)
    candidates.extend(
        [
            Path("models/emotion_model.h5"),
            Path("models/moodlens_model.h5"),
            Path("models/best_model.keras"),
            Path("models/moodlens_model.keras"),
            Path("emotion_model.h5"),
            Path("moodlens_model.h5"),
            Path("best_model.keras"),
            Path("moodlens_model.keras"),
        ]
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0] if candidates else Path("models/emotion_model.h5")


MODEL_PATH = resolve_model_path()
MODEL = None
MODEL_ERROR = None
FACE_CASCADE = None


def load_resources():
    """Load model and face detector once at startup."""
    global MODEL, MODEL_ERROR, FACE_CASCADE
    try:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
        MODEL = tf.keras.models.load_model(str(MODEL_PATH))
        MODEL_ERROR = None
    except Exception as exc:  # noqa: BLE001
        MODEL = None
        MODEL_ERROR = str(exc)

    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    FACE_CASCADE = cv2.CascadeClassifier(cascade_path)


def preprocess_image_for_model(image_bgr):
    """Detect face, convert to model input, and return (input_tensor, bbox)."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    faces = FACE_CASCADE.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30),
    )

    if len(faces) > 0:
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        face = gray[y : y + h, x : x + w]
        bbox = {"x": int(x), "y": int(y), "w": int(w), "h": int(h)}
    else:
        face = gray
        bbox = None

    face_48 = cv2.resize(face, (48, 48), interpolation=cv2.INTER_AREA)
    tensor = face_48.astype("float32") / 255.0
    tensor = tensor.reshape(1, 48, 48, 1)
    return tensor, bbox


@app.get("/health")
def health():
    """Health check endpoint."""
    return jsonify(
        {
            "status": "ok" if MODEL is not None else "error",
            "model_loaded": MODEL is not None,
            "model_path": str(MODEL_PATH),
            "error": MODEL_ERROR,
        }
    )


@app.post("/predict")
def predict():
    """Predict dominant emotion from uploaded image."""
    if MODEL is None:
        return jsonify({"error": "Model not loaded", "details": MODEL_ERROR}), 500

    file = request.files.get("image")
    if file is None:
        return jsonify({"error": "Missing file. Send multipart form with key 'image'."}), 400

    image_bytes = file.read()
    if not image_bytes:
        return jsonify({"error": "Empty image file."}), 400

    np_buffer = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(np_buffer, cv2.IMREAD_COLOR)
    if image is None:
        return jsonify({"error": "Invalid image format."}), 400

    model_input, bbox = preprocess_image_for_model(image)
    probs = MODEL.predict(model_input, verbose=0)[0]
    probs = probs.astype(float)
    probs = probs / probs.sum() if probs.sum() > 0 else probs

    top_idx = int(np.argmax(probs))
    confidence = float(probs[top_idx])

    probabilities = {emotion: float(probs[idx]) for idx, emotion in enumerate(EMOTIONS)}

    return jsonify(
        {
            "emotion": EMOTIONS[top_idx],
            "confidence": confidence,
            "probabilities": probabilities,
            "face_detected": bbox is not None,
            "face_bbox": bbox,
        }
    )


if __name__ == "__main__":
    load_resources()
    port = int(os.getenv("PORT", "8000"))
    app.run(host="0.0.0.0", port=port)
else:
    load_resources()
