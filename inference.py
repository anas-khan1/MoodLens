"""
MoodLens Real-Time Emotion Detection - Fast & Clean
===================================================
Zero-lag pipeline:
  - 640x480 camera capture (fast)
  - Single-pass TFLite inference (no TTA)
  - Skip every other frame for inference
  - Minimal clean UI -- no heavy overlays
  - Pre-computed static background
  - No float32 per-pixel effects
"""

import os, sys, time, threading
import cv2
import numpy as np
import tensorflow as tf
from pathlib import Path

tf.get_logger().setLevel("ERROR")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"


# ═══════════════════════════════════════════════════════════════
#  THREADED CAMERA CAPTURE
# ═══════════════════════════════════════════════════════════════

class CameraThread:
    """Non-blocking camera reader."""

    def __init__(self, src=0, width=640, height=480):
        self.cap = cv2.VideoCapture(src, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(src)
        if not self.cap.isOpened():
            for i in range(1, 4):
                self.cap = cv2.VideoCapture(i)
                if self.cap.isOpened():
                    break
        if not self.cap.isOpened():
            raise RuntimeError("Cannot open webcam.")

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self.w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        self._frame = None
        self._ret = False
        self._lock = threading.Lock()
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while self._running:
            ret, frame = self.cap.read()
            with self._lock:
                self._ret = ret
                self._frame = frame

    def read(self):
        with self._lock:
            if self._frame is None:
                return False, None
            return self._ret, self._frame.copy()

    def release(self):
        self._running = False
        self._thread.join(timeout=2)
        self.cap.release()


# ═══════════════════════════════════════════════════════════════
#  MAIN DETECTOR
# ═══════════════════════════════════════════════════════════════

class RealTimeEmotionDetector:
    """Fast emotion detection with clean minimal UI."""

    EMOTIONS = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]

    # Colors (BGR) — muted, clean palette
    COLORS = {
        "Angry":    (80,  85,  220),
        "Disgust":  (80,  150, 190),
        "Fear":     (70,  180, 220),
        "Happy":    (85,  200, 110),
        "Sad":      (200, 150, 100),
        "Surprise": (200, 120, 200),
        "Neutral":  (180, 180, 200),
    }

    EMOJI = {
        "Angry":    ":/",
        "Disgust":  ":/",
        "Fear":     "D:",
        "Happy":    ":)",
        "Sad":      ":(",
        "Surprise": ":O",
        "Neutral":  ":|",
    }

    BG       = (18, 18, 24)
    PANEL    = (24, 24, 32)
    BORDER   = (42, 42, 54)
    WHITE    = (220, 220, 230)
    GRAY     = (110, 110, 125)
    DIM      = (70,  70,  85)
    CYAN     = (200, 180, 60)

    def __init__(self, model_path=None):
        model_candidates = []
        if model_path:
            user_path = Path(model_path)
            model_candidates.append(user_path)
            model_candidates.append(Path("models") / user_path.name)
        model_candidates.extend(
            [
                Path("models/emotion_model.h5"),
                Path("models/best_model.keras"),
                Path("models/moodlens_model.h5"),
                Path("models/moodlens_model.keras"),
                Path("emotion_model.h5"),
                Path("best_model.keras"),
                Path("moodlens_model.h5"),
                Path("moodlens_model.keras"),
            ]
        )
        self.model_path = next((path for path in model_candidates if path.exists()), model_candidates[0])

        self.model = None
        self.use_tflite = False
        self.interpreter = None
        self.camera = None
        self.face_cascade = None

        # Prediction state
        self.pred_history = []
        self.smooth_window = 6
        self.bar_anim = np.zeros(7, dtype=np.float32)
        self.conf_anim = 0.0
        self.frame_idx = 0

        # FPS
        self._fps = 0.0
        self._fps_count = 0
        self._fps_t0 = time.perf_counter()

        # Layout
        self.win_w = 0
        self.win_h = 0
        self.sidebar_w = 260
        self.cam_x = 0
        self.cam_y = 0
        self.cam_dw = 0
        self.cam_dh = 0
        self.cam_scale = 1.0

        self._bg = None
        self._canvas = None

    # ─── MODEL ─────────────────────────────────────────

    def _setup_model(self):
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found: {self.model_path}")
        print(f"  Loading model: {self.model_path}")
        self.model = tf.keras.models.load_model(str(self.model_path))

        tflite_path = self.model_path.with_suffix(".tflite")
        try:
            if tflite_path.exists():
                with open(tflite_path, "rb") as f:
                    tflite_data = f.read()
                print(f"  Using cached TFLite: {tflite_path}")
            else:
                print("  Converting to TFLite...")
                converter = tf.lite.TFLiteConverter.from_keras_model(self.model)
                tflite_data = converter.convert()
                with open(tflite_path, "wb") as f:
                    f.write(tflite_data)

            self.interpreter = tf.lite.Interpreter(model_content=tflite_data)
            inp = self.interpreter.get_input_details()
            out = self.interpreter.get_output_details()
            self.interpreter.resize_tensor_input(inp[0]["index"], [1, 48, 48, 1])
            self.interpreter.allocate_tensors()

            # Verify
            test = np.zeros((1, 48, 48, 1), dtype=np.float32)
            self.interpreter.set_tensor(inp[0]["index"], test)
            self.interpreter.invoke()
            res = self.interpreter.get_tensor(out[0]["index"])
            if res.shape == (1, 7):
                self.use_tflite = True
                print("  [OK] TFLite ready")
            else:
                raise ValueError(f"Bad shape {res.shape}")
        except Exception as e:
            print(f"  [WARN] TFLite failed ({e}), using direct call")
            self.use_tflite = False
            self.model(np.zeros((1, 48, 48, 1), dtype=np.float32), training=False)
            print("  [OK] Direct call ready")

    def _infer(self, face_img):
        """Single-pass inference on a 48x48 grayscale face → [7] probs."""
        inp = face_img.astype(np.float32).reshape(1, 48, 48, 1) / 255.0

        if self.use_tflite:
            det_in = self.interpreter.get_input_details()
            det_out = self.interpreter.get_output_details()
            self.interpreter.set_tensor(det_in[0]["index"], inp)
            self.interpreter.invoke()
            return self.interpreter.get_tensor(det_out[0]["index"])[0]
        else:
            return self.model(inp, training=False).numpy()[0]

    # ─── FACE DETECTION ───────────────────────────────

    def _setup_face_detector(self):
        path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.face_cascade = cv2.CascadeClassifier(path)
        if self.face_cascade.empty():
            raise RuntimeError("Haar cascade not found.")
        print("  [OK] Face detector ready")

    def _detect_faces(self, gray):
        """Detect on 50% downscaled for speed."""
        small = cv2.resize(gray, (0, 0), fx=0.5, fy=0.5,
                           interpolation=cv2.INTER_AREA)
        rects = self.face_cascade.detectMultiScale(
            small, scaleFactor=1.15, minNeighbors=5, minSize=(25, 25)
        )
        if len(rects) == 0:
            return []
        return [(x * 2, y * 2, w * 2, h * 2) for (x, y, w, h) in rects]

    # ─── PREDICTION PIPELINE ──────────────────────────

    def _predict(self, gray, x, y, w, h):
        """Extract face ROI with padding, CLAHE, single inference."""
        fh, fw = gray.shape
        pw, ph = int(w * 0.12), int(h * 0.12)
        x1 = max(0, x - pw)
        y1 = max(0, y - ph)
        x2 = min(fw, x + w + pw)
        y2 = min(fh, y + h + ph)
        roi = gray[y1:y2, x1:x2]
        if roi.size == 0:
            return np.zeros(7)

        face = cv2.resize(roi, (48, 48))
        # Simple CLAHE
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
        face = clahe.apply(face)

        return self._infer(face)

    def _smooth(self, preds):
        """Lightweight temporal smoothing."""
        conf = float(np.max(preds))
        weight = 1.5 if conf > 0.5 else 0.8
        self.pred_history.append((preds.copy(), weight))
        if len(self.pred_history) > self.smooth_window:
            self.pred_history.pop(0)

        n = len(self.pred_history)
        recency = np.linspace(0.5, 1.0, n)
        total_w = 0.0
        acc = np.zeros(7)
        for i, (p, cw) in enumerate(self.pred_history):
            w = recency[i] * cw
            acc += w * p
            total_w += w
        return acc / total_w if total_w > 0 else preds

    # ─── LAYOUT ───────────────────────────────────────

    def _init_layout(self, cam_w, cam_h):
        """Compute layout, build static background."""
        # Window = camera feed + sidebar, auto-sized
        feed_w = cam_w
        feed_h = cam_h
        self.win_w = feed_w + self.sidebar_w
        self.win_h = feed_h
        self.cam_x = 0
        self.cam_y = 0
        self.cam_dw = feed_w
        self.cam_dh = feed_h
        self.cam_scale = 1.0  # no scaling, camera fits exactly

        # Static background
        bg = np.full((self.win_h, self.win_w, 3), self.BG, dtype=np.uint8)
        sx = feed_w
        # Sidebar panel
        cv2.rectangle(bg, (sx, 0), (self.win_w, self.win_h), self.PANEL, -1)
        # Separator line
        cv2.line(bg, (sx, 0), (sx, self.win_h), self.BORDER, 1)

        self._bg = bg
        self._canvas = np.empty_like(bg)
        print(f"  [OK] Layout: {self.win_w}x{self.win_h}")

    # ─── DRAWING ──────────────────────────────────────

    def _draw_face_box(self, canvas, fx, fy, fw, fh, emotion, conf):
        """Clean corner brackets + label. No blending, no glow."""
        color = self.COLORS.get(emotion, (180, 180, 200))
        dim = tuple(c // 3 for c in color)
        cl = max(10, min(fw, fh) // 4)

        # Thin rect
        cv2.rectangle(canvas, (fx, fy), (fx + fw, fy + fh), dim, 1)

        # Corner brackets
        pts = [
            (fx, fy, cl, 0, 0, cl),
            (fx + fw, fy, -cl, 0, 0, cl),
            (fx, fy + fh, cl, 0, 0, -cl),
            (fx + fw, fy + fh, -cl, 0, 0, -cl),
        ]
        for (cx, cy, dx1, dy1, dx2, dy2) in pts:
            cv2.line(canvas, (cx, cy), (cx + dx1, cy + dy1), color, 2, cv2.LINE_AA)
            cv2.line(canvas, (cx, cy), (cx + dx2, cy + dy2), color, 2, cv2.LINE_AA)

        # Label
        label = f"{emotion} {conf * 100:.0f}%"
        font = cv2.FONT_HERSHEY_SIMPLEX
        fs = 0.5
        (tw, th), _ = cv2.getTextSize(label, font, fs, 1)
        lx, ly = fx, fy - 8

        # Label background (fast rectangle, no blending)
        cv2.rectangle(canvas, (lx - 4, ly - th - 4), (lx + tw + 4, ly + 4), (15, 15, 20), -1)
        cv2.rectangle(canvas, (lx - 4, ly - th - 4), (lx + tw + 4, ly + 4), color, 1)
        cv2.putText(canvas, label, (lx, ly), font, fs, color, 1, cv2.LINE_AA)

    def _draw_sidebar(self, canvas, preds, emotion, conf):
        """Clean sidebar: bars + detected emotion."""
        sx = self.cam_dw
        pad = 16
        font = cv2.FONT_HERSHEY_SIMPLEX

        # Title
        cv2.putText(canvas, "MOODLENS", (sx + pad, 28), font, 0.5, self.WHITE, 1, cv2.LINE_AA)
        cv2.line(canvas, (sx + pad, 36), (self.win_w - pad, 36), self.BORDER, 1)

        # FPS indicator
        fps_col = (85, 200, 110) if self._fps >= 20 else (70, 180, 220) if self._fps >= 10 else (80, 85, 220)
        cv2.putText(canvas, f"FPS: {self._fps:.0f}", (sx + pad, 56), font, 0.38, fps_col, 1, cv2.LINE_AA)

        # Model
        cv2.putText(canvas, f"Model: {self.model_path.stem}", (sx + pad + 80, 56), font, 0.3, self.DIM, 1, cv2.LINE_AA)

        cv2.line(canvas, (sx + pad, 66), (self.win_w - pad, 66), self.BORDER, 1)

        # Emotion bars
        bar_x = sx + pad + 38
        bar_w = self.sidebar_w - 2 * pad - 38 - 42
        bar_h = 12
        spacing = 28

        for i, emo in enumerate(self.EMOTIONS):
            y = 82 + i * spacing
            target = preds[i] if preds is not None else 0.0

            # Animate
            self.bar_anim[i] += (target - self.bar_anim[i]) * 0.2

            is_top = (emo == emotion)
            col = self.COLORS[emo]
            lbl_col = col if is_top else self.GRAY

            # Label (3 chars)
            cv2.putText(canvas, emo[:3].upper(), (sx + pad, y + 10), font, 0.32, lbl_col, 1, cv2.LINE_AA)

            # Bar background
            cv2.rectangle(canvas, (bar_x, y), (bar_x + bar_w, y + bar_h), (30, 30, 38), -1)

            # Bar fill
            fill = int(bar_w * max(0, min(1, self.bar_anim[i])))
            if fill > 0:
                cv2.rectangle(canvas, (bar_x, y), (bar_x + fill, y + bar_h), col, -1)

            # Border
            cv2.rectangle(canvas, (bar_x, y), (bar_x + bar_w, y + bar_h), (50, 50, 60), 1)

            # Percentage
            pct_col = col if is_top else self.DIM
            cv2.putText(canvas, f"{self.bar_anim[i] * 100:.0f}%",
                        (bar_x + bar_w + 6, y + 10), font, 0.3, pct_col, 1, cv2.LINE_AA)

        # Separator
        sep_y = 82 + 7 * spacing + 4
        cv2.line(canvas, (sx + pad, sep_y), (self.win_w - pad, sep_y), self.BORDER, 1)

        # Confidence
        self.conf_anim += (conf - self.conf_anim) * 0.18
        conf_y = sep_y + 24
        cv2.putText(canvas, "CONFIDENCE", (sx + pad, conf_y), font, 0.3, self.DIM, 1, cv2.LINE_AA)
        conf_bar_y = conf_y + 8
        conf_bar_w = self.sidebar_w - 2 * pad
        cv2.rectangle(canvas, (sx + pad, conf_bar_y), (sx + pad + conf_bar_w, conf_bar_y + 10), (30, 30, 38), -1)
        cfill = int(conf_bar_w * max(0, min(1, self.conf_anim)))
        if cfill > 0 and emotion:
            cv2.rectangle(canvas, (sx + pad, conf_bar_y), (sx + pad + cfill, conf_bar_y + 10),
                          self.COLORS.get(emotion, self.CYAN), -1)
        cv2.rectangle(canvas, (sx + pad, conf_bar_y), (sx + pad + conf_bar_w, conf_bar_y + 10), (50, 50, 60), 1)
        cv2.putText(canvas, f"{self.conf_anim * 100:.0f}%",
                    (sx + pad + conf_bar_w + 6, conf_bar_y + 9), font, 0.3, self.WHITE, 1, cv2.LINE_AA)

        # Detected emotion display
        det_y = conf_bar_y + 38
        cv2.line(canvas, (sx + pad, det_y - 8), (self.win_w - pad, det_y - 8), self.BORDER, 1)
        cv2.putText(canvas, "DETECTED", (sx + pad, det_y + 8), font, 0.28, self.DIM, 1, cv2.LINE_AA)

        if emotion:
            emo_col = self.COLORS.get(emotion, self.WHITE)
            cv2.putText(canvas, emotion.upper(), (sx + pad, det_y + 36), font, 0.65, emo_col, 2, cv2.LINE_AA)
            cv2.putText(canvas, self.EMOJI.get(emotion, ""), (sx + pad + 150, det_y + 36), font, 0.6, emo_col, 1, cv2.LINE_AA)
        else:
            cv2.putText(canvas, "---", (sx + pad, det_y + 36), font, 0.65, self.DIM, 2, cv2.LINE_AA)

        # Controls at bottom
        ctrl_y = self.win_h - 20
        cv2.putText(canvas, "Q:Quit  S:Screenshot  H:Help", (sx + pad, ctrl_y), font, 0.26, self.DIM, 1, cv2.LINE_AA)

    # ─── MAIN LOOP ────────────────────────────────────

    def run(self):
        print()
        print("  +==========================================+")
        print("  |        MoodLens - Fast Mode              |")
        print("  |   TFLite + Clean UI + Zero Lag           |")
        print("  +==========================================+")
        print()

        self._setup_model()
        self._setup_face_detector()

        print("  Opening camera (640x480)...")
        self.camera = CameraThread(src=0, width=640, height=480)
        print(f"  Camera: {self.camera.w}x{self.camera.h}")

        self._init_layout(self.camera.w, self.camera.h)

        cv2.namedWindow("MoodLens", cv2.WINDOW_AUTOSIZE)

        print()
        print("  Ready! Press Q to quit, H for help")
        print("  " + "-" * 42)
        print()

        cur_emo = None
        cur_conf = 0.0
        cur_preds = np.zeros(7)
        do_infer = True
        show_help = False

        try:
            while True:
                # When user clicks the window close button (X), exit cleanly.
                if cv2.getWindowProperty("MoodLens", cv2.WND_PROP_VISIBLE) < 1:
                    break

                ret, cam_frame = self.camera.read()
                if not ret or cam_frame is None:
                    time.sleep(0.005)
                    continue

                cam_frame = cv2.flip(cam_frame, 1)
                self.frame_idx += 1

                # Face detection (every frame, fast on small image)
                gray = cv2.cvtColor(cam_frame, cv2.COLOR_BGR2GRAY)
                faces = self._detect_faces(gray)

                # Inference (skip every other frame)
                do_infer = not do_infer
                if do_infer or cur_emo is None:
                    if len(faces) > 0:
                        x, y, w, h = faces[0]  # Use largest/first face only
                        raw = self._predict(gray, x, y, w, h)
                        smoothed = self._smooth(raw)
                        idx = int(np.argmax(smoothed))
                        cur_emo = self.EMOTIONS[idx]
                        cur_conf = float(smoothed[idx])
                        cur_preds = smoothed
                    else:
                        if cur_emo is not None:
                            cur_preds *= 0.9
                            if np.max(cur_preds) < 0.05:
                                cur_emo = None
                                cur_conf = 0.0

                # ── Build frame ──
                np.copyto(self._canvas, self._bg)

                # Paste camera feed directly (no vignette, no scanlines)
                self._canvas[self.cam_y:self.cam_y + self.cam_dh,
                             self.cam_x:self.cam_x + self.cam_dw] = cam_frame

                # Face boxes
                if len(faces) > 0 and cur_emo is not None:
                    for (x, y, w, h) in faces:
                        fx = self.cam_x + int(x * self.cam_scale)
                        fy = self.cam_y + int(y * self.cam_scale)
                        fw = int(w * self.cam_scale)
                        fh = int(h * self.cam_scale)
                        self._draw_face_box(self._canvas, fx, fy, fw, fh, cur_emo, cur_conf)

                # Sidebar
                self._draw_sidebar(self._canvas, cur_preds, cur_emo, cur_conf)

                # Help overlay
                if show_help:
                    self._draw_help(self._canvas)

                # FPS tracking
                self._fps_count += 1
                now = time.perf_counter()
                elapsed = now - self._fps_t0
                if elapsed >= 0.5:
                    self._fps = self._fps_count / elapsed
                    self._fps_count = 0
                    self._fps_t0 = now

                # Display
                cv2.imshow("MoodLens", self._canvas)
                key = cv2.waitKey(1) & 0xFF

                if key in (ord("q"), ord("Q"), 27):
                    break
                elif key in (ord("h"), ord("H")):
                    show_help = not show_help
                elif key in (ord("s"), ord("S")):
                    fn = f"moodlens_screenshot_{time.strftime('%Y%m%d_%H%M%S')}.png"
                    cv2.imwrite(fn, self._canvas)
                    print(f"  [SCREENSHOT] {fn}")
        finally:
            self.cleanup()

    def _draw_help(self, canvas):
        """Simple help overlay."""
        overlay = canvas.copy()
        cv2.rectangle(overlay, (0, 0), (self.win_w, self.win_h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, canvas, 0.3, 0, canvas)

        font = cv2.FONT_HERSHEY_SIMPLEX
        cx, cy = self.win_w // 2, self.win_h // 2
        pw, ph = 300, 200

        cv2.rectangle(canvas, (cx - pw // 2, cy - ph // 2),
                      (cx + pw // 2, cy + ph // 2), self.PANEL, -1)
        cv2.rectangle(canvas, (cx - pw // 2, cy - ph // 2),
                      (cx + pw // 2, cy + ph // 2), self.BORDER, 1)

        cv2.putText(canvas, "CONTROLS", (cx - 50, cy - 65), font, 0.5, self.WHITE, 1, cv2.LINE_AA)

        controls = [
            ("Q / ESC", "Quit"),
            ("S", "Screenshot"),
            ("H", "Toggle Help"),
        ]
        for i, (key, desc) in enumerate(controls):
            y = cy - 30 + i * 35
            cv2.putText(canvas, key, (cx - 120, y), font, 0.4, self.CYAN, 1, cv2.LINE_AA)
            cv2.putText(canvas, desc, (cx - 10, y), font, 0.4, self.GRAY, 1, cv2.LINE_AA)

        cv2.putText(canvas, "Press H to close", (cx - 65, cy + 80), font, 0.3, self.DIM, 1, cv2.LINE_AA)

    def cleanup(self):
        if self.camera:
            self.camera.release()
        cv2.destroyAllWindows()
        print("  [OK] Done.")


# ═══════════════════════════════════════════════════════════════
#  ENTRY POINT
# ═══════════════════════════════════════════════════════════════

def main():
    detector = RealTimeEmotionDetector()
    try:
        detector.run()
    except (FileNotFoundError, RuntimeError) as e:
        print(f"  [ERROR] {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
