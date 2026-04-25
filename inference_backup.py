"""
MoodLens Real-time Emotion Detection - Premium Edition
- Test-Time Augmentation (TTA) for higher accuracy without retraining
- CLAHE preprocessing for better contrast normalization
- Temporal smoothing across frames for stable predictions
- Premium dark-themed HUD UI
"""

import os
import sys
import time
import cv2
import numpy as np
import tensorflow as tf
from pathlib import Path

# Suppress TensorFlow warnings
tf.get_logger().setLevel('ERROR')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'


class RealTimeEmotionDetector:
    """Real-time emotion detection with TTA and premium UI."""

    def __init__(self, model_path="emotion_model.h5"):
        user_path = Path(model_path)
        candidates = [
            user_path,
            Path("models") / user_path.name,
            Path("models/emotion_model.h5"),
            Path("models/best_model.keras"),
            Path("models/moodlens_model.h5"),
            Path("models/moodlens_model.keras"),
            Path("emotion_model.h5"),
            Path("best_model.keras"),
            Path("moodlens_model.h5"),
            Path("moodlens_model.keras"),
        ]
        self.model_path = next((path for path in candidates if path.exists()), Path(model_path))
        self.emotion_labels = [
            'Angry', 'Disgust', 'Fear', 'Happy',
            'Sad', 'Surprise', 'Neutral'
        ]
        self.emotion_emojis = ['ðŸ˜ ', 'ðŸ¤¢', 'ðŸ˜¨', 'ðŸ˜Š', 'ðŸ˜¢', 'ðŸ˜²', 'ðŸ˜']
        self.model = None
        self.face_cascade = None
        self.cap = None

        # Premium color palette (BGR) - modern cyberpunk theme
        self.colors = {
            'Angry':    (60, 60, 255),      # Neon red
            'Disgust':  (50, 160, 240),     # Warm orange
            'Fear':     (50, 220, 255),     # Amber yellow
            'Happy':    (80, 220, 80),      # Neon green
            'Sad':      (255, 140, 60),     # Electric blue
            'Surprise': (255, 80, 220),     # Hot pink
            'Neutral':  (200, 200, 220)     # Soft white
        }

        # Accent colors (slightly brighter for glow effects)
        self.glow_colors = {
            'Angry':    (80, 80, 255),
            'Disgust':  (70, 180, 255),
            'Fear':     (70, 240, 255),
            'Happy':    (100, 255, 100),
            'Sad':      (255, 160, 80),
            'Surprise': (255, 100, 240),
            'Neutral':  (220, 220, 240)
        }

        # Enhanced glow effect colors (outer glow)
        self.glow_outer = {
            'Angry':    (40, 40, 180),
            'Disgust':  (40, 120, 200),
            'Fear':     (40, 160, 220),
            'Happy':    (60, 160, 60),
            'Sad':      (180, 100, 40),
            'Surprise': (180, 60, 160),
            'Neutral':  (140, 140, 160)
        }

        # Temporal smoothing buffer (per-face tracking simplified to single face)
        self.prediction_history = []
        self.smoothing_window = 8  # frames to average over
        self.smoothed_predictions = np.zeros(7)

        # CLAHE for preprocessing
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))

        # Animation state
        self.bar_targets = np.zeros(7)
        self.bar_current = np.zeros(7)
        self.confidence_anim = 0.0
        self.frame_count = 0

        # UI state
        self.show_help = False
        self.show_stats = False
        self.recording = False
        self.video_writer = None
        self.tta_enabled = True
        self.smoothing_enabled = True
        self.confidence_threshold = 0.50
        self.recording_start_time = None

        # Performance: Frame skipping for better FPS
        self.process_every_n_frames = 1
        self.frame_counter = 0
        self.last_prediction = None
        self.last_face_rect = None

        # Statistics
        self.fps_history = []
        self.detection_count = 0
        self.total_frames = 0

    def load_model(self):
        """Load trained model."""
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model not found: {self.model_path}\n"
                "Please train the model first with: python train.py"
            )

        print(f"Loading model from {self.model_path}...")
        self.model = tf.keras.models.load_model(str(self.model_path))
        print("Model loaded successfully!")
        return self.model

    def load_face_detector(self):
        """Load Haar Cascade face detector."""
        cascade_paths = [
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml',
            'haarcascade_frontalface_default.xml',
        ]

        for path in cascade_paths:
            if os.path.exists(path):
                self.face_cascade = cv2.CascadeClassifier(path)
                print(f"Loaded face detector from: {path}")
                return self.face_cascade

        raise RuntimeError("Haar Cascade face detector not found.")

    def initialize_camera(self):
        """Initialize webcam."""
        print("Initializing webcam...")
        self.cap = cv2.VideoCapture(0)

        if not self.cap.isOpened():
            for i in range(1, 3):
                self.cap = cv2.VideoCapture(i)
                if self.cap.isOpened():
                    break

        if not self.cap.isOpened():
            raise RuntimeError("Could not open webcam.")

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 800)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 600)
        self.cap.set(cv2.CAP_PROP_FPS, 30)

        w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"Camera initialized: {w}x{h}")
        return self.cap

    # â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    #  ACCURACY BOOSTERS (no retraining needed)
    # â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    def preprocess_face(self, face_img):
        """Enhanced preprocessing with CLAHE contrast normalization."""
        face_resized = cv2.resize(face_img, (48, 48))

        if len(face_resized.shape) == 3:
            face_gray = cv2.cvtColor(face_resized, cv2.COLOR_BGR2GRAY)
        else:
            face_gray = face_resized

        # CLAHE: Adaptive histogram equalization for better contrast
        face_enhanced = self.clahe.apply(face_gray)

        face_normalized = face_enhanced.astype('float32') / 255.0
        face_input = face_normalized.reshape(1, 48, 48, 1)

        return face_input, face_gray

    def predict_with_tta(self, face_img, tta_count=4):
        """
        Test-Time Augmentation: run multiple augmented versions through
        the model and average predictions. Typically +2-5% accuracy boost.
        Reduced default to 4 for better real-time performance.
        """
        face_resized = cv2.resize(face_img, (48, 48))
        if len(face_resized.shape) == 3:
            face_gray = cv2.cvtColor(face_resized, cv2.COLOR_BGR2GRAY)
        else:
            face_gray = face_resized

        # Apply CLAHE
        face_enhanced = self.clahe.apply(face_gray)

        augmented_inputs = []

        # Always include original
        norm = face_enhanced.astype('float32') / 255.0
        augmented_inputs.append(norm.reshape(1, 48, 48, 1))

        if tta_count >= 2:
            # Horizontal flip
            flipped = cv2.flip(face_enhanced, 1)
            norm_f = flipped.astype('float32') / 255.0
            augmented_inputs.append(norm_f.reshape(1, 48, 48, 1))

        if tta_count >= 4:
            # Slight brightness variations
            for gamma in [0.9, 1.1]:
                adjusted = np.clip(face_enhanced * gamma, 0, 255).astype('uint8')
                norm_a = adjusted.astype('float32') / 255.0
                augmented_inputs.append(norm_a.reshape(1, 48, 48, 1))

        if tta_count >= 6:
            # Small shift augmentations
            h, w = face_enhanced.shape
            shifts = [(2, 0), (0, 2)]
            for dx, dy in shifts:
                M = np.float32([[1, 0, dx], [0, 1, dy]])
                shifted = cv2.warpAffine(face_enhanced, M, (w, h))
                norm_s = shifted.astype('float32') / 255.0
                augmented_inputs.append(norm_s.reshape(1, 48, 48, 1))

        # Batch predict all augmentations at once
        batch = np.vstack(augmented_inputs)
        all_preds = self.model.predict(batch, verbose=0)

        # Average predictions
        avg_predictions = np.mean(all_preds, axis=0)

        return avg_predictions

    def smooth_predictions(self, predictions, force=False):
        """Temporal smoothing: average over recent frames for stability."""
        if not self.smoothing_enabled and not force:
            return predictions

        self.prediction_history.append(predictions.copy())

        if len(self.prediction_history) > self.smoothing_window:
            self.prediction_history.pop(0)

        # Weighted average: recent frames matter more
        weights = np.linspace(0.5, 1.0, len(self.prediction_history))
        weights /= weights.sum()

        smoothed = np.zeros(7)
        for w, pred in zip(weights, self.prediction_history):
            smoothed += w * pred

        self.smoothed_predictions = smoothed
        return smoothed

    def start_recording(self, frame_width, frame_height, fps=30):
        """Start video recording."""
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = f"recording_{timestamp}.mp4"
        self.video_writer = cv2.VideoWriter(filename, fourcc, fps, (frame_width, frame_height))
        self.recording = True
        self.recording_start_time = time.time()
        print(f"[INFO] Recording started: {filename}")

    def stop_recording(self):
        """Stop video recording."""
        if self.video_writer is not None:
            self.video_writer.release()
            self.video_writer = None
        self.recording = False
        elapsed = time.time() - self.recording_start_time if self.recording_start_time else 0
        print(f"[INFO] Recording stopped. Duration: {elapsed:.1f}s")

    # â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    #  PREMIUM UI DRAWING
    # â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    def draw_rounded_rect(self, frame, pt1, pt2, color, thickness=1, radius=10, filled=False):
        """Draw a rounded rectangle with optional fill."""
        x1, y1 = pt1
        x2, y2 = pt2
        r = min(radius, (x2 - x1) // 2, (y2 - y1) // 2)

        if filled:
            # Fill interior
            cv2.rectangle(frame, (x1 + r, y1), (x2 - r, y2), color, -1)
            cv2.rectangle(frame, (x1, y1 + r), (x2, y2 - r), color, -1)
            # Fill corners
            cv2.ellipse(frame, (x1 + r, y1 + r), (r, r), 180, 0, 90, color, -1)
            cv2.ellipse(frame, (x2 - r, y1 + r), (r, r), 270, 0, 90, color, -1)
            cv2.ellipse(frame, (x2 - r, y2 - r), (r, r), 0, 0, 90, color, -1)
            cv2.ellipse(frame, (x1 + r, y2 - r), (r, r), 90, 0, 90, color, -1)
        else:
            # Draw corners
            cv2.ellipse(frame, (x1 + r, y1 + r), (r, r), 180, 0, 90, color, thickness)
            cv2.ellipse(frame, (x2 - r, y1 + r), (r, r), 270, 0, 90, color, thickness)
            cv2.ellipse(frame, (x2 - r, y2 - r), (r, r), 0, 0, 90, color, thickness)
            cv2.ellipse(frame, (x1 + r, y2 - r), (r, r), 90, 0, 90, color, thickness)
            # Draw edges
            cv2.line(frame, (x1 + r, y1), (x2 - r, y1), color, thickness)
            cv2.line(frame, (x1 + r, y2), (x2 - r, y2), color, thickness)
            cv2.line(frame, (x1, y1 + r), (x1, y2 - r), color, thickness)
            cv2.line(frame, (x2, y1 + r), (x2, y2 - r), color, thickness)

    def draw_glass_panel(self, frame, x, y, w, h, alpha=0.7):
        """Draw a semi-transparent dark glassmorphism panel."""
        overlay = frame.copy()
        # Dark background with slight blue tint
        cv2.rectangle(overlay, (x, y), (x + w, y + h), (25, 20, 15), -1)
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

        # Subtle border glow
        cv2.rectangle(frame, (x, y), (x + w, y + h), (80, 70, 60), 1)
        # Top highlight line
        cv2.line(frame, (x + 1, y + 1), (x + w - 1, y + 1), (60, 55, 50), 1)

    def draw_gradient_bar(self, frame, x, y, width, height, fill_ratio, color, bg_color=(40, 38, 35), animated=True):
        """Draw a gradient-filled progress bar with smooth animation."""
        # Background
        cv2.rectangle(frame, (x, y), (x + width, y + height), bg_color, -1)

        fill_width = int(width * fill_ratio)
        if fill_width > 0:
            # Create gradient effect by drawing multiple thin rectangles
            for i in range(fill_width):
                ratio = i / max(fill_width, 1)
                # Gradient from darker to brighter (enhanced)
                r = int(color[0] * (0.3 + 0.7 * ratio))
                g = int(color[1] * (0.3 + 0.7 * ratio))
                b = int(color[2] * (0.3 + 0.7 * ratio))
                cv2.line(frame, (x + i, y), (x + i, y + height), (r, g, b), 1)

            # Bright edge at the end of the bar
            if fill_width > 2:
                edge_color = (min(255, color[0] + 80), min(255, color[1] + 80), min(255, color[2] + 80))
                cv2.line(frame, (x + fill_width - 1, y), (x + fill_width - 1, y + height), edge_color, 1)

        # Border (more pronounced)
        cv2.rectangle(frame, (x, y), (x + width, y + height), (80, 75, 70), 1)

    def draw_face_box_premium(self, frame, x, y, w, h, emotion, confidence):
        """Draw a premium face bounding box with corner accents and glow."""
        color = self.colors.get(emotion, (200, 200, 200))
        glow = self.glow_colors.get(emotion, (220, 220, 220))
        outer_glow = self.glow_outer.get(emotion, (100, 100, 100))

        # Corner length
        cl = min(w, h) // 4

        # Outer glow (softer, larger)
        glow_dist = 4
        glow_alpha = 0.4
        overlay = frame.copy()
        thickness_glow = 3
        cv2.line(overlay, (x - glow_dist, y - glow_dist), (x + cl + glow_dist, y - glow_dist), outer_glow, thickness_glow)
        cv2.line(overlay, (x - glow_dist, y - glow_dist), (x - glow_dist, y + cl + glow_dist), outer_glow, thickness_glow)
        cv2.line(overlay, (x + w + glow_dist, y - glow_dist), (x + w - cl - glow_dist, y - glow_dist), outer_glow, thickness_glow)
        cv2.line(overlay, (x + w + glow_dist, y - glow_dist), (x + w + glow_dist, y + cl + glow_dist), outer_glow, thickness_glow)
        cv2.line(overlay, (x - glow_dist, y + h + glow_dist), (x + cl + glow_dist, y + h + glow_dist), outer_glow, thickness_glow)
        cv2.line(overlay, (x - glow_dist, y + h + glow_dist), (x - glow_dist, y + h - cl - glow_dist), outer_glow, thickness_glow)
        cv2.line(overlay, (x + w + glow_dist, y + h + glow_dist), (x + w - cl - glow_dist, y + h + glow_dist), outer_glow, thickness_glow)
        cv2.line(overlay, (x + w + glow_dist, y + h + glow_dist), (x + w + glow_dist, y + h - cl - glow_dist), outer_glow, thickness_glow)
        cv2.addWeighted(overlay, glow_alpha, frame, 1 - glow_alpha, 0, frame)

        # Draw corner brackets (modern look instead of full rectangle)
        thickness = 2
        # Top-left
        cv2.line(frame, (x, y), (x + cl, y), glow, thickness)
        cv2.line(frame, (x, y), (x, y + cl), glow, thickness)
        # Top-right
        cv2.line(frame, (x + w, y), (x + w - cl, y), glow, thickness)
        cv2.line(frame, (x + w, y), (x + w, y + cl), glow, thickness)
        # Bottom-left
        cv2.line(frame, (x, y + h), (x + cl, y + h), glow, thickness)
        cv2.line(frame, (x, y + h), (x, y + h - cl), glow, thickness)
        # Bottom-right
        cv2.line(frame, (x + w, y + h), (x + w - cl, y + h), glow, thickness)
        cv2.line(frame, (x + w, y + h), (x + w, y + h - cl), glow, thickness)

        # Thin connecting lines (subtle)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (color[0]//3, color[1]//3, color[2]//3), 1)

        # Label with emoji
        emoji_idx = self.emotion_labels.index(emotion) if emotion in self.emotion_labels else 6
        emoji = self.emotion_emojis[emoji_idx]
        label = f"{emoji} {emotion}  {confidence * 100:.0f}%"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        (lw, lh), baseline = cv2.getTextSize(label, font, font_scale, 2)

        label_x = x
        label_y = y - 12

        # Glass pill for label
        pill_padding = 8
        overlay = frame.copy()
        cv2.rectangle(overlay,
                      (label_x - pill_padding, label_y - lh - pill_padding),
                      (label_x + lw + pill_padding, label_y + pill_padding),
                      (30, 25, 20), -1)
        cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)

        # Border on pill
        cv2.rectangle(frame,
                      (label_x - pill_padding, label_y - lh - pill_padding),
                      (label_x + lw + pill_padding, label_y + pill_padding),
                      color, 1)

        # Label text with shadow for depth
        cv2.putText(frame, label, (label_x + 1, label_y + 1),
                    font, font_scale, (color[0]//3, color[1]//3, color[2]//3), 2, cv2.LINE_AA)
        cv2.putText(frame, label, (label_x, label_y),
                    font, font_scale, color, 2, cv2.LINE_AA)

        return frame

    def draw_hud(self, frame, predictions, emotion, confidence, fps):
        """Draw the full premium HUD overlay."""
        h, w = frame.shape[:2]

        # â”€â”€ Right panel: emotion bars â”€â”€
        panel_w = 260
        panel_h = 280
        panel_x = w - panel_w - 15
        panel_y = 15

        self.draw_glass_panel(frame, panel_x, panel_y, panel_w, panel_h, alpha=0.75)

        # Panel title
        cv2.putText(frame, "MOODLENS ANALYSIS", (panel_x + 15, panel_y + 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 175, 170), 1, cv2.LINE_AA)

        # Thin separator line
        cv2.line(frame, (panel_x + 15, panel_y + 38),
                 (panel_x + panel_w - 15, panel_y + 38), (60, 55, 50), 1)

        # Emotion bars with smooth animation
        bar_x = panel_x + 15
        bar_w = panel_w - 90
        bar_h = 14

        for i, (label, color) in enumerate(self.colors.items()):
            y_pos = panel_y + 55 + i * 33

            # Animate bars smoothly
            self.bar_current[i] += (predictions[i] - self.bar_current[i]) * 0.15

            # Label
            cv2.putText(frame, f"{label[:3].upper()}", (bar_x, y_pos + 11),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (160, 155, 150), 1, cv2.LINE_AA)

            # Gradient bar
            self.draw_gradient_bar(frame, bar_x + 40, y_pos, bar_w, bar_h,
                                   self.bar_current[i], color)

            # Percentage
            pct = self.bar_current[i] * 100
            pct_color = color if self.bar_current[i] > 0.3 else (120, 115, 110)
            cv2.putText(frame, f"{pct:.0f}%",
                        (bar_x + 40 + bar_w + 8, y_pos + 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, pct_color, 1, cv2.LINE_AA)

        # â”€â”€ Top-left: status panel â”€â”€
        status_w = 200
        status_h = 60
        self.draw_glass_panel(frame, 15, 15, status_w, status_h, alpha=0.7)

        # FPS
        fps_color = (80, 220, 80) if fps > 20 else (50, 200, 255) if fps > 10 else (60, 60, 255)
        cv2.putText(frame, f"FPS: {fps:.0f}", (28, 42),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, fps_color, 1, cv2.LINE_AA)

        # TTA badge
        cv2.putText(frame, "TTA: ON", (120, 42),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (80, 220, 80), 1, cv2.LINE_AA)

        # Mode
        cv2.putText(frame, "LIVE DETECTION", (28, 62),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (140, 135, 130), 1, cv2.LINE_AA)

        # â”€â”€ Bottom bar: detected emotion â”€â”€
        if emotion:
            bot_h = 50
            bot_y = h - bot_h - 15
            self.draw_glass_panel(frame, 15, bot_y, w - 30, bot_h, alpha=0.7)

            ecolor = self.colors.get(emotion, (200, 200, 200))
            # Pulsing dot
            pulse = int(5 + 3 * np.sin(self.frame_count * 0.15))
            cv2.circle(frame, (35, bot_y + bot_h // 2), pulse, ecolor, -1)

            cv2.putText(frame, f"Detected: {emotion}",
                        (50, bot_y + 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, ecolor, 2, cv2.LINE_AA)

            cv2.putText(frame, f"Confidence: {confidence * 100:.1f}%",
                        (50, bot_y + 42),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (160, 155, 150), 1, cv2.LINE_AA)

            # Controls hint (right side of bottom bar)
            cv2.putText(frame, "Q: Quit | SPACE: Pause",
                        (w - 230, bot_y + 32),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (100, 95, 90), 1, cv2.LINE_AA)

        return frame

    def draw_help_overlay(self, frame):
        """Draw a semi-transparent help overlay with controls."""
        h, w = frame.shape[:2]
        overlay = frame.copy()

        # Dark semi-transparent background
        cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

        # Help panel
        panel_w = 400
        panel_h = 380
        panel_x = (w - panel_w) // 2
        panel_y = (h - panel_h) // 2

        # Glass panel
        self.draw_glass_panel(frame, panel_x, panel_y, panel_w, panel_h, alpha=0.9)

        # Title
        title = "CONTROLS & SHORTCUTS"
        cv2.putText(frame, title, (panel_x + 15, panel_y + 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

        # Separator
        cv2.line(frame, (panel_x + 15, panel_y + 42), (panel_x + panel_w - 15, panel_y + 42),
                 (100, 100, 100), 1)

        # Controls list
        controls = [
            ("Q / ESC", "Quit application"),
            ("SPACE", "Pause / Resume detection"),
            ("H", "Toggle this help overlay"),
            ("S", "Take screenshot"),
            ("R", "Start / Stop recording"),
            ("T", "Toggle TTA preprocessing"),
            ("M", "Toggle temporal smoothing"),
            ("+ / -", "Adjust confidence threshold"),
            ("1-7", "Quick select emotion color theme"),
        ]

        for i, (key, desc) in enumerate(controls):
            y_pos = panel_y + 65 + i * 32

            # Key box
            key_box_w = 90
            key_box_x = panel_x + 20
            key_box_y = y_pos - 18

            cv2.rectangle(frame, (key_box_x, key_box_y),
                         (key_box_x + key_box_w, key_box_y + 24),
                         (50, 50, 60), -1)
            cv2.rectangle(frame, (key_box_x, key_box_y),
                         (key_box_x + key_box_w, key_box_y + 24),
                         (80, 80, 90), 1)

            cv2.putText(frame, key, (key_box_x + 10, key_box_y + 17),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 220), 1, cv2.LINE_AA)

            # Description
            cv2.putText(frame, desc, (key_box_x + key_box_w + 15, key_box_y + 17),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 200), 1, cv2.LINE_AA)

        # Close hint
        cv2.putText(frame, "Press H to close", (panel_x + panel_w - 180, panel_y + panel_h - 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 170), 1, cv2.LINE_AA)

    def draw_stats_panel(self, frame, fps, avg_confidence, faces_detected):
        """Draw statistics panel with performance metrics."""
        h, w = frame.shape[:2]

        # Position: bottom-left
        panel_w = 200
        panel_h = 100
        panel_x = 15
        panel_y = h - panel_h - 15

        self.draw_glass_panel(frame, panel_x, panel_y, panel_w, panel_h, alpha=0.75)

        # Title
        cv2.putText(frame, "STATISTICS", (panel_x + 15, panel_y + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 175, 170), 1, cv2.LINE_AA)

        # Stats lines
        stats = [
            (f"FPS: {fps:.1f}", self.get_fps_color(fps)),
            (f"Avg Confidence: {avg_confidence * 100:.1f}%",
             self.colors.get('Happy', (200, 200, 200)) if avg_confidence > 0.6 else (200, 200, 100)),
            (f"Faces: {faces_detected}", (200, 200, 200)),
            (f"Total Frames: {self.total_frames}", (180, 180, 200)),
        ]

        for i, (text, color) in enumerate(stats):
            y_pos = panel_y + 42 + i * 16
            cv2.putText(frame, text, (panel_x + 15, y_pos),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)

    def get_fps_color(self, fps):
        """Get color based on FPS value."""
        if fps >= 25:
            return (80, 220, 80)  # Green
        elif fps >= 15:
            return (50, 200, 255)  # Orange
        else:
            return (60, 60, 255)  # Red

    def draw_settings_indicator(self, frame):
        """Draw current settings indicators."""
        h, w = frame.shape[:2]

        # Position: top-left, below status panel
        panel_w = 200
        panel_h = 60
        panel_x = 15
        panel_y = 85

        self.draw_glass_panel(frame, panel_x, panel_y, panel_w, panel_h, alpha=0.7)

        # Settings title
        cv2.putText(frame, "SETTINGS", (panel_x + 15, panel_y + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 170), 1, cv2.LINE_AA)

        # Settings indicators
        settings = []
        if self.tta_enabled:
            settings.append(("TTA", True))
        else:
            settings.append(("TTA", False))

        if self.smoothing_enabled:
            settings.append(("Smooth", True))
        else:
            settings.append(("Smooth", False))

        if self.recording:
            settings.append(("REC", True))
        else:
            settings.append(("REC", False))

        conf_text = f"Thresh: {self.confidence_threshold:.2f}"
        settings.append((conf_text, True))

        for i, (text, is_active) in enumerate(settings):
            x_pos = panel_x + 15 + i * 45
            y_pos = panel_y + 38

            color = (80, 220, 80) if is_active else (100, 100, 120)
            cv2.putText(frame, text, (x_pos, y_pos),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1, cv2.LINE_AA)

    def draw_recording_indicator(self, frame):
        """Draw recording indicator."""
        if not self.recording:
            return

        h, w = frame.shape[:2]

        # Pulsing red dot
        pulse = int(6 + 3 * np.sin(self.frame_count * 0.2))

        # Position: top-right
        cv2.circle(frame, (w - 40, 40), pulse, (60, 60, 255), -1)
        cv2.putText(frame, "REC", (w - 80, 44),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (60, 60, 255), 1, cv2.LINE_AA)

    def draw_screenshot_notification(self, frame):
        """Draw screenshot saved notification (brief flash)."""
        if not hasattr(self, 'screenshot_flash'):
            return

        if self.screenshot_flash > 0:
            h, w = frame.shape[:2]
            alpha = self.screenshot_flash / 30.0  # 30 frames flash
            overlay = frame.copy()
            cv2.putText(overlay, "Screenshot Saved!", (w // 2 - 100, h // 2),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
            self.screenshot_flash -= 1
        else:
            if hasattr(self, 'screenshot_flash'):
                delattr(self, 'screenshot_flash')

    def run(self):
        """Main detection loop."""
        try:
            print("\n" + "=" * 60)
            print("  MoodLens Real-time Emotion Detection - Premium Edition")
            print("  TTA + CLAHE + Temporal Smoothing enabled")
            print("=" * 60)
            print("\nControls:")
            print("  Q / ESC : Quit")
            print("  SPACE   : Pause / Resume")
            print("=" * 60)

            self.load_model()
            self.load_face_detector()
            self.initialize_camera()

            paused = False
            fps_counter = 0
            fps_start = time.time()
            fps = 0.0
            current_emotion = None
            current_confidence = 0.0
            current_predictions = np.zeros(7)

            while True:
                if not paused:
                    ret, frame = self.cap.read()
                    if not ret:
                        print("Failed to read frame")
                        break

                    frame = cv2.flip(frame, 1)
                    self.frame_count += 1

                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

                    faces = self.face_cascade.detectMultiScale(
                        gray,
                        scaleFactor=1.1,
                        minNeighbors=5,
                        minSize=(30, 30)
                    )

                    for (x, y, w, h) in faces:
                        face_roi = gray[y:y+h, x:x+w]
                        if face_roi.size == 0:
                            continue

                        # TTA prediction (accuracy boost)
                        raw_predictions = self.predict_with_tta(face_roi)

                        # Temporal smoothing (stability boost)
                        smoothed = self.smooth_predictions(raw_predictions)

                        emotion_idx = np.argmax(smoothed)
                        current_emotion = self.emotion_labels[emotion_idx]
                        current_confidence = smoothed[emotion_idx]
                        current_predictions = smoothed

                        # Premium face box
                        self.draw_face_box_premium(frame, x, y, w, h,
                                                   current_emotion, current_confidence)

                    # FPS calculation
                    fps_counter += 1
                    elapsed = time.time() - fps_start
                    if elapsed >= 1.0:
                        fps = fps_counter / elapsed
                        fps_counter = 0
                        fps_start = time.time()

                    # Draw HUD
                    self.draw_hud(frame, current_predictions,
                                  current_emotion, current_confidence, fps)

                else:
                    # Paused overlay
                    overlay = frame.copy()
                    cv2.rectangle(overlay, (0, 0), (frame.shape[1], frame.shape[0]),
                                  (0, 0, 0), -1)
                    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

                    cv2.putText(frame, "PAUSED",
                                (frame.shape[1] // 2 - 80, frame.shape[0] // 2),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (50, 220, 255), 3, cv2.LINE_AA)

                cv2.imshow('MoodLens', frame)

                key = cv2.waitKey(1) & 0xFF
                if key in [ord('q'), ord('Q'), 27]:
                    break
                elif key == ord(' '):
                    paused = not paused

            print("\nShutting down...")
            self.cleanup()

        except KeyboardInterrupt:
            print("\n[INFO] Interrupted")
            self.cleanup()
        except Exception as e:
            print(f"\n[ERROR] {e}")
            import traceback
            traceback.print_exc()
            self.cleanup()
            sys.exit(1)

    def cleanup(self):
        """Clean up resources."""
        if self.cap is not None:
            self.cap.release()
        cv2.destroyAllWindows()
        print("Resources cleaned up.")


def main():
    """Entry point."""
    detector = RealTimeEmotionDetector()

    try:
        detector.run()
    except FileNotFoundError as e:
        print(f"[ERROR] {e}")
        sys.exit(1)
    except RuntimeError as e:
        print(f"[ERROR] {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()

