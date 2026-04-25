"""
MoodLens evaluation script for FER-2013.

Runs baseline evaluation and optional test-time augmentation (TTA)
without retraining the model.
"""

import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report
from tensorflow.keras.utils import to_categorical

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
tf.get_logger().setLevel("ERROR")

EMOTION_FOLDERS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
EMOTION_LABELS = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
VALID_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def resolve_model_path(model_path):
    """Resolve a model path with fallbacks for old/new naming."""
    requested = Path(model_path)
    candidates = [
        requested,
        Path("models") / requested.name,
        Path("models/emotion_model.h5"),
        Path("models/best_model.keras"),
        Path("models/moodlens_model.h5"),
        Path("models/moodlens_model.keras"),
        Path("emotion_model.h5"),
        Path("best_model.keras"),
        Path("moodlens_model.h5"),
        Path("moodlens_model.keras"),
    ]

    seen = set()
    for candidate in candidates:
        key = str(candidate.resolve()) if candidate.exists() else str(candidate)
        if key in seen:
            continue
        seen.add(key)
        if candidate.exists():
            return candidate
    return requested


def load_test_data(test_dir):
    """
    Load FER-style directory data into memory.
    Expected: test_dir/<emotion_name>/*.png
    """
    test_dir = Path(test_dir)
    x_data = []
    y_data = []
    class_counts = {}

    for class_idx, folder in enumerate(EMOTION_FOLDERS):
        folder_path = test_dir / folder
        if not folder_path.exists():
            class_counts[folder] = 0
            continue

        image_paths = [
            p
            for p in folder_path.rglob("*")
            if p.is_file() and p.suffix.lower() in VALID_EXTS
        ]
        class_counts[folder] = len(image_paths)

        for image_path in image_paths:
            image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
            if image is None:
                continue
            image_48 = cv2.resize(image, (48, 48), interpolation=cv2.INTER_AREA)
            x_data.append(image_48.astype("float32") / 255.0)
            y_data.append(class_idx)

    if not x_data:
        raise ValueError("No valid images were found in the provided test directory.")

    x = np.asarray(x_data, dtype=np.float32).reshape(-1, 48, 48, 1)
    y = np.asarray(y_data, dtype=np.int32)
    return x, y, class_counts


def build_tta_batch(image_48x48, clahe):
    """
    Build 8 deterministic augmentations:
    original + flip + 2 gamma shifts + 4 small translations.
    """
    image_uint8 = np.clip(image_48x48 * 255.0, 0, 255).astype("uint8")
    enhanced = clahe.apply(image_uint8)
    augmented = []

    base = enhanced.astype("float32") / 255.0
    augmented.append(base)

    flipped = cv2.flip(enhanced, 1).astype("float32") / 255.0
    augmented.append(flipped)

    for gamma in (0.9, 1.1):
        gamma_img = np.clip(enhanced * gamma, 0, 255).astype("uint8")
        augmented.append(gamma_img.astype("float32") / 255.0)

    height, width = enhanced.shape
    for dx, dy in ((2, 0), (-2, 0), (0, 2), (0, -2)):
        transform = np.float32([[1, 0, dx], [0, 1, dy]])
        shifted = cv2.warpAffine(
            enhanced,
            transform,
            (width, height),
            borderMode=cv2.BORDER_REFLECT_101,
        )
        augmented.append(shifted.astype("float32") / 255.0)

    return np.stack(augmented, axis=0).reshape(-1, 48, 48, 1)


def tta_predict(model, x, batch_size):
    """Run TTA in chunks and return averaged predictions."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    preds = []
    total = len(x)

    for start in range(0, total, batch_size):
        chunk = x[start : start + batch_size]
        tta_batches = [build_tta_batch(image.squeeze(), clahe) for image in chunk]
        stacked = np.concatenate(tta_batches, axis=0)

        chunk_pred = model.predict(stacked, batch_size=max(16, batch_size * 4), verbose=0)
        chunk_pred = chunk_pred.reshape(len(chunk), 8, -1).mean(axis=1)
        preds.append(chunk_pred)

        processed = min(start + len(chunk), total)
        print(f"  Processed {processed}/{total} samples")

    return np.concatenate(preds, axis=0).astype(np.float32)


def evaluate(model_path="models/emotion_model.h5", test_dir="data/fer2013/test", batch_size=64, use_tta=True):
    model_path = resolve_model_path(model_path)
    test_dir = Path(test_dir)

    if not model_path.exists():
        print(f"[ERROR] Model not found: {model_path}")
        sys.exit(1)

    if not test_dir.exists():
        print(f"[ERROR] Test directory not found: {test_dir}")
        print("Expected folder structure: data/fer2013/test/<emotion_name>/*.png")
        sys.exit(1)

    print("=" * 60)
    print("  MoodLens Evaluation")
    print("=" * 60)
    print(f"  Model: {model_path}")
    print(f"  Test directory: {test_dir}")

    model = tf.keras.models.load_model(str(model_path))
    output_width = model.output_shape[-1] if isinstance(model.output_shape, tuple) else None
    if output_width is not None and output_width != len(EMOTION_LABELS):
        print(
            f"[WARN] Model output width is {output_width}, expected {len(EMOTION_LABELS)}. "
            "Evaluation results may be invalid."
        )

    x_test, y_true, class_counts = load_test_data(test_dir)
    y_test_cat = to_categorical(y_true, num_classes=len(EMOTION_LABELS))

    print(f"  Test samples: {len(y_true)}")
    print("  Class distribution:")
    for folder in EMOTION_FOLDERS:
        print(f"    {folder:>8s}: {class_counts.get(folder, 0)}")

    print("=" * 60)
    print("  Baseline (No TTA)")
    print("=" * 60)
    base_loss, base_acc = model.evaluate(x_test, y_test_cat, batch_size=batch_size, verbose=1)
    print(f"\n  Baseline Accuracy: {base_acc * 100:.2f}%")
    print(f"  Baseline Loss:     {base_loss:.4f}")

    tta_acc = None
    if use_tta:
        print("\n" + "=" * 60)
        print("  TTA Evaluation")
        print("=" * 60)
        eval_predictions = tta_predict(model, x_test, batch_size=batch_size)
        y_pred = np.argmax(eval_predictions, axis=1)
        tta_acc = float(np.mean(y_pred == y_true))
        improvement = (tta_acc - base_acc) * 100.0
        print(f"\n  TTA Accuracy: {tta_acc * 100:.2f}%")
        print(f"  Improvement:  {improvement:+.2f}%")
    else:
        eval_predictions = model.predict(x_test, batch_size=batch_size, verbose=1)
        y_pred = np.argmax(eval_predictions, axis=1)

    print("\n" + "=" * 60)
    print("  Classification Report")
    print("=" * 60)
    print(
        classification_report(
            y_true,
            y_pred,
            target_names=EMOTION_LABELS,
            digits=4,
            zero_division=0,
        )
    )

    print("=" * 60)
    print("  Per-Class Accuracy")
    print("=" * 60)
    for class_index, label in enumerate(EMOTION_LABELS):
        class_mask = y_true == class_index
        class_total = int(class_mask.sum())
        if class_total == 0:
            print(f"  {label:>10s}: No samples")
            continue
        class_correct = int((y_pred[class_mask] == class_index).sum())
        class_acc = class_correct / class_total * 100.0
        print(f"  {label:>10s}: {class_correct:4d}/{class_total:4d} = {class_acc:6.2f}%")

    print("=" * 60)
    print("  Summary")
    print("=" * 60)
    print(f"  Baseline Accuracy: {base_acc * 100:.2f}%")
    if tta_acc is not None:
        print(f"  TTA Accuracy:      {tta_acc * 100:.2f}%")
    print(f"  Total samples:     {len(y_true)}")
    print("=" * 60)

    return {
        "baseline_accuracy": float(base_acc),
        "baseline_loss": float(base_loss),
        "tta_accuracy": float(tta_acc) if tta_acc is not None else None,
        "samples": int(len(y_true)),
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate MoodLens model on FER-2013 test split.")
    parser.add_argument("--model", default="models/emotion_model.h5", help="Path to model file.")
    parser.add_argument("--test-dir", default="data/fer2013/test", help="Path to FER-2013 test directory.")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size for evaluation.")
    parser.add_argument("--tta", dest="use_tta", action="store_true", help="Enable TTA (default).")
    parser.add_argument("--no-tta", dest="use_tta", action="store_false", help="Disable TTA for quick evaluation.")
    parser.set_defaults(use_tta=True)
    return parser.parse_args()


if __name__ == "__main__":
    cli_args = parse_args()
    evaluate(
        model_path=cli_args.model,
        test_dir=cli_args.test_dir,
        batch_size=cli_args.batch_size,
        use_tta=cli_args.use_tta,
    )
