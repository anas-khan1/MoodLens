"""
MoodLens Training Script v2.
Targets 70%+ validation accuracy on FER-2013.
"""

import os
import sys
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator

tf.get_logger().setLevel("ERROR")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
tf.random.set_seed(42)
np.random.seed(42)

EMOTION_FOLDERS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
EMOTION_LABELS = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]


def se_block(x, ratio=16):
    """Squeeze-and-excitation channel attention block."""
    filters = x.shape[-1]
    se = layers.GlobalAveragePooling2D()(x)
    se = layers.Dense(max(filters // ratio, 4), activation="relu")(se)
    se = layers.Dense(filters, activation="sigmoid")(se)
    se = layers.Reshape((1, 1, filters))(se)
    return layers.Multiply()([x, se])


def residual_block(x, filters, strides=1, use_se=True):
    """Residual block with optional squeeze-and-excitation."""
    shortcut = x

    y = layers.Conv2D(filters, 3, padding="same", strides=strides, kernel_initializer="he_normal")(x)
    y = layers.BatchNormalization()(y)
    y = layers.Activation("relu")(y)

    y = layers.Conv2D(filters, 3, padding="same", kernel_initializer="he_normal")(y)
    y = layers.BatchNormalization()(y)

    if use_se:
        y = se_block(y)

    if strides != 1 or shortcut.shape[-1] != filters:
        shortcut = layers.Conv2D(filters, 1, strides=strides, kernel_initializer="he_normal")(shortcut)
        shortcut = layers.BatchNormalization()(shortcut)

    y = layers.Add()([y, shortcut])
    y = layers.Activation("relu")(y)
    return y


def build_model(input_shape=(48, 48, 1), num_classes=7):
    """Build MoodLens v2 model."""
    inputs = keras.Input(shape=input_shape)

    x = layers.Conv2D(64, 3, padding="same", kernel_initializer="he_normal")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    x = residual_block(x, 64)
    x = residual_block(x, 64)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Dropout(0.25)(x)

    x = residual_block(x, 128)
    x = residual_block(x, 128)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Dropout(0.25)(x)

    x = residual_block(x, 256)
    x = residual_block(x, 256)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Dropout(0.30)(x)

    x = residual_block(x, 512)
    x = residual_block(x, 512)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Dropout(0.30)(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(512, kernel_initializer="he_normal")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.50)(x)

    x = layers.Dense(256, kernel_initializer="he_normal")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.40)(x)

    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return keras.Model(inputs=inputs, outputs=outputs, name="MoodLensCNN_v2")


def prepare_generators(data_dir, batch_size):
    """Prepare training and validation generators."""
    train_dir = data_dir / "train"
    test_dir = data_dir / "test"

    if not train_dir.exists() or not test_dir.exists():
        raise FileNotFoundError("Dataset not found at data/fer2013/{train,test}")

    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        rotation_range=20,
        zoom_range=0.20,
        width_shift_range=0.20,
        height_shift_range=0.20,
        shear_range=0.15,
        horizontal_flip=True,
        brightness_range=[0.8, 1.2],
        fill_mode="nearest",
    )
    val_datagen = ImageDataGenerator(rescale=1.0 / 255.0)

    train_gen = train_datagen.flow_from_directory(
        str(train_dir),
        target_size=(48, 48),
        color_mode="grayscale",
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=True,
        seed=42,
        classes=EMOTION_FOLDERS,
    )
    val_gen = val_datagen.flow_from_directory(
        str(test_dir),
        target_size=(48, 48),
        color_mode="grayscale",
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=False,
        classes=EMOTION_FOLDERS,
    )
    return train_gen, val_gen


def compute_class_weights(classes):
    """Compute balanced class weights from generator classes."""
    class_counts = np.bincount(classes, minlength=len(EMOTION_FOLDERS))
    total = class_counts.sum()
    weights = {}
    for idx, count in enumerate(class_counts):
        if count == 0:
            weights[idx] = 1.0
        else:
            weights[idx] = total / (len(class_counts) * count)
    return class_counts, weights


def train(
    data_dir="data/fer2013",
    batch_size=64,
    epochs=100,
    initial_lr=1e-3,
    model_save="models/emotion_model.h5",
    best_save="models/best_model.keras",
):
    """Train MoodLens v2 model and evaluate on test split."""
    data_path = Path(data_dir)
    Path(model_save).parent.mkdir(parents=True, exist_ok=True)
    Path(best_save).parent.mkdir(parents=True, exist_ok=True)
    train_gen, val_gen = prepare_generators(data_path, batch_size=batch_size)

    print("=" * 60)
    print("  Building MoodLens v2 model")
    print("=" * 60)
    model = build_model()
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=initial_lr),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
        metrics=["accuracy"],
    )
    print(f"  Parameters: {model.count_params():,}")

    class_counts, class_weights = compute_class_weights(train_gen.classes)
    print("\n" + "=" * 60)
    print("  Class Weights")
    print("=" * 60)
    for idx, label in enumerate(EMOTION_LABELS):
        print(f"  {label:>10s}: n={class_counts[idx]:5d}  weight={class_weights[idx]:.3f}")

    callbacks = [
        EarlyStopping(monitor="val_accuracy", patience=25, restore_best_weights=True, verbose=1),
        ModelCheckpoint(filepath=best_save, monitor="val_accuracy", save_best_only=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=7, min_lr=1e-6, verbose=1),
    ]

    steps_per_epoch = max(1, train_gen.samples // batch_size)
    validation_steps = max(1, val_gen.samples // batch_size)

    print("\n" + "=" * 60)
    print("  Starting Training")
    print("=" * 60)
    print(f"  Epochs: {epochs}")
    print(f"  Steps per epoch: {steps_per_epoch}")
    print(f"  Validation steps: {validation_steps}")

    start = time.time()
    model.fit(
        train_gen,
        steps_per_epoch=steps_per_epoch,
        validation_data=val_gen,
        validation_steps=validation_steps,
        epochs=epochs,
        callbacks=callbacks,
        class_weight=class_weights,
        verbose=1,
    )
    elapsed = time.time() - start
    print(f"\n  Training finished in {elapsed / 60:.1f} minutes")

    model.save(model_save)
    print(f"  Final model -> {model_save}")
    print(f"  Best model  -> {best_save}")

    print("\n" + "=" * 60)
    print("  Test Set Evaluation")
    print("=" * 60)
    val_gen.reset()
    test_loss, test_acc = model.evaluate(val_gen, verbose=1)
    print(f"\n  Test Loss: {test_loss:.4f}")
    print(f"  Test Accuracy: {test_acc:.4f} ({test_acc * 100:.2f}%)")

    val_gen.reset()
    y_pred_probs = model.predict(val_gen, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = val_gen.classes

    print("\n  Classification Report:\n")
    print(
        classification_report(
            y_true,
            y_pred,
            target_names=EMOTION_LABELS,
            digits=4,
            zero_division=0,
        )
    )

    print("  Per-Class Accuracy:")
    for idx, label in enumerate(EMOTION_LABELS):
        mask = y_true == idx
        if mask.sum() > 0:
            acc = (y_pred[mask] == idx).sum() / mask.sum() * 100.0
            print(f"  {label:>10s}: {acc:5.2f}%")

    return model, float(test_acc)


if __name__ == "__main__":
    try:
        _, accuracy = train()
        print("\n" + "=" * 60)
        print("  Training Complete")
        print("=" * 60)
        print(f"  Final Test Accuracy: {accuracy:.2%}")

        if accuracy >= 0.70:
            print("  [OK] 70%+ target achieved")
        elif accuracy >= 0.65:
            print("  [INFO] Close to target. Consider more epochs.")
        else:
            print("  [WARN] Below target. Check data pipeline or hyperparameters.")
    except Exception as exc:
        print(f"\n[ERROR] Training failed: {exc}")
        import traceback

        traceback.print_exc()
        sys.exit(1)
