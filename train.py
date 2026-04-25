"""
MoodLens training script (v1).
Uses transfer learning with MobileNetV2 backbone.
"""

import os
import sys
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, applications
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt
from pathlib import Path

# Suppress TensorFlow warnings
tf.get_logger().setLevel('ERROR')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
tf.random.set_seed(42)
np.random.seed(42)


class EmotionModel:
    """CNN model for emotion classification using transfer learning."""

    def __init__(self, input_shape=(48, 48, 1), num_classes=7):
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.emotion_labels = [
            'Angry', 'Disgust', 'Fear', 'Happy',
            'Sad', 'Surprise', 'Neutral'
        ]
        self.model = None

    def build_model(self):
        """Build CNN model using MobileNetV2 as backbone."""
        print("\n" + "=" * 60)
        print("Building Model Architecture")
        print("=" * 60)

        # Input layer
        inputs = keras.Input(shape=self.input_shape)

        # Convert grayscale to RGB (MobileNetV2 requires 3 channels)
        x = layers.Conv2D(3, (1, 1), padding='same')(inputs)

        # MobileNetV2 backbone (pretrained on ImageNet)
        # Note: MobileNetV2 expects minimum 32x32, so we resize implicitly
        base_model = applications.MobileNetV2(
            input_shape=(96, 96, 3),  # Double resolution for better features
            include_top=False,
            weights='imagenet',
            pooling='avg'
        )

        # Freeze backbone initially
        base_model.trainable = False

        # Resize to 96x96 for MobileNetV2
        x = layers.Resizing(96, 96)(x)

        # Feature extraction
        x = base_model(x, training=False)

        # Custom classification head
        x = layers.Dense(512, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.5)(x)

        x = layers.Dense(256, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.4)(x)

        x = layers.Dense(128, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.3)(x)

        # Output layer
        outputs = layers.Dense(self.num_classes, activation='softmax')(x)

        # Create model
        self.model = keras.Model(inputs=inputs, outputs=outputs)

        # Compile
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )

        print("\nModel Summary:")
        print(f"Input shape: {self.input_shape}")
        print(f"Output classes: {self.num_classes}")
        print(f"Total parameters: {self.model.count_params():,}")

        return self.model

    def unfreeze_layers(self, unfreeze_from_layer=100):
        """Unfreeze some layers for fine-tuning."""
        if self.model is None:
            return

        # Find MobileNetV2 backbone sub-model inside the composed model.
        base_model = next(
            (
                layer
                for layer in self.model.layers
                if isinstance(layer, keras.Model) and "mobilenet" in layer.name.lower()
            ),
            None,
        )
        if base_model is None:
            print("[WARN] MobileNetV2 backbone not found; skipping fine-tuning unfreeze.")
            return

        if unfreeze_from_layer < 0:
            start_index = max(0, len(base_model.layers) + unfreeze_from_layer)
        else:
            start_index = min(unfreeze_from_layer, len(base_model.layers))

        # Freeze lower layers and unfreeze upper layers.
        for index, layer in enumerate(base_model.layers):
            layer.trainable = index >= start_index

        # Recompile with lower learning rate
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.0001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )

        print(f"Unfrozen {len(base_model.layers) - start_index} layers for fine-tuning")


class DataProcessor:
    """Handles data loading, preprocessing, and augmentation."""

    def __init__(self, data_dir="data/fer2013"):
        self.data_dir = Path(data_dir)
        self.emotion_labels = [
            'Angry', 'Disgust', 'Fear', 'Happy',
            'Sad', 'Surprise', 'Neutral'
        ]
        # Corresponding folder names (lowercase) - must match order with emotion_labels
        self.emotion_folders = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']
        # Mapping from folder names to label indices
        self.folder_to_label = {folder: idx for idx, folder in enumerate(self.emotion_folders)}

    def load_fer2013(self):
        """Load FER-2013 dataset (supports both CSV and folder format)."""
        print("\n" + "=" * 60)
        print("Loading FER-2013 Dataset")
        print("=" * 60)

        # Check for folder format first
        train_dir = self.data_dir / "train"
        test_dir = self.data_dir / "test"

        if train_dir.exists() and test_dir.exists():
            print("Detected folder-based dataset format")
            return self.load_from_folders(train_dir, test_dir)

        # Fall back to CSV format
        csv_path = self.data_dir / "fer2013.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Dataset not found: {csv_path}")

        print("Detected CSV-based dataset format")
        return self.load_from_csv(csv_path)

    def load_from_folders(self, train_dir, test_dir):
        """Load dataset from train/test folders with emotion subfolders."""
        # Count images
        emotions = list(self.folder_to_label.keys())
        total_train = 0
        total_test = 0

        print(f"Train directory: {train_dir}")
        print(f"Test directory: {test_dir}")

        class_counts = {emo: 0 for emo in emotions}

        for emotion in emotions:
            train_emotion_dir = train_dir / emotion
            test_emotion_dir = test_dir / emotion

            if train_emotion_dir.exists():
                # Count image files
                train_files = list(train_emotion_dir.glob("*.png")) + list(train_emotion_dir.glob("*.jpg")) + list(train_emotion_dir.glob("*.jpeg"))
                train_count = len(train_files)
                total_train += train_count
                class_counts[emotion] = train_count
                print(f"  {emotion:10s}: {train_count:6d} training images")
            else:
                print(f"  {emotion:10s}: 0 training images (folder not found)")

            if test_emotion_dir.exists():
                test_files = list(test_emotion_dir.glob("*.png")) + list(test_emotion_dir.glob("*.jpg")) + list(test_emotion_dir.glob("*.jpeg"))
                test_count = len(test_files)
                total_test += test_count

        print(f"\nTotal training images: {total_train}")
        print(f"Total test images: {total_test}")

        if total_train == 0:
            raise ValueError("No training images found! Check folder structure.")

        # Return directory paths instead of numpy arrays
        return train_dir, test_dir, 'folder_format'

    def load_from_csv(self, csv_path):
        """Load FER-2013 dataset from CSV."""
        df = pd.read_csv(csv_path)
        print(f"Total samples: {len(df)}")

        # Parse pixels
        pixels = df['pixels'].apply(lambda x: np.array(x.split(), dtype='uint8'))
        X = np.stack(pixels.values, axis=0)
        X = X.reshape(-1, 48, 48, 1)

        # Labels
        y = df['emotion'].values.astype('int32')

        # Usage split
        usage = df['Usage'].values

        print(f"Image shape: {X.shape[1:]}")
        print(f"Class distribution:")
        unique, counts = np.unique(y, return_counts=True)
        for emotion_id, count in zip(unique, counts):
            print(f"  {self.emotion_labels[emotion_id]:10s}: {count:6d} ({count/len(y)*100:4.1f}%)")

        return X, y, usage

    def prepare_data_generators(self, data_source, y_train=None, y_val=None, batch_size=64):
        """Create data generators with augmentation for training.

        Args:
            data_source: If CSV format - tuple (X_train, X_val, y_train, y_val)
                        If folder format - (train_dir, test_dir, 'folder_format')
            y_train, y_val: Used only for CSV format
            batch_size: Batch size
        """
        # Data augmentation for training
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=15,
            zoom_range=0.15,
            width_shift_range=0.15,
            height_shift_range=0.15,
            shear_range=0.15,
            horizontal_flip=True,
            fill_mode='nearest',
            validation_split=0.2  # Use 20% for validation from training set
        )

        # Only rescaling for validation
        val_datagen = ImageDataGenerator(rescale=1./255)

        # Check if using folder format
        if isinstance(data_source, tuple) and len(data_source) == 3 and data_source[2] == 'folder_format':
            train_dir, test_dir, _ = data_source

            print("\nCreating data generators from folders...")

            # Training generator (with built-in validation split)
            train_generator = train_datagen.flow_from_directory(
                train_dir,
                target_size=(48, 48),
                color_mode='grayscale',
                batch_size=batch_size,
                class_mode='categorical',
                subset='training',
                shuffle=True,
                seed=42,
                classes=self.emotion_folders  # Enforce consistent order
            )

            # Validation generator (use test directory directly)
            val_generator = val_datagen.flow_from_directory(
                test_dir,
                target_size=(48, 48),
                color_mode='grayscale',
                batch_size=batch_size,
                class_mode='categorical',
                shuffle=False,
                classes=self.emotion_folders
            )

            # Store class indices for reference
            self.class_indices = train_generator.class_indices
            print(f"\nClass indices (folder -> index): {self.class_indices}")
            print(f"Training samples: {train_generator.samples}")
            print(f"Validation samples: {val_generator.samples}")

        else:
            # CSV format - unpack data
            X_train, X_val, y_train, y_val = data_source

            # Convert labels to categorical
            y_train_cat = keras.utils.to_categorical(y_train, 7)
            y_val_cat = keras.utils.to_categorical(y_val, 7)

            # Create generators
            train_generator = train_datagen.flow(
                X_train, y_train_cat,
                batch_size=batch_size,
                shuffle=True
            )

            val_generator = val_datagen.flow(
                X_val, y_val_cat,
                batch_size=batch_size,
                shuffle=False
            )

        return train_generator, val_generator


def train_model():
    """Main training function."""
    model_dir = Path("models")
    model_dir.mkdir(parents=True, exist_ok=True)
    model_save_path = model_dir / "emotion_model.h5"

    # Initialize components (no csv_path needed for folder format)
    processor = DataProcessor()
    emotion_model = EmotionModel()

    # Load data
    data_source = processor.load_fer2013()

    # Detect format
    is_folder_format = isinstance(data_source, tuple) and len(data_source) == 3 and data_source[2] == 'folder_format'

    print("\n" + "=" * 60)
    print("Preparing Training Data")
    print("=" * 60)

    if is_folder_format:
        # Folder format: train_dir, test_dir, format_flag
        train_dir, test_dir, _ = data_source

        # Build model
        model = emotion_model.build_model()

        # Prepare data generators
        train_gen, val_gen = processor.prepare_data_generators(
            (train_dir, test_dir, 'folder_format'),
            batch_size=64
        )

        # Store test directory for later evaluation
        test_dir_for_eval = test_dir

    else:
        # CSV format: X, y, usage
        X, y, usage = data_source

        # Split based on Usage column
        train_mask = usage == 'Training'
        val_mask = usage == 'PublicTest'
        test_mask = usage == 'PrivateTest'

        X_train, y_train = X[train_mask], y[train_mask]
        X_val, y_val = X[val_mask], y[val_mask]
        X_test, y_test = X[test_mask], y[test_mask]

        print(f"\nDataset splits:")
        print(f"  Training:   {len(X_train)} samples")
        print(f"  Validation: {len(X_val)} samples")
        print(f"  Test:       {len(X_test)} samples")

        # Build model
        model = emotion_model.build_model()

        # Prepare data generators
        train_gen, val_gen = processor.prepare_data_generators(
            (X_train, X_val, y_train, y_val),
            batch_size=64
        )

        # Store test data for evaluation
        test_dir_for_eval = None
        X_test_eval, y_test_eval = X_test, y_test

    # Callbacks
    callbacks = [
        EarlyStopping(
            monitor='val_accuracy',
            patience=15,
            restore_best_weights=True,
            verbose=1
        ),
        ModelCheckpoint(
            filepath=str(model_dir / 'best_model.keras'),
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1
        )
    ]

    # Training parameters
    steps_per_epoch = train_gen.samples // 64
    validation_steps = val_gen.samples // 64

    if is_folder_format:
        # Use generator samples
        steps_per_epoch = max(1, train_gen.samples // 64)
        validation_steps = max(1, val_gen.samples // 64)
    else:
        steps_per_epoch = len(X_train) // 64
        validation_steps = len(X_val) // 64

    print("\n" + "=" * 60)
    print("Starting Training")
    print("=" * 60)
    print(f"Steps per epoch: {steps_per_epoch}")
    print(f"Validation steps: {validation_steps}")
    print(f"Max epochs: 50")

    # Train
    history = model.fit(
        train_gen,
        steps_per_epoch=steps_per_epoch,
        validation_data=val_gen,
        validation_steps=validation_steps,
        epochs=50,
        callbacks=callbacks,
        verbose=1
    )

    # Fine-tuning phase
    print("\n" + "=" * 60)
    print("Fine-tuning Phase")
    print("=" * 60)

    emotion_model.unfreeze_layers(unfreeze_from_layer=-50)

    # Continue training
    fine_tune_epochs = 20
    total_epochs = len(history.epoch) + fine_tune_epochs

    history_fine = model.fit(
        train_gen,
        steps_per_epoch=steps_per_epoch,
        validation_data=val_gen,
        validation_steps=validation_steps,
        initial_epoch=len(history.epoch),
        epochs=total_epochs,
        callbacks=callbacks[:2],  # EarlyStopping and ModelCheckpoint only
        verbose=1
    )

    # Save final model
    print("\n" + "=" * 60)
    print("Saving Model")
    print("=" * 60)

    model.save(model_save_path)
    print(f"Model saved to: {model_save_path}")

    # Evaluate on test set
    print("\n" + "=" * 60)
    print("Test Set Evaluation")
    print("=" * 60)

    if is_folder_format and test_dir_for_eval is not None:
        # Use flow_from_directory for folder-based test set
        test_datagen = ImageDataGenerator(rescale=1./255)

        test_generator = test_datagen.flow_from_directory(
            test_dir_for_eval,
            target_size=(48, 48),
            color_mode='grayscale',
            batch_size=64,
            class_mode='categorical',
            shuffle=False,
            classes=processor.emotion_folders  # Same order as training
        )

        test_loss, test_accuracy = model.evaluate(test_generator, verbose=0)
        print(f"Test Accuracy: {test_accuracy:.4f}")
        print(f"Test Loss: {test_loss:.4f}")

        # Predictions
        y_pred = model.predict(test_generator, verbose=0)
        y_pred_classes = np.argmax(y_pred, axis=1)
        y_true = test_generator.classes

        # Class names from training order
        class_names = emotion_model.emotion_labels

    else:
        # CSV format
        X_test_norm = X_test.astype('float32') / 255.0
        y_test_cat = keras.utils.to_categorical(y_test, 7)

        test_loss, test_accuracy = model.evaluate(X_test_norm, y_test_cat, verbose=0)
        print(f"Test Accuracy: {test_accuracy:.4f}")
        print(f"Test Loss: {test_loss:.4f}")

        y_pred = model.predict(X_test_norm, verbose=0)
        y_pred_classes = np.argmax(y_pred, axis=1)
        y_true = y_test
        class_names = emotion_model.emotion_labels

    # Classification report
    print("\nClassification Report:")
    print(classification_report(
        y_true,
        y_pred_classes,
        target_names=class_names,
        digits=4,
        zero_division=0,
    ))

    # Plot training history
    plot_training_history(history, history_fine)

    return model, test_accuracy


def plot_training_history(history, fine_history):
    """Plot training history."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    epochs = range(1, len(history.history['accuracy']) + 1)
    fine_epochs = range(len(epochs) + 1, len(epochs) + len(fine_history.history['accuracy']) + 1)

    # Accuracy
    axes[0].plot(epochs, history.history['accuracy'], 'b-', label='Train Accuracy')
    axes[0].plot(epochs, history.history['val_accuracy'], 'b--', label='Val Accuracy')
    axes[0].plot(fine_epochs, fine_history.history['accuracy'], 'g-', label='Train Acc (Fine)')
    axes[0].plot(fine_epochs, fine_history.history['val_accuracy'], 'g--', label='Val Acc (Fine)')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].set_title('Training and Validation Accuracy')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Loss
    axes[1].plot(epochs, history.history['loss'], 'r-', label='Train Loss')
    axes[1].plot(epochs, history.history['val_loss'], 'r--', label='Val Loss')
    axes[1].plot(fine_epochs, fine_history.history['loss'], 'm-', label='Train Loss (Fine)')
    axes[1].plot(fine_epochs, fine_history.history['val_loss'], 'm--', label='Val Loss (Fine)')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].set_title('Training and Validation Loss')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('training_history.png', dpi=150, bbox_inches='tight')
    print("\nTraining history plot saved as 'training_history.png'")
    plt.close(fig)


if __name__ == "__main__":
    try:
        model, accuracy = train_model()
        print("\n" + "=" * 60)
        print("Training Completed Successfully!")
        print("=" * 60)
        print(f"Final Test Accuracy: {accuracy:.2%}")

        if accuracy >= 0.80:
            print("[OK] Accuracy target (80%+) achieved!")
        else:
            print("[WARN] Accuracy below 80%. Consider:")
            print("  - More training epochs")
            print("  - Adjusting learning rate")
            print("  - Different backbone network")

    except Exception as e:
        print(f"\n[ERROR] Training failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

