
"""
edge_ai/train.py

Memory-conscious MobileNetV3-Small training pipeline
for the IoT-Based Intelligent Crop Disease Early Warning System.

Features:
- Two-stage transfer learning
- Class-weighted training
- Memory-conscious batch size
- TensorFlow CPU thread limits
- Best-model checkpoints
- BackupAndRestore recovery
- Early stopping
- INT8 TensorFlow Lite export
"""

import argparse
import json
import os
import sys

import numpy as np

# Add project root to Python path.
PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)
sys.path.insert(0, PROJECT_ROOT)

import config
from edge_ai.model import build_model


# ---------------------------------------------------------
# PATHS
# ---------------------------------------------------------

MODEL_DIR = os.path.join(PROJECT_ROOT, "models")
BACKUP_DIR = os.path.join(MODEL_DIR, "training_backup")
LOG_DIR = os.path.join(PROJECT_ROOT, "logs")

KERAS_PATH = os.path.join(
    MODEL_DIR, "crop_disease_model.keras"
)

CLASS_NAMES_PATH = os.path.join(
    MODEL_DIR, "class_names.json"
)


# ---------------------------------------------------------
# TENSORFLOW RESOURCE SETTINGS
# ---------------------------------------------------------

def configure_tensorflow(tf):
    """Limit CPU thread usage to reduce resource pressure."""

    try:
        tf.config.threading.set_intra_op_parallelism_threads(2)
        tf.config.threading.set_inter_op_parallelism_threads(2)

        print("TensorFlow CPU threads limited to 2.")

    except RuntimeError as error:
        print(f"TensorFlow threading configuration: {error}")


# ---------------------------------------------------------
# DATA GENERATORS
# ---------------------------------------------------------

def get_data_generators(data_dir, batch_size=4):

    import tensorflow as tf

    train_path = os.path.join(data_dir, "train")
    val_path = os.path.join(data_dir, "val")

    if not os.path.isdir(train_path):
        raise FileNotFoundError(
            f"Training directory not found: {train_path}"
        )

    if not os.path.isdir(val_path):
        raise FileNotFoundError(
            f"Validation directory not found: {val_path}"
        )

    train_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
        rotation_range=20,
        width_shift_range=0.08,
        height_shift_range=0.08,
        horizontal_flip=True,
        zoom_range=0.10,
        brightness_range=(0.85, 1.15),
    )

    val_datagen = tf.keras.preprocessing.image.ImageDataGenerator()

    train_gen = train_datagen.flow_from_directory(
        train_path,
        target_size=config.IMAGE_SIZE,
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=True,
        seed=42,
    )

    val_gen = val_datagen.flow_from_directory(
        val_path,
        target_size=config.IMAGE_SIZE,
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=False,
    )

    if train_gen.num_classes != val_gen.num_classes:
        raise ValueError(
            "Training and validation class counts do not match."
        )

    if train_gen.class_indices != val_gen.class_indices:
        raise ValueError(
            "Training and validation class orders do not match."
        )

    return train_gen, val_gen


# ---------------------------------------------------------
# CLASS WEIGHTS
# ---------------------------------------------------------

def calculate_class_weights(train_gen):

    class_counts = np.bincount(
        train_gen.classes,
        minlength=train_gen.num_classes
    )

    total_images = len(train_gen.classes)
    num_classes = train_gen.num_classes

    class_weights = {}

    for index, count in enumerate(class_counts):

        if count == 0:
            raise ValueError(
                f"Class index {index} has no training images."
            )

        class_weights[index] = (
            total_images / (num_classes * count)
        )

    print("\nTraining image counts:")

    for class_name, class_index in train_gen.class_indices.items():
        print(
            f"{class_name}: {class_counts[class_index]} images"
        )

    print("\nClass weights:")
    print(class_weights)

    return class_weights


# ---------------------------------------------------------
# SAVE CLASS NAMES
# ---------------------------------------------------------

def save_class_names(train_gen):

    class_names = [None] * train_gen.num_classes

    for class_name, class_index in train_gen.class_indices.items():
        class_names[class_index] = class_name

    os.makedirs(MODEL_DIR, exist_ok=True)

    with open(
        CLASS_NAMES_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(class_names, file, indent=4)

    print(f"\nClass names saved: {CLASS_NAMES_PATH}")

    return class_names


# ---------------------------------------------------------
# TRAINING CALLBACKS
# ---------------------------------------------------------

def create_callbacks(tf, stage_name):

    stage_dir = os.path.join(
        MODEL_DIR,
        "checkpoints"
    )

    os.makedirs(stage_dir, exist_ok=True)

    os.makedirs(BACKUP_DIR, exist_ok=True)

    checkpoint_path = os.path.join(
        stage_dir,
        f"{stage_name}_best.weights.h5"
    )

    backup_path = os.path.join(
        BACKUP_DIR,
        stage_name
    )

    callbacks = [

        tf.keras.callbacks.ModelCheckpoint(
            filepath=checkpoint_path,
            monitor="val_loss",
            save_best_only=True,
            save_weights_only=True,
            verbose=1,
        ),

        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),

        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            patience=3,
            factor=0.5,
            min_lr=1e-7,
            verbose=1,
        ),

        tf.keras.callbacks.TerminateOnNaN(),

        tf.keras.callbacks.CSVLogger(
            os.path.join(
                LOG_DIR,
                f"{stage_name}_training.csv"
            ),
            append=True,
        ),

        tf.keras.callbacks.BackupAndRestore(
            backup_dir=backup_path,
            save_freq="epoch",
        ),
    ]

    return callbacks, checkpoint_path


# ---------------------------------------------------------
# TRAINING STAGE
# ---------------------------------------------------------

def train_stage(
    model,
    train_gen,
    val_gen,
    class_weights,
    callbacks,
    epochs,
    stage_name,
):

    print("\n" + "=" * 55)
    print(f"STARTING {stage_name.upper()}")
    print("=" * 55)

    model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=epochs,
        callbacks=callbacks,
        class_weight=class_weights,
        verbose=1,
    )

    print(f"\n{stage_name} completed.")

    return model


# ---------------------------------------------------------
# TFLITE INT8 EXPORT
# ---------------------------------------------------------

def quantize_and_export(model, output_path, val_gen):

    import tensorflow as tf

    print("\nStarting INT8 TensorFlow Lite conversion...")

    converter = tf.lite.TFLiteConverter.from_keras_model(
        model
    )

    converter.optimizations = [
        tf.lite.Optimize.DEFAULT
    ]

    def representative_dataset():

        val_gen.reset()

        samples_used = 0
        max_samples = min(100, val_gen.samples)

        while samples_used < max_samples:

            images, _ = next(val_gen)

            for image in images:

                if samples_used >= max_samples:
                    break

                # MobileNetV3 built-in preprocessing expects
                # pixel values in the 0-255 range.
                image = image.astype(np.float32)

                yield [
                    np.expand_dims(image, axis=0)
                ]

                samples_used += 1

        val_gen.reset()

    converter.representative_dataset = representative_dataset

    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS_INT8
    ]

    converter.inference_input_type = tf.uint8
    converter.inference_output_type = tf.uint8

    tflite_model = converter.convert()

    os.makedirs(
        os.path.dirname(output_path),
        exist_ok=True
    )

    with open(output_path, "wb") as file:
        file.write(tflite_model)

    print("\nTensorFlow Lite export successful.")

    print(f"Output: {output_path}")

    print(
        f"Model size: "
        f"{len(tflite_model) / (1024 * 1024):.2f} MB"
    )


# ---------------------------------------------------------
# MAIN TRAINING PIPELINE
# ---------------------------------------------------------

def main():

    import tensorflow as tf

    parser = argparse.ArgumentParser(
        description=(
            "Train MobileNetV3-Small for crop disease "
            "classification."
        )
    )

    parser.add_argument(
        "--data_dir",
        type=str,
        default="data",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=20,
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--fine_tune_epochs",
        type=int,
        default=10,
    )

    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError(
            "Epochs and batch size must be at least 1."
        )

    if args.fine_tune_epochs < 0:
        raise ValueError(
            "Fine-tuning epochs cannot be negative."
        )

    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)

    configure_tensorflow(tf)

    print("\nCrop Disease Model Training")
    print("-" * 45)
    print(f"Batch size: {args.batch_size}")
    print(f"Stage 1 epochs: {args.epochs}")
    print(f"Stage 2 epochs: {args.fine_tune_epochs}")
    print(f"Image size: {config.IMAGE_SIZE}")

    # -----------------------------------------------------
    # Load dataset
    # -----------------------------------------------------

    train_gen, val_gen = get_data_generators(
        args.data_dir,
        args.batch_size
    )

    num_classes = train_gen.num_classes

    print(f"\nNumber of classes: {num_classes}")
    print("Class mapping:")
    print(train_gen.class_indices)

    save_class_names(train_gen)

    class_weights = calculate_class_weights(
        train_gen
    )

    # -----------------------------------------------------
    # Build model
    # -----------------------------------------------------

    print("\nBuilding MobileNetV3-Small...")

    model = build_model(
        num_classes=num_classes,
        fine_tune=False
    )

    print("\nModel created successfully.")

    # -----------------------------------------------------
    # Stage 1: Feature extraction
    # -----------------------------------------------------

    stage1_callbacks, stage1_checkpoint = create_callbacks(
        tf,
        "stage1"
    )

    model = train_stage(
        model=model,
        train_gen=train_gen,
        val_gen=val_gen,
        class_weights=class_weights,
        callbacks=stage1_callbacks,
        epochs=args.epochs,
        stage_name="Stage 1 - Feature Extraction",
    )

    if os.path.exists(stage1_checkpoint):

        print("\nLoading best Stage 1 weights...")

        model.load_weights(stage1_checkpoint)

    # -----------------------------------------------------
    # Stage 2: Fine-tuning
    # -----------------------------------------------------

    if args.fine_tune_epochs > 0:

        print("\nPreparing MobileNetV3-Small for fine-tuning...")

        backbone = model.get_layer(
            "mobilenetv3_backbone"
        )

        backbone.trainable = True

        # Freeze Batch Normalization layers.
        for layer in backbone.layers:

            if isinstance(
                layer,
                tf.keras.layers.BatchNormalization
            ):

                layer.trainable = False

        model.compile(
            optimizer=tf.keras.optimizers.Adam(
                learning_rate=1e-5
            ),

            loss=tf.keras.losses.CategoricalCrossentropy(
                label_smoothing=0.1
            ),

            metrics=["accuracy"],
        )

        stage2_callbacks, stage2_checkpoint = create_callbacks(
            tf,
            "stage2"
        )

        model = train_stage(
            model=model,
            train_gen=train_gen,
            val_gen=val_gen,
            class_weights=class_weights,
            callbacks=stage2_callbacks,
            epochs=args.fine_tune_epochs,
            stage_name="Stage 2 - Fine Tuning",
        )

        if os.path.exists(stage2_checkpoint):

            print("\nLoading best Stage 2 weights...")

            model.load_weights(stage2_checkpoint)

    # -----------------------------------------------------
    # Save final Keras model
    # -----------------------------------------------------

    print("\nSaving final Keras model...")

    model.save(KERAS_PATH)

    print(f"Keras model saved: {KERAS_PATH}")

    # -----------------------------------------------------
    # Export INT8 TFLite model
    # -----------------------------------------------------

    print("\nExporting TensorFlow Lite model...")

    quantize_and_export(
        model=model,
        output_path=config.MODEL_PATH,
        val_gen=val_gen,
    )

    print("\n" + "=" * 55)
    print("TRAINING AND EXPORT COMPLETED SUCCESSFULLY")
    print("=" * 55)

    print(f"Keras model: {KERAS_PATH}")
    print(f"TFLite model: {config.MODEL_PATH}")
    print(f"Class names: {CLASS_NAMES_PATH}")


if __name__ == "__main__":

    try:
        main()

    except KeyboardInterrupt:

        print(
            "\nTraining interrupted. "
            "The latest epoch backup may be available "
            "for recovery on the next run."
        )

        raise

    except Exception as error:

        print("\nTRAINING FAILED:")
        print(f"{type(error).__name__}: {error}")

        raise
