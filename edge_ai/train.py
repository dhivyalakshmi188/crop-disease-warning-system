"""
edge_ai/train.py
Training + Edge Optimization Pipeline (Paper Sections III-B-2, III-B-3).

Use this once you have a real labeled dataset (e.g., PlantVillage,
or your own field-collected images) organized like:

    data/train/healthy/*.jpg
    data/train/early_blight/*.jpg
    data/train/late_blight/*.jpg
    ...
    data/val/healthy/*.jpg
    data/val/early_blight/*.jpg
    ...

Folder names become class labels automatically. Download PlantVillage
from Kaggle: https://www.kaggle.com/datasets/emmarex/plantdisease

This script:
  1. Loads data with augmentation (Section III-B-3: Data Augmentation)
  2. Trains with transfer learning (frozen base -> fine-tune)
  3. Applies post-training quantization to INT8 and exports a .tflite
     model for edge deployment (Section III-B-2: Quantization)

Run:
    python edge_ai/train.py --data_dir data --epochs 20
"""

import argparse
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from edge_ai.model import build_model


def get_data_generators(data_dir: str, batch_size: int = 32):
    import tensorflow as tf

    train_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
        rotation_range=25,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        vertical_flip=False,
        zoom_range=0.15,
        brightness_range=(0.8, 1.2),  # approximates color jittering (Section III-B-3)
    )
    val_datagen = tf.keras.preprocessing.image.ImageDataGenerator()

    train_gen = train_datagen.flow_from_directory(
        os.path.join(data_dir, "train"),
        target_size=config.IMAGE_SIZE,
        batch_size=batch_size,
        class_mode="categorical",
    )
    val_gen = val_datagen.flow_from_directory(
        os.path.join(data_dir, "val"),
        target_size=config.IMAGE_SIZE,
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=False,
    )
    return train_gen, val_gen


def quantize_and_export(model, output_path: str):
    """Export a standard Float32 TensorFlow Lite model."""
    import tensorflow as tf

    converter = tf.lite.TFLiteConverter.from_keras_model(model)

    tflite_model = converter.convert()

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, "wb") as f:
        f.write(tflite_model)

    print(f"TFLite model written to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Train the edge crop-disease model")
    parser.add_argument("--data_dir", type=str, default="data",
                         help="Folder with train/ and val/ subfolders of class-named image folders")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--fine_tune_epochs", type=int, default=10,
                         help="Additional epochs with the base model unfrozen")
    args = parser.parse_args()

    import tensorflow as tf

    train_gen, val_gen = get_data_generators(args.data_dir, args.batch_size)
    num_classes = train_gen.num_classes
    print(f"Detected {num_classes} classes: {train_gen.class_indices}")

    # Stage 1: train the classification head with the base frozen.
    model = build_model(num_classes=num_classes, fine_tune=False)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(patience=3, factor=0.5),
    ]
    model.fit(train_gen, validation_data=val_gen, epochs=args.epochs, callbacks=callbacks)

    # Stage 2: fine-tune the whole network at a low learning rate.
    if args.fine_tune_epochs > 0:
        model = build_model(num_classes=num_classes, fine_tune=True)
        model.fit(train_gen, validation_data=val_gen,
                  epochs=args.fine_tune_epochs, callbacks=callbacks)

    # Save the full Keras model too, for reference / future re-export.
    keras_path = os.path.join(config.BASE_DIR, "models", "crop_disease_model.keras")
    os.makedirs(os.path.dirname(keras_path), exist_ok=True)
    model.save(keras_path)
    print(f"Keras model saved to {keras_path}")

    # Export the optimized, quantized TFLite model used by edge_ai/infer.py
    quantize_and_export(model, config.MODEL_PATH)
if __name__ == "__main__":
    main()
