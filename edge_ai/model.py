"""
edge_ai/model.py
Edge AI Model Design (Paper Section III-B-1: Base Architecture).

Builds a lightweight CNN for crop disease classification based on
MobileNetV3-Small, chosen (per the paper) for its balance of accuracy
and computational efficiency via depthwise separable convolutions,
inverted residuals, and squeeze-and-excitation blocks.

Requires TensorFlow. If you only want to run the demo pipeline
(config.DEMO_MODE = True), you do NOT need TensorFlow installed —
this file is only imported when training or running real inference.
"""

import config


def build_model(num_classes: int = len(config.DISEASE_CLASSES),
                 input_shape=(224, 224, 3),
                 fine_tune: bool = False):
    """
    Build a MobileNetV3-Small transfer-learning model for crop disease
    classification.

    Args:
        num_classes: number of disease classes (including "healthy").
        input_shape: input image shape, (224, 224, 3) per the paper.
        fine_tune: if True, unfreezes the base model for fine-tuning
                   (use a low learning rate when fine_tune=True).

    Returns:
        A compiled tf.keras.Model.
    """
    import tensorflow as tf
    from tensorflow.keras import layers, models

    base_model = tf.keras.applications.MobileNetV3Small(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet",
        pooling="avg",  # global average pooling, per paper's architecture
    )
    base_model.trainable = fine_tune

    inputs = layers.Input(shape=input_shape)
    # MobileNetV3 has its own internal preprocessing (rescaling handled
    # by the layer for the 'imagenet' weights); we still normalize
    # explicitly for clarity, per paper Section III-A-2 preprocessing.
    x = tf.keras.applications.mobilenet_v3.preprocess_input(inputs)
    x = base_model(x, training=fine_tune)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="disease_head")(x)

    model = models.Model(inputs, outputs, name="crop_disease_mobilenetv3small")

    learning_rate = 1e-5 if fine_tune else 1e-4  # paper: Adam, lr=1e-4 (Section III-B-3)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),  # label smoothing per paper
        metrics=["accuracy"],
    )
    return model


if __name__ == "__main__":
    m = build_model()
    m.summary()
