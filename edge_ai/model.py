
"""
edge_ai/model.py
MobileNetV3-Small transfer-learning model for crop disease classification.
"""

import config


def build_model(
    num_classes: int = len(config.DISEASE_CLASSES),
    input_shape=(224, 224, 3),
    fine_tune: bool = False
):
    import tensorflow as tf
    from tensorflow.keras import layers, models

    # Load the ImageNet-pretrained MobileNetV3-Small backbone.
    backbone = tf.keras.applications.MobileNetV3Small(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet",
        pooling="avg",
        include_preprocessing=True,
        name="mobilenetv3_backbone"
    )

    backbone.trainable = fine_tune

    # Input images must contain RGB pixel values in the 0-255 range.
    inputs = layers.Input(
        shape=input_shape,
        name="leaf_image"
    )

    # MobileNetV3 includes its own input rescaling.
    features = backbone(inputs)

    # Classification head.
    x = layers.Dropout(0.2, name="classification_dropout")(features)

    outputs = layers.Dense(
        num_classes,
        activation="softmax",
        name="disease_head"
    )(x)

    model = models.Model(
        inputs=inputs,
        outputs=outputs,
        name="crop_disease_mobilenetv3small"
    )

    learning_rate = 1e-5 if fine_tune else 1e-4

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=learning_rate
        ),
        loss=tf.keras.losses.CategoricalCrossentropy(
            label_smoothing=0.1
        ),
        metrics=["accuracy"]
    )

    return model


if __name__ == "__main__":
    model = build_model()
    model.summary()
