
"""
edge_ai/infer.py
Real and demo inference for the crop disease warning system.
"""

import json
import os
import random
import time

import config


class DiseaseDetector:

    def __init__(self, demo_mode: bool = None):
        self.demo_mode = config.DEMO_MODE if demo_mode is None else demo_mode

        self.interpreter = None
        self.input_details = None
        self.output_details = None

        self.class_names = list(config.DISEASE_CLASSES)

        if not self.demo_mode:
            self._load_class_names()
            self._load_tflite_model()

    def _load_class_names(self):
        mapping_path = os.path.join(
            config.BASE_DIR, "models", "class_names.json"
        )

        if not os.path.exists(mapping_path):
            raise FileNotFoundError(mapping_path)

        with open(mapping_path, "r", encoding="utf-8") as file:
            self.class_names = json.load(file)

        if len(self.class_names) != len(config.DISEASE_CLASSES):
            raise ValueError("Class mapping does not match model classes.")

    def _load_tflite_model(self):
        import tensorflow as tf

        if not os.path.exists(config.MODEL_PATH):
            raise FileNotFoundError(config.MODEL_PATH)

        self.interpreter = tf.lite.Interpreter(
            model_path=config.MODEL_PATH,
            experimental_op_resolver_type=(
                tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES
            )
        )

        self.interpreter.allocate_tensors()

        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()

        if self.output_details[0]["shape"][-1] != len(self.class_names):
            raise ValueError("Model output count does not match class names.")

    def _preprocess(self, image_path: str):
        import numpy as np
        from PIL import Image

        if not image_path or not os.path.exists(image_path):
            raise FileNotFoundError(f"Leaf image not found: {image_path}")

        image = (
            Image.open(image_path)
            .convert("RGB")
            .resize(config.IMAGE_SIZE)
        )

        input_info = self.input_details[0]
        input_dtype = input_info["dtype"]

        image_array = np.asarray(image, dtype=np.float32)

        if input_dtype in (np.int8, np.uint8):
            scale, zero_point = input_info["quantization"]

            if scale <= 0:
                raise ValueError("Invalid input quantization scale.")

            image_array = np.round(
                image_array / scale + zero_point
            )

            limits = np.iinfo(input_dtype)
            image_array = np.clip(
                image_array, limits.min, limits.max
            ).astype(input_dtype)

        else:
            image_array = image_array.astype(input_dtype)

        return np.expand_dims(image_array, axis=0)

    def _predict_real(self, image_path: str) -> dict:
        import numpy as np

        input_data = self._preprocess(image_path)

        self.interpreter.set_tensor(
            self.input_details[0]["index"],
            input_data
        )

        self.interpreter.invoke()

        output_info = self.output_details[0]
        output = self.interpreter.get_tensor(
            output_info["index"]
        )[0]

        if output.dtype in (np.int8, np.uint8):
            scale, zero_point = output_info["quantization"]

            if scale <= 0:
                raise ValueError("Invalid output quantization scale.")

            output = (
                output.astype(np.float32) - zero_point
            ) * scale

        idx = int(np.argmax(output))
        confidence = float(np.clip(output[idx], 0.0, 1.0))

        return {
            "disease": self.class_names[idx],
            "confidence": round(confidence, 4)
        }

    def _predict_demo(self, image_path: str = None) -> dict:
        weights = {
            "Pepper__bell___Bacterial_spot": 0.12,
            "Pepper__bell___healthy": 0.55,
            "Potato___Early_blight": 0.15,
            "Potato___Late_blight": 0.18,
        }

        available_weights = [
            weights.get(name, 1.0)
            for name in config.DISEASE_CLASSES
        ]

        disease = random.choices(
            config.DISEASE_CLASSES,
            weights=available_weights,
            k=1
        )[0]

        if disease.endswith("healthy") or disease == "healthy":
            confidence = round(random.uniform(0.85, 0.99), 4)
        else:
            confidence = round(random.uniform(0.65, 0.97), 4)

        return {
            "disease": disease,
            "confidence": confidence
        }

    def predict(self, image_path: str = None) -> dict:
        start = time.time()

        if self.demo_mode:
            result = self._predict_demo(image_path)
        else:
            result = self._predict_real(image_path)

        result["latency_ms"] = round(
            (time.time() - start) * 1000, 2
        )

        return result


if __name__ == "__main__":
    detector = DiseaseDetector()

    if detector.demo_mode:
        print(detector.predict())
    else:
        print(detector.predict(config.TEST_IMAGE_PATH))
