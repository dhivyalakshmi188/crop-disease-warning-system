"""
edge_ai/infer.py
On-device AI Inference (Paper Section III-A-2: Edge Intelligence Layer).

Provides a single class, DiseaseDetector, with one method:
    predict(image_path_or_array) -> {"disease": str, "confidence": float}

Two modes:
  - Real mode  (config.DEMO_MODE = False): loads the quantized .tflite
    model produced by edge_ai/train.py and runs real inference.
  - Demo mode  (config.DEMO_MODE = True): no model or camera required.
    Produces plausible, randomized-but-consistent predictions so the
    rest of the pipeline (fusion, alerting, dashboard) can be exercised
    end-to-end on a laptop with zero setup.
"""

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

        if not self.demo_mode:
            self._load_tflite_model()

    # ------------------------------------------------------------------
    # Real edge inference
    # ------------------------------------------------------------------
    def _load_tflite_model(self):
        import tensorflow as tf  # tflite_runtime is a lighter alternative on real edge devices

        if not os.path.exists(config.MODEL_PATH):
            raise FileNotFoundError(
                f"No trained model found at {config.MODEL_PATH}. "
                f"Run `python edge_ai/train.py` first, or set config.DEMO_MODE = True."
            )
        self.interpreter = tf.lite.Interpreter(model_path=config.MODEL_PATH)
        self.interpreter.allocate_tensors()
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()

    def _preprocess(self, image_path: str):
        import numpy as np
        from PIL import Image

        img = Image.open(image_path).convert("RGB").resize(config.IMAGE_SIZE)
        arr = np.array(img, dtype=self.input_details[0]["dtype"])
        return np.expand_dims(arr, axis=0)

    def _predict_real(self, image_path: str) -> dict:
        import numpy as np

        input_data = self._preprocess(image_path)
        self.interpreter.set_tensor(self.input_details[0]["index"], input_data)
        self.interpreter.invoke()
        output = self.interpreter.get_tensor(self.output_details[0]["index"])[0]

        idx = int(np.argmax(output))
        confidence = float(output[idx])
        # De-quantize confidence to [0, 1] if the model is INT8-quantized.
        if confidence > 1.0:
            confidence = confidence / 255.0
        return {"disease": config.DISEASE_CLASSES[idx], "confidence": round(confidence, 4)}

    # ------------------------------------------------------------------
    # Demo / mock inference (no model, no camera required)
    # ------------------------------------------------------------------
    def _predict_demo(self, image_path: str = None) -> dict:
        # Weighted so "healthy" is common and diseases occasionally spike,
        # which makes for a realistic demo of the alerting pipeline.
        weights = [0.55, 0.12, 0.10, 0.10, 0.08, 0.05]
        disease = random.choices(config.DISEASE_CLASSES, weights=weights, k=1)[0]
        if disease == "healthy":
            confidence = round(random.uniform(0.85, 0.99), 4)
        else:
            confidence = round(random.uniform(0.65, 0.97), 4)
        return {"disease": disease, "confidence": confidence}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def predict(self, image_path: str = None) -> dict:
        """Run inference on one image. Returns predicted disease + confidence,
        along with the measured latency in milliseconds (Section VI:
        the paper reports <150ms/image as a target)."""
        start = time.time()
        if self.demo_mode:
            result = self._predict_demo(image_path)
        else:
            result = self._predict_real(image_path)
        result["latency_ms"] = round((time.time() - start) * 1000, 2)
        return result


if __name__ == "__main__":
    detector = DiseaseDetector()
    print(detector.predict())
