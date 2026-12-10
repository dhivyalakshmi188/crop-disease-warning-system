import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from PIL import Image
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

import config
from edge_ai.infer import DiseaseDetector

VAL_DIR = "data/val"
OUTPUT_DIR = "evaluation"
os.makedirs(OUTPUT_DIR, exist_ok=True)

detector = DiseaseDetector(demo_mode=False)

y_true = []
y_pred = []

print("\nEvaluating all validation images...\n")

for class_name in config.DISEASE_CLASSES:
    class_dir = os.path.join(VAL_DIR, class_name)

    for filename in os.listdir(class_dir):
        if not filename.lower().endswith(
            (".jpg", ".jpeg", ".png", ".bmp")
        ):
            continue

        path = os.path.join(class_dir, filename)

        try:
            result = detector.predict(path)

            y_true.append(class_name)
            y_pred.append(result["disease"])

        except Exception as error:
            print("ERROR:", path, error)

labels = config.DISEASE_CLASSES

print("\n========== CLASSIFICATION REPORT ==========\n")

report = classification_report(
    y_true,
    y_pred,
    labels=labels,
    target_names=labels,
    digits=4,
    zero_division=0
)

print(report)

with open(
    os.path.join(OUTPUT_DIR, "classification_report.txt"),
    "w",
    encoding="utf-8"
) as file:
    file.write(report)

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=labels
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=[
        "Pepper Bacterial Spot",
        "Pepper Healthy",
        "Potato Early Blight",
        "Potato Late Blight"
    ]
)

fig, ax = plt.subplots(figsize=(10, 8))

disp.plot(
    ax=ax,
    cmap="Blues",
    values_format="d",
    xticks_rotation=35
)

plt.title("Crop Disease Detection - Confusion Matrix")
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "confusion_matrix.png"),
    dpi=300
)

plt.close()

accuracy = np.mean(
    np.array(y_true) == np.array(y_pred)
) * 100

print("\nTOTAL IMAGES:", len(y_true))
print(f"OVERALL ACCURACY: {accuracy:.2f}%")

print("\nREPORT SAVED:")
print("evaluation/classification_report.txt")
print("evaluation/confusion_matrix.png")

print("\nEVALUATION COMPLETED SUCCESSFULLY")
