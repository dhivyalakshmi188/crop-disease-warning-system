import os
import shutil
import random

# Change this if your PlantVillage folder has a different name
SOURCE_DIR = "data/PlantVillage/PlantVillage"

TRAIN_DIR = "data/train"
VAL_DIR = "data/val"

SPLIT_RATIO = 0.8

random.seed(42)

os.makedirs(TRAIN_DIR, exist_ok=True)
os.makedirs(VAL_DIR, exist_ok=True)

for disease in os.listdir(SOURCE_DIR):

    disease_path = os.path.join(SOURCE_DIR, disease)

    if not os.path.isdir(disease_path):
        continue

    images = [
        img for img in os.listdir(disease_path)
        if img.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    random.shuffle(images)

    split = int(len(images) * SPLIT_RATIO)

    train_images = images[:split]
    val_images = images[split:]

    train_folder = os.path.join(TRAIN_DIR, disease)
    val_folder = os.path.join(VAL_DIR, disease)

    os.makedirs(train_folder, exist_ok=True)
    os.makedirs(val_folder, exist_ok=True)

    for img in train_images:
        shutil.copy(
            os.path.join(disease_path, img),
            os.path.join(train_folder, img)
        )

    for img in val_images:
        shutil.copy(
            os.path.join(disease_path, img),
            os.path.join(val_folder, img)
        )

    print(f"{disease}: {len(train_images)} train | {len(val_images)} val")

print("\nDataset preparation completed successfully!")