import os
import shutil
import random

SOURCE_DIR = "BrainMRI/Training"
DEST_DIR = "data"

TRAIN_RATIO = 0.8
random.seed(42)

TUMOR_CLASSES = ["glioma", "meningioma", "pituitary"]
NO_TUMOR_CLASS = "notumor"

for split in ["train", "val"]:
    os.makedirs(os.path.join(DEST_DIR, split, "tumor"), exist_ok=True)
    os.makedirs(os.path.join(DEST_DIR, split, "no_tumor"), exist_ok=True)

# -------- TUMOR --------
tumor_images = []

for cls in TUMOR_CLASSES:
    cls_path = os.path.join(SOURCE_DIR, cls)
    for img in os.listdir(cls_path):
        tumor_images.append(os.path.join(cls_path, img))

random.shuffle(tumor_images)
n_train = int(len(tumor_images) * TRAIN_RATIO)

for img in tumor_images[:n_train]:
    shutil.copy(img, os.path.join(DEST_DIR, "train", "tumor"))

for img in tumor_images[n_train:]:
    shutil.copy(img, os.path.join(DEST_DIR, "val", "tumor"))

# -------- NO TUMOR --------
no_tumor_path = os.path.join(SOURCE_DIR, NO_TUMOR_CLASS)
images = os.listdir(no_tumor_path)
random.shuffle(images)

n_train = int(len(images) * TRAIN_RATIO)

for img in images[:n_train]:
    shutil.copy(
        os.path.join(no_tumor_path, img),
        os.path.join(DEST_DIR, "train", "no_tumor")
    )

for img in images[n_train:]:
    shutil.copy(
        os.path.join(no_tumor_path, img),
        os.path.join(DEST_DIR, "val", "no_tumor")
    )

print("✅ Binary Train/Val split completed")
