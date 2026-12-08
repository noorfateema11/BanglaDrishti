import os
import json
import cv2
import numpy as np
from skimage.feature import hog

DATASET_DIR = os.path.join("data", "isolated_chars")

# Cap samples per class to keep laptop RAM and CPU fast.
# Set to None if you want to process 100% of the images.
MAX_PER_CLASS = 400
VALID_EXTS = (".png", ".jpg", ".jpeg", ".bmp")

X_list = []
y_list = []
class_names = []

# Sort class folders consistently
subfolders = sorted([
    d for d in os.listdir(DATASET_DIR)
    if os.path.isdir(os.path.join(DATASET_DIR, d))
])

print(f"Found {len(subfolders)} character classes in '{DATASET_DIR}'.")

for class_idx, folder_name in enumerate(subfolders):
    folder_path = os.path.join(DATASET_DIR, folder_name)
    image_files = [
        f for f in os.listdir(folder_path)
        if f.lower().endswith(VALID_EXTS)
    ]

    if not image_files:
        continue

    if MAX_PER_CLASS is not None:
        image_files = image_files[:MAX_PER_CLASS]

    class_names.append(folder_name)
    loaded_count = 0

    for filename in image_files:
        img_path = os.path.join(folder_path, filename)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue

        # Resize every character crop to a uniform 32x32 grid
        img_resized = cv2.resize(img, (32, 32))

        # Extract 324-dimensional HOG descriptor
        features = hog(
            img_resized,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
            visualize=False
        )

        X_list.append(features)
        y_list.append(class_idx)
        loaded_count += 1

    print(f"Processed class '{folder_name}' ({class_idx + 1}/{len(subfolders)}): {loaded_count} images")

# Use float32 to cut memory usage in half
X = np.array(X_list, dtype=np.float32)
y = np.array(y_list, dtype=np.int32)

np.save("X_isolated_hog.npy", X)
np.save("y_isolated_labels.npy", y)

with open("isolated_classes.json", "w", encoding="utf-8") as f:
    json.dump(class_names, f, ensure_ascii=False, indent=2)

print(f"\nDone! Saved X_isolated_hog.npy {X.shape} and y_isolated_labels.npy {y.shape}.")