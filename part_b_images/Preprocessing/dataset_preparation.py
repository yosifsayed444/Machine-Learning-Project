import numpy as np
from pathlib import Path

FEATURES_PATH = Path("part_b_images/output/features")
OUTPUT_PATH = Path("part_b_images/output/prepared")

OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

X = []
y = []

for folder in FEATURES_PATH.iterdir():
    if folder.is_dir():
        for file in folder.glob("*.npy"):
            features = np.load(file)

            X.append(features)
            y.append(folder.name)

X = np.array(X)
y = np.array(y)

np.save(OUTPUT_PATH / "X.npy", X)
np.save(OUTPUT_PATH / "y.npy", y)

print("Dataset Preparation Completed!")
print("X Shape:", X.shape)
print("y Shape:", y.shape)
