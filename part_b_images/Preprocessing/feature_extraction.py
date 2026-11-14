import numpy as np
from pathlib import Path
from skimage.feature import hog
from skimage.color import rgb2gray

INPUT_PATH = Path("part_b_images/output/normalized")
OUTPUT_PATH = Path("part_b_images/output/features")

total_images = 0

for folder in INPUT_PATH.iterdir():

    if folder.is_dir():

        output_folder = OUTPUT_PATH / folder.name
        output_folder.mkdir(parents=True, exist_ok=True)

        for image_path in folder.iterdir():

            if image_path.suffix == ".npy":

                image = np.load(image_path)

                gray_image = rgb2gray(image)

                features = hog(
                    gray_image,
                    orientations=9,
                    pixels_per_cell=(8, 8),
                    cells_per_block=(2, 2),
                    block_norm="L2-Hys",
                    feature_vector=True
                )

                np.save(
                    output_folder / (image_path.stem + ".npy"),
                    features
                )

                total_images += 1

print("Feature Extraction Completed!")
print("Total Images Processed:", total_images)

# Testing Feature Extraction
sample_folder = OUTPUT_PATH / "daisy"
sample_file = next(sample_folder.iterdir())

sample_features = np.load(sample_file)

print("Feature Shape:", sample_features.shape)
print("Number of Features:", len(sample_features))