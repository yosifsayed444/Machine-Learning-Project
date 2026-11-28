import numpy as np
from pathlib import Path
from skimage.color import rgb2hsv, rgb2gray
from skimage.feature import local_binary_pattern, hog

INPUT_PATH = Path("part_b_images/output/normalized")
FEATURES_PATH = Path("part_b_images/output/features")


def extract_features(image):

    features = []

    # 1. Color Histogram (HSV)
    hsv = rgb2hsv(image)

    for channel in range(3):

        bins = 32 if channel == 0 else 16

        hist, _ = np.histogram(
            hsv[:, :, channel],
            bins=bins,
            range=(0, 1)
        )

        features.extend(np.sqrt(hist / hist.sum()))

    # 2. Spatial Color Histogram
    for i in range(2):
        for j in range(2):

            region = hsv[i*64:(i+1)*64, j*64:(j+1)*64]

            hist, _ = np.histogramdd(
                region.reshape(-1, 3),
                bins=(12, 4, 4),
                range=((0, 1), (0, 1), (0, 1))
            )

            features.extend(np.sqrt(hist.flatten() / hist.sum()))

    # 3. RGB Block Average
    for i in range(8):
        for j in range(8):

            block = image[i*16:(i+1)*16, j*16:(j+1)*16]

            features.extend(block.mean(axis=(0, 1)))

    # Convert image to grayscale
    gray = (rgb2gray(image) * 255).astype(np.uint8)

    # 4. Local Binary Pattern (LBP)
    for points, radius in [(8, 1), (16, 2)]:

        lbp = local_binary_pattern(gray, points, radius, "uniform")

        bins = points + 2

        for i in range(4):
            for j in range(4):

                block = lbp[i*32:(i+1)*32, j*32:(j+1)*32]

                hist, _ = np.histogram(
                    block,
                    bins=bins,
                    range=(0, bins)
                )

                features.extend(np.sqrt(hist / hist.sum()))

    # 5. Histogram of Oriented Gradients (HOG)
    hog_features = hog(
        rgb2gray(image),
        orientations=9,
        pixels_per_cell=(32, 32),
        cells_per_block=(2, 2)
    )

    features.extend(hog_features)

    return np.nan_to_num(np.array(features, dtype=np.float32))


# Process all images
total_images = 0

for folder in INPUT_PATH.iterdir():

    if not folder.is_dir():
        continue

    output_folder = FEATURES_PATH / folder.name
    output_folder.mkdir(parents=True, exist_ok=True)

    for image_path in folder.glob("*.npy"):

        image = np.load(image_path)

        extracted = extract_features(image)

        np.save(output_folder / image_path.name, extracted)

        total_images += 1


print("Feature Extraction Completed!")
print("Total Images:", total_images)