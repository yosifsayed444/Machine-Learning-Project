"""Feature extraction for Part B (Flowers Recognition), matching Preprocessing.ipynb."""

import numpy as np
from PIL import Image
from skimage.color import rgb2gray, rgb2hsv
from skimage.feature import hog, local_binary_pattern

IMAGE_SIZE = (128, 128)
FLOWER_CLASSES = ["daisy", "dandelion", "rose", "sunflower", "tulip"]


def preprocess_pil_image(pil_image: Image.Image) -> tuple[Image.Image, np.ndarray]:
    """Resize a PIL image to 128x128 RGB and normalize pixel values to [0, 1]."""
    resized = pil_image.convert("RGB").resize(IMAGE_SIZE)
    normalized = np.array(resized, dtype=np.float32) / 255.0
    return resized, normalized


def extract_image_features(normalized_image: np.ndarray) -> np.ndarray:
    """Extract the exact 1476-dim feature vector used in Part B Preprocessing.ipynb."""
    features = []

    # 1. Global Color Histogram (HSV)
    hsv = rgb2hsv(normalized_image)
    for channel in range(3):
        bins = 32 if channel == 0 else 16
        hist, _ = np.histogram(hsv[:, :, channel], bins=bins, range=(0, 1))
        hist_sum = hist.sum()
        features.extend(np.sqrt(hist / hist_sum) if hist_sum > 0 else np.zeros_like(hist, dtype=np.float32))

    # 2. Spatial Color Histogram (2x2 grid)
    for i in range(2):
        for j in range(2):
            region = hsv[i * 64 : (i + 1) * 64, j * 64 : (j + 1) * 64]
            hist, _ = np.histogramdd(
                region.reshape(-1, 3),
                bins=(12, 4, 4),
                range=((0, 1), (0, 1), (0, 1)),
            )
            hist_sum = hist.sum()
            features.extend(
                np.sqrt(hist.flatten() / hist_sum) if hist_sum > 0 else np.zeros(12 * 4 * 4, dtype=np.float32)
            )

    # 3. RGB Block Average (8x8 grid)
    for i in range(8):
        for j in range(8):
            block = normalized_image[i * 16 : (i + 1) * 16, j * 16 : (j + 1) * 16]
            features.extend(block.mean(axis=(0, 1)))

    # Convert to grayscale for texture & gradient features
    gray_float = rgb2gray(normalized_image)
    gray_uint8 = (gray_float * 255).astype(np.uint8)

    # 4. Local Binary Pattern (LBP) on 4x4 grid
    for points, radius in [(8, 1), (16, 2)]:
        lbp = local_binary_pattern(gray_uint8, points, radius, "uniform")
        bins = points + 2
        for i in range(4):
            for j in range(4):
                block = lbp[i * 32 : (i + 1) * 32, j * 32 : (j + 1) * 32]
                hist, _ = np.histogram(block, bins=bins, range=(0, bins))
                hist_sum = hist.sum()
                features.extend(np.sqrt(hist / hist_sum) if hist_sum > 0 else np.zeros(bins, dtype=np.float32))

    # 5. Histogram of Oriented Gradients (HOG)
    hog_features = hog(
        gray_float,
        orientations=9,
        pixels_per_cell=(32, 32),
        cells_per_block=(2, 2),
    )
    features.extend(hog_features)

    return np.nan_to_num(np.array(features, dtype=np.float32))
