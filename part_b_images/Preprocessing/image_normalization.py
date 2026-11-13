import numpy as np
from pathlib import Path
from PIL import Image

DATASET_PATH = Path("part_b_images/output/resized")
OUTPUT_PATH = Path("part_b_images/output/normalized")


for folder in DATASET_PATH.iterdir():

    if folder.is_dir() and folder.name != "normalized":

        (OUTPUT_PATH / folder.name).mkdir(parents=True, exist_ok=True)

        for image_path in folder.iterdir():

            image = Image.open(image_path)

            image_array = np.array(image)

            normalized_image = image_array / 255.0

            np.save(
                OUTPUT_PATH / folder.name / (image_path.stem + ".npy"),
                normalized_image
            )

print("Normalization Completed!")

## Testing the normalized images
sample_file = next((OUTPUT_PATH / "daisy").iterdir())

image_array = np.load(sample_file)

print("Shape:", image_array.shape)
print("Minimum:", image_array.min())
print("Maximum:", image_array.max())
