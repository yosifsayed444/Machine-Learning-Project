from pathlib import Path
from PIL import Image

DATASET_PATH = Path("part_b_images/Dataset/flowers")
OUTPUT_PATH = Path("part_b_images/output/resized")

for folder in DATASET_PATH.iterdir():

    if folder.is_dir():

        (OUTPUT_PATH / folder.name).mkdir(parents=True, exist_ok=True)

        for image_path in folder.iterdir():

            image = Image.open(image_path).convert("RGB")
            image = image.resize((128, 128))
            image.save(OUTPUT_PATH / folder.name / image_path.name)

print("Resizing Completed!")


#testing the resized images
sample_folder = OUTPUT_PATH / "daisy"

sample_file = next(sample_folder.iterdir())

image = Image.open(sample_file)

print("Image Size:", image.size)
print("Image Mode:", image.mode)