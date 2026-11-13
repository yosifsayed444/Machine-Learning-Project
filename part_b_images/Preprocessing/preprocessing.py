from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt

DATASET_PATH = Path("part_b_images/Dataset/flowers")

#Classes
classes = [folder for folder in DATASET_PATH.iterdir() if folder.is_dir()]

print("Available Classes:")

for folder in classes:
    print("-", folder.name)

print("\nTotal Classes:", len(classes))

# Dataset Statistics
total_images = 0
corrupted_images = 0

for folder in classes:

    images = list(folder.iterdir())
    count = 0

    for image_path in images:
        try:
            image = Image.open(image_path)
            image.verify()
            count += 1
        except:
            corrupted_images += 1

    print(folder.name, ":", count, "images")

    total_images += count

print("\nTotal Valid Images:", total_images)
print("Corrupted Images:", corrupted_images)


# testing Sample Images
fig, axes = plt.subplots(1, 5, figsize=(15, 4))

for i in range(5):
    images = list(classes[i].iterdir())

    image = Image.open(images[0])

    axes[i].imshow(image)
    axes[i].set_title(classes[i].name)
    axes[i].axis("off")

plt.show()
