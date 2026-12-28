
from pathlib import Path
from PIL import Image
from collections import Counter
import re
import random
import matplotlib.pyplot as plt

# 1. Dataset location
DATASET_DIR = Path(
    r"C:\Users\hunda\Downloads\MICC-F2000\MICC-F2000"
)

LABEL_FILE = DATASET_DIR / "groundtruthDB_2000.txt"

# 2. Read ground-truth labels
records = []

pattern = re.compile(
    r"^\s*(\S+\.jpg)\s+([01])\s*$",
    re.IGNORECASE
)

with open(LABEL_FILE, "r", encoding="utf-8-sig") as file:
    for line in file:
        match = pattern.match(line)

        if match:
            filename = match.group(1)
            label = int(match.group(2))
            records.append((filename, label))

# 3. Dataset statistics
label_counts = Counter(label for _, label in records)

print("\n========== DATASET INFORMATION ==========")
print("Total images:", len(records))
print("Authentic images:", label_counts[0])
print("Forged images:", label_counts[1])

# 4. Check duplicate filenames
filenames = [name.lower() for name, _ in records]

duplicates = len(filenames) - len(set(filenames))

print("Duplicate filenames:", duplicates)

# 5. Check missing and corrupted images
missing = []
corrupted = []
dimensions = Counter()

for filename, label in records:

    image_path = DATASET_DIR / filename

    if not image_path.is_file():
        missing.append(filename)
        continue

    try:
        with Image.open(image_path) as img:
            img.verify()

        with Image.open(image_path) as img:
            dimensions[img.size] += 1

    except Exception:
        corrupted.append(filename)

print("Missing images:", len(missing))
print("Corrupted images:", len(corrupted))

# 6. Display image dimensions
print("\n========== IMAGE DIMENSIONS ==========")

for size, count in dimensions.most_common(10):
    print(size, ":", count)

# 7. Display sample authentic and forged images
random.seed(42)

authentic = [r for r in records if r[1] == 0]
forged = [r for r in records if r[1] == 1]

samples = (
    random.sample(authentic, min(4, len(authentic))) +
    random.sample(forged, min(4, len(forged)))
)

fig, axes = plt.subplots(2, 4, figsize=(16, 8))

for ax, (filename, label) in zip(axes.flat, samples):

    image_path = DATASET_DIR / filename

    with Image.open(image_path) as img:
        image = img.convert("RGB")

    ax.imshow(image)

    title = "AUTHENTIC" if label == 0 else "FORGED"

    ax.set_title(f"{title}\n{filename}")
    ax.axis("off")

plt.tight_layout()
plt.show()
