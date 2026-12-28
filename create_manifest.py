import os
import csv

# Dataset location
dataset_path = os.path.join(
    os.path.expanduser("~"),
    "Downloads",
    "MICC-F2000",
    "MICC-F2000"
)

# Ground-truth file
groundtruth_file = os.path.join(
    dataset_path,
    "groundtruthDB_2000.txt"
)

# Output CSV
project_path = os.path.join(
    os.path.expanduser("~"),
    "Documents",
    "ImageForgeryDetection"
)

output_csv = os.path.join(project_path, "dataset.csv")

records = []

# Read ground-truth labels
with open(groundtruth_file, "r", encoding="utf-8") as file:
    for line in file:
        line = line.strip()

        if not line:
            continue

        parts = line.split()

        if len(parts) >= 2:
            filename = parts[0]
            label = parts[1]

            if label in ["0", "1"] and filename.lower().endswith(".jpg"):
                image_path = os.path.join(dataset_path, filename)

                if os.path.isfile(image_path):
                    records.append({
                        "filename": filename,
                        "label": int(label),
                        "image_path": image_path
                    })

# Write CSV
with open(output_csv, "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=["filename", "label", "image_path"]
    )

    writer.writeheader()
    writer.writerows(records)

# Summary
authentic = sum(record["label"] == 0 for record in records)
forged = sum(record["label"] == 1 for record in records)

print("\n========== DATASET MANIFEST ==========")
print("Total images:", len(records))
print("Authentic:", authentic)
print("Forged:", forged)
print("CSV saved at:", output_csv)