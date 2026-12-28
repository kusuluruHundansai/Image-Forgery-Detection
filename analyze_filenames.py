import pandas as pd
import os
import re

project_path = os.path.join(
    os.path.expanduser("~"),
    "Documents",
    "ImageForgeryDetection"
)

csv_path = os.path.join(project_path, "dataset.csv")

df = pd.read_csv(csv_path)

print("\n========== LABEL DISTRIBUTION ==========")
print(df["label"].value_counts().sort_index())

print("\n========== SAMPLE AUTHENTIC FILENAMES ==========")

authentic = df[df["label"] == 0]

for name in authentic["filename"].head(20):
    print(name)

print("\n========== SAMPLE FORGED FILENAMES ==========")

forged = df[df["label"] == 1]

for name in forged["filename"].head(20):
    print(name)

print("\n========== FORGED FILENAME PATTERN ANALYSIS ==========")

pattern_counts = {}

for filename in forged["filename"]:
    pattern = re.sub(r"tamp\d+", "tampX", filename.lower())
    pattern_counts[pattern] = pattern_counts.get(pattern, 0) + 1

for pattern, count in list(pattern_counts.items())[:30]:
    print(pattern, ":", count)

print("\n========== ANALYSIS COMPLETED ==========")