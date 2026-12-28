import pandas as pd
import os
import re

project_path = os.path.join(
    os.path.expanduser("~"),
    "Documents",
    "ImageForgeryDetection"
)

dataset_csv = os.path.join(project_path, "dataset.csv")

df = pd.read_csv(dataset_csv)

authentic = df[df["label"] == 0]
forged = df[df["label"] == 1]

# Extract forged group base names
forged_groups = {}

for filename in forged["filename"]:
    base = re.sub(r"tamp\d+\.jpg$", "", filename, flags=re.IGNORECASE)

    forged_groups.setdefault(base, []).append(filename)

print("\n========== FORGED GROUPS ==========")
print("Total forged groups:", len(forged_groups))

for base, files in forged_groups.items():
    print(f"\nGroup: {base}")
    print("Forged variants:", len(files))

    # Search possible authentic matches
    candidates = []

    for authentic_filename in authentic["filename"]:
        authentic_stem = os.path.splitext(authentic_filename)[0]

        if authentic_stem.lower().startswith(base.lower()):
            candidates.append(authentic_filename)

    print("Possible authentic matches:", candidates)

# Save group report
report = []

for base, files in forged_groups.items():

    candidates = []

    for authentic_filename in authentic["filename"]:
        authentic_stem = os.path.splitext(authentic_filename)[0]

        if authentic_stem.lower().startswith(base.lower()):
            candidates.append(authentic_filename)

    report.append({
        "group_base": base,
        "forged_count": len(files),
        "forged_filenames": ";".join(files),
        "possible_authentic_matches": ";".join(candidates)
    })

report_df = pd.DataFrame(report)

report_path = os.path.join(project_path, "group_analysis.csv")

report_df.to_csv(report_path, index=False)

print("\n========== REPORT SAVED ==========")
print(report_path)