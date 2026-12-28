import pandas as pd
import re

df = pd.read_csv("dataset.csv")
audit = pd.read_csv("safe_match_audit.csv")

# Create a mapping between authentic images and forged groups
auth_to_group = {}

for _, row in audit.iterrows():
    if pd.notna(row["exact_authentic_matches"]):
        auth_to_group[row["exact_authentic_matches"]] = row["group_base"]

# Assign groups to dataset
group_ids = []

for _, row in df.iterrows():

    filename = row["filename"]
    label = row["label"]

    if label == 0:
        # Authentic image
        if filename in auth_to_group:
            group_id = auth_to_group[filename]
        else:
            group_id = "AUTH_" + filename

    else:
        # Forged image
        match = re.match(r"^(.*)tamp\d+\.jpg$", filename, re.IGNORECASE)

        if match:
            group_id = match.group(1)
        else:
            group_id = "FORGED_" + filename

    group_ids.append(group_id)

df["group_id"] = group_ids

df.to_csv("grouped_dataset.csv", index=False)

print("========== GROUPING COMPLETE ==========")
print("Total images:", len(df))
print("Total groups:", df["group_id"].nunique())
print("\nLabel counts:")
print(df.groupby("label").size())

print("\nSample grouped data:")
print(df[["filename", "label", "group_id"]].head(20).to_string(index=False))

print("\nCSV saved as grouped_dataset.csv")