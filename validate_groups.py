import pandas as pd

df = pd.read_csv("grouped_dataset.csv")

# Count images per group
group_summary = df.groupby("group_id").agg(
    total_images=("filename", "count"),
    authentic=("label", lambda x: (x == 0).sum()),
    forged=("label", lambda x: (x == 1).sum())
).reset_index()

# Categorize groups
group_summary["group_type"] = group_summary.apply(
    lambda row:
    "MIXED" if row["authentic"] > 0 and row["forged"] > 0
    else "AUTHENTIC_ONLY" if row["authentic"] > 0
    else "FORGED_ONLY",
    axis=1
)

print("========== GROUP VALIDATION ==========")

print("\nGroup type counts:")
print(group_summary["group_type"].value_counts())

print("\nGroups containing forged images:")
print(group_summary[group_summary["forged"] > 0].to_string(index=False))

print("\nForged groups with exactly 14 variants:")
print((group_summary["forged"] == 14).sum())

print("\nForged groups with unexpected variant counts:")
print(group_summary[
    (group_summary["forged"] > 0) &
    (group_summary["forged"] != 14)
].to_string(index=False))

group_summary.to_csv("group_validation.csv", index=False)

print("\nValidation report saved as group_validation.csv")